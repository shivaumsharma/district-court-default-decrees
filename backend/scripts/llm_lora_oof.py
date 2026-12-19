"""R17(b) (docs/paper/PREREGISTRATION.md, 27 Nov 2026): LoRA fine-tuned Qwen2.5-1.5B-Instruct as a claimant-win classifier on the pre-decision extract, contested rows only. GPU. DEV rows for the out-of-fold run;
H1 rows only for the one application of the final adapter. No test id.

  python -X utf8 -m scripts.llm_lora_oof oof [--smoke N]        # five registered court-grouped folds, out-of-fold probabilities on all 3,563 dev contested rows
  python -X utf8 -m scripts.llm_lora_oof final                  # adapter trained on all dev contested rows (same settings), saved
  python -X utf8 -m scripts.llm_lora_oof predict <dirname>      # apply the final adapter to the fully contested rows with an extract of heldout_apts / heldout_apts2
Output: data_cache/paper1/llm_lora/oof.json, adapter_final/, pred_<dirname>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import scripts.paper1_supervised as ps  # noqa: E402

DATA = ps.DATA
OUT = DATA / "paper1" / "llm_lora"
MODEL = Path(__file__).resolve().parents[2] / "models_untrusted" / "Qwen2.5-1.5B-Instruct"
SUF = ""   # output-name suffix: empty for the registered seed 11, "_seedN" for the R19 extra seeds
CFG = {"base": "Qwen/Qwen2.5-1.5B-Instruct", "max_len": 512, "epochs": 2, "lr": 1e-4, "batch": 4, "grad_accum": 4, "r": 16, "alpha": 32, "dropout": 0.05, "seed": 11, "quant": "nf4 4-bit, bf16 compute"}


def build(device_map="cuda"):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(str(MODEL))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL), num_labels=2, quantization_config=bnb, dtype=torch.bfloat16, device_map=device_map)
    model.config.pad_token_id = tok.pad_token_id
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    cfg = LoraConfig(task_type="SEQ_CLS", r=CFG["r"], lora_alpha=CFG["alpha"], lora_dropout=CFG["dropout"], target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    return tok, get_peft_model(model, cfg)


def encode(tok, texts):
    return tok(texts, truncation=True, max_length=CFG["max_len"], padding=False)


def batches(tok, enc, idx, shuffle, bs):
    idx = list(idx)
    if shuffle:
        np.random.shuffle(idx)
    for s in range(0, len(idx), bs):
        b = idx[s: s + bs]
        yield b, tok.pad({"input_ids": [enc["input_ids"][i] for i in b], "attention_mask": [enc["attention_mask"][i] for i in b]}, return_tensors="pt")


def train(tok, model, enc, y, w, tr, log, tag):
    import torch
    from transformers import get_linear_schedule_with_warmup

    dev = torch.device("cuda")
    tot = w[tr].sum()
    cw = torch.tensor([tot / (2 * w[tr][y[tr] == c].sum()) for c in (0, 1)], dtype=torch.float32, device=dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=CFG["lr"], weight_decay=0.01)
    steps = CFG["epochs"] * int(np.ceil(len(tr) / CFG["batch"] / CFG["grad_accum"]))
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    model.train()
    t0 = time.time()
    for ep in range(CFG["epochs"]):
        n = 0
        for i, (b, feats) in enumerate(batches(tok, enc, tr, True, CFG["batch"])):
            feats = {k: v.to(dev) for k, v in feats.items()}
            logits = model(**feats).logits.float()
            lossv = torch.nn.functional.cross_entropy(logits, torch.tensor(y[b], device=dev), weight=cw, reduction="none")
            wb = torch.tensor(w[b], dtype=torch.float32, device=dev)
            loss = (lossv * wb).sum() / wb.sum() / CFG["grad_accum"]
            loss.backward()
            if (i + 1) % CFG["grad_accum"] == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sch.step()
                opt.zero_grad()
            n += len(b)
            if (i + 1) % 200 == 0:
                log(f"  {tag}: epoch {ep + 1} batch {i + 1}, {time.time() - t0:.0f}s, loss {loss.item() * CFG['grad_accum']:.3f}")
        log(f"  {tag}: epoch {ep + 1}/{CFG['epochs']} done ({n:,} rows, {time.time() - t0:.0f}s)")
    return model


def predict(tok, model, enc, idx, log, tag):
    import torch

    dev = torch.device("cuda")
    model.eval()
    out = np.zeros(len(idx))
    pos = {i: k for k, i in enumerate(idx)}
    with torch.no_grad():
        for b, feats in batches(tok, enc, idx, False, 8):
            feats = {k: v.to(dev) for k, v in feats.items()}
            out[[pos[i] for i in b]] = torch.softmax(model(**feats).logits.float(), -1)[:, 1].cpu().numpy()
    log(f"  {tag}: predicted {len(idx):,} rows")
    return out


def save_fold(path, ids, probs, seed):
    """R19 safety: each finished fold is saved at once, so an interruption no longer loses the whole out-of-fold step."""
    path.write_text(json.dumps({"ids": list(ids), "prob": [float(x) for x in probs], "seed": int(seed)}), encoding="utf-8")


def load_fold(path, ids, seed):
    """A saved fold is reused only if it is for exactly these cases (same order) and the same seed; otherwise None."""
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("ids") != list(ids) or d.get("seed") != int(seed):
        return None
    return np.array(d["prob"], dtype=float)


def contested_rows():
    v = ps.view_rows("v1")
    allfolds = ps.fold_ids(v)
    idx = [i for i, r in enumerate(v) if r["ending"] in ("decreed", "dismissed")]
    return [v[i] for i in idx], allfolds[idx]


def cmd_oof(a) -> int:
    import torch

    OUT.mkdir(parents=True, exist_ok=True)
    rows, fo = contested_rows()
    if a.smoke:
        sel = np.random.RandomState(0).choice(len(rows), a.smoke, replace=False)
        rows, fo = [rows[i] for i in sel], fo[sel]
    y = np.array([r["y"] for r in rows]).astype(int)
    w = np.array([r["w"] for r in rows], dtype=float)
    prob = np.full(len(rows), np.nan)
    log = lambda s: print(s, flush=True)  # noqa: E731
    t0 = time.time()
    for k in sorted(set(fo)):
        tr, te = np.where(fo != k)[0], np.where(fo == k)[0]
        te_ids = [rows[i]["case_id"] for i in te]
        got = None if a.smoke else load_fold(OUT / f"oof_fold{k}{SUF}.json", te_ids, CFG["seed"])
        if got is not None:
            prob[te] = got
            log(f"fold {k}: reused the saved result")
            continue
        torch.manual_seed(CFG["seed"] + int(k))
        np.random.seed(CFG["seed"] + int(k))
        tok, model = build()
        enc = encode(tok, [r["extract"] for r in rows])
        train(tok, model, enc, y, w, tr, log, f"fold {k}")
        prob[te] = predict(tok, model, enc, list(te), log, f"fold {k}")
        if not a.smoke:
            save_fold(OUT / f"oof_fold{k}{SUF}.json", te_ids, prob[te], CFG["seed"])
        del model
        torch.cuda.empty_cache()
        if not a.smoke:
            (OUT / f"oof_partial{SUF}.json").write_text(json.dumps({"done_folds": [int(f) for f in sorted(set(fo)) if f <= k]}), encoding="utf-8")
    f = OUT / ("oof_smoke.json" if a.smoke else f"oof{SUF}.json")
    f.write_text(json.dumps({"cfg": CFG, "folds": {r["case_id"]: int(k) for r, k in zip(rows, fo)}, "prob": {r["case_id"]: float(p) for r, p in zip(rows, prob)}, "seconds": round(time.time() - t0)}, indent=1), encoding="utf-8")
    print(f"wrote {f} ({time.time() - t0:.0f}s)", flush=True)
    return 0


def cmd_final(_a) -> int:
    import torch

    OUT.mkdir(parents=True, exist_ok=True)
    rows, _fo = contested_rows()
    y = np.array([r["y"] for r in rows]).astype(int)
    w = np.array([r["w"] for r in rows], dtype=float)
    torch.manual_seed(CFG["seed"])
    np.random.seed(CFG["seed"])
    tok, model = build()
    enc = encode(tok, [r["extract"] for r in rows])
    train(tok, model, enc, y, w, np.arange(len(rows)), lambda s: print(s, flush=True), "final")
    model.save_pretrained(str(OUT / f"adapter_final{SUF}"))
    print("saved adapter", flush=True)
    return 0


def cmd_predict(a) -> int:
    import torch
    from peft import PeftModel  # noqa: F401
    import scripts.heldout_apts_score as hs

    out = DATA / "paper1" / a.dirname
    L = {d["case_id"]: d for d in json.loads((out / "case_layers.json").read_text(encoding="utf-8"))}
    newx = hs.load_new_extracts(a.dirname)
    ids = sorted(i for i, d in L.items() if d.get("v1") in hs.CONTESTED and d.get("doc_type") == "judgment" and d.get("kept") and d.get("y") is not None and i in newx)
    tok, model = build()
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    sd = load_file(str(OUT / f"adapter_final{SUF}" / "adapter_model.safetensors"))
    set_peft_model_state_dict(model, sd)
    enc = encode(tok, [newx[i] for i in ids])
    p = predict(tok, model, enc, list(range(len(ids))), lambda s: print(s, flush=True), a.dirname)
    (OUT / f"pred_{a.dirname}{SUF}.json").write_text(json.dumps({"cfg": CFG, "prob": {i: float(x) for i, x in zip(ids, p)}}), encoding="utf-8")
    print(f"wrote pred_{a.dirname}{SUF}.json ({len(ids)} rows)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=11, help="default 11 = the registered R17(b) run; other seeds (R19) write *_seedN outputs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("oof")
    o.add_argument("--smoke", type=int, default=0)
    sub.add_parser("final")
    p = sub.add_parser("predict")
    p.add_argument("dirname")
    a = ap.parse_args()
    global SUF
    CFG["seed"] = a.seed
    SUF = "" if a.seed == 11 else f"_seed{a.seed}"
    return {"oof": cmd_oof, "final": cmd_final, "predict": cmd_predict}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
