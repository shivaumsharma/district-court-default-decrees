"""Supervised baselines on the registered case set, out-of-fold with folds GROUPED BY COURT (prereg changelog 16 Nov 2026). DEV only; no API call.

One fold assignment for every supervised system: StratifiedGroupKFold(5, shuffle, seed 11) over the winner-task rows of the analysed view (registered case set,
fact-free filter on), groups = court establishment, stratified by the real winner. Sample weights = the registered inverse-probability weights.
  case_type_lr   one-hot case category, logistic regression (class_weight balanced, C=1, liblinear)
  tfidf_lr       description text, TF-IDF 1-2-grams, min_df 2, 50,000 features, sublinear tf + logistic regression C=1 (the registered setting)
  inlegalbert    law-ai/InLegalBERT fine-tuned per fold (weights verified against the Hugging Face hash; weights-only load), see `bert`

  python -m scripts.paper1_supervised bert --input description --rule v1      # GPU; writes data_cache/paper1/supervised/inlegalbert_description_v1.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
DATA = Path(__file__).resolve().parent.parent / "data_cache"
OUT = DATA / "paper1" / "supervised"
MODEL_DIR = Path(__file__).resolve().parents[2] / "models_untrusted" / "InLegalBERT"
MODEL_SHA256 = "4c5b13086a73147b272595d98434896cf736227881dd6e8f5d71927b0d63f4c5"      # pytorch_model.bin, law-ai/InLegalBERT on Hugging Face (lfs.sha256)
SEED = 11
BERT = {"max_len": 512, "epochs": 3, "lr": 2e-5, "batch": 8, "grad_accum": 2, "weight_decay": 0.01, "warmup": 0.1, "fp16": True, "truncation": "head"}


def fold_ids(rows: list[dict], k: int = 5, seed: int = SEED) -> np.ndarray:
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.array([r["y"] for r in rows])
    g = np.array([str(r.get("court")) for r in rows])
    f = np.full(len(rows), -1)
    for i, (_, te) in enumerate(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(rows)), y, g)):
        f[te] = i
    assert (f >= 0).all()
    return f


def _oof(rows, folds, fit_predict) -> dict:
    y = np.array([r["y"] for r in rows])
    w = np.array([r["w"] for r in rows])
    out = np.zeros(len(rows), dtype=bool)
    for k in sorted(set(folds)):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        out[te] = fit_predict(tr, te, y, w)
    return {r["case_id"]: {"claimant_prevailed_ai": bool(p)} for r, p in zip(rows, out)}


_EXT_V2 = {}
_PRE_CACHE = {}
CATEGORISER_TFIDF = dict(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True, stop_words="english")   # CT1 (26 Nov 2026): the pre-decision categoriser's settings


def v2_extract_map() -> dict:
    """case_id -> v2 extract text (pre-decision text; the dev extracts of data_cache/paper1/extractive_v2)."""
    if not _EXT_V2:
        for ln in (DATA / "paper1/extractive_v2/extractive_inputs.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("text"):
                    _EXT_V2[r["case_id"]] = r["text"]
    return _EXT_V2


def pre_decision_categories(rows: list[dict], folds) -> dict:
    """CT1: case_id -> category PREDICTED from the v2 extract by a TF-IDF + logistic-regression categoriser (target: the dev LLM-assigned category), OUT OF FOLD: for each fold it is fit on the rows
    outside the fold that were passed in (and have an extract) and predicts the fold's rows. A row without an extract gets '?'. Cached per (rows, folds)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    key = (tuple(r["case_id"] for r in rows), tuple(int(f) for f in folds))
    if key in _PRE_CACHE:
        return _PRE_CACHE[key]
    ext = v2_extract_map()
    folds = np.asarray(folds)
    cats = np.array([str(r.get("category")) for r in rows], dtype=object)
    have = np.array([r["case_id"] in ext for r in rows])
    out = {r["case_id"]: "?" for r in rows}
    for k in sorted(set(folds)):
        tr, te = np.where((folds != k) & have)[0], np.where((folds == k) & have)[0]
        if len(tr) == 0 or len(te) == 0:
            continue
        vec = TfidfVectorizer(**CATEGORISER_TFIDF)
        m = LogisticRegression(C=1.0, max_iter=3000).fit(vec.fit_transform([ext[rows[i]["case_id"]] for i in tr]), cats[tr].tolist())
        for i, c in zip(te, m.predict(vec.transform([ext[rows[i]["case_id"]] for i in te]))):
            out[rows[i]["case_id"]] = str(c)
    _PRE_CACHE[key] = out
    return out


def case_type_oof(rows: list[dict], folds, contested_only: bool = True, category_source: str = "pre_decision") -> dict:
    """CANONICAL case-type baseline. From 26 Nov 2026 (CT1, docs/paper/PREREGISTRATION.md) the default category_source='pre_decision': the one-hot logistic regression (class_weight balanced, C=1, liblinear,
    sample weights, trained on the CONTESTED rows of the training folds with their LLM-assigned categories) is applied to each held-out row's category PREDICTED out of fold by the pre-decision categoriser
    from the v2 extract (pre_decision_categories). category_source='llm' is the 24 Nov definition (the row's own LLM-assigned category, which the sourcing model assigned after reading the operative order);
    it is kept only for side-by-side comparison. Every row, ex parte rows included, is still predicted; rows without an 'ending' key count as contested; contested_only=False trains on all rows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder

    from scripts import paper1_second_run_analyze as an

    cats = np.array([[str(r.get("category"))] for r in rows])
    if category_source == "llm":
        test_cats = cats
    elif category_source == "pre_decision":
        pc = pre_decision_categories(rows, folds)
        test_cats = np.array([[pc[r["case_id"]]] for r in rows])
    else:
        raise ValueError(category_source)
    keep = np.array([(not contested_only) or (r.get("ending") is None) or (r.get("ending") in an.CONTESTED) for r in rows])

    def fp(tr, te, y, w):
        tr = tr[keep[tr]]
        enc = OneHotEncoder(handle_unknown="ignore").fit(cats[tr])
        m = LogisticRegression(class_weight="balanced", C=1.0, solver="liblinear").fit(enc.transform(cats[tr]), y[tr], sample_weight=w[tr])
        return m.predict(enc.transform(test_cats[te]))
    return _oof(rows, folds, fp)


def tfidf_oof(rows: list[dict], texts: list[str], folds) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    def fp(tr, te, y, w):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
        X = vec.fit_transform([texts[i] for i in tr])
        m = LogisticRegression(C=1.0, max_iter=2000).fit(X, y[tr], sample_weight=w[tr])
        return m.predict(vec.transform([texts[i] for i in te]))
    return _oof(rows, folds, fp)


def procedure_only_oof(rows: list[dict], raw_texts: dict, folds) -> dict:
    """Holm H3 baseline (prereg 16 Nov 2026 item d): LR (class_weight balanced) on log1p procedural-cue features of the pre-decision raw text; no usable text = abstention."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from scripts.procedural_cue_probe import FEATURES, cue_features

    feats = [cue_features(raw_texts.get(r["case_id"])) for r in rows]
    usable = np.array([bool(f["usable"]) for f in feats])
    X = np.log1p(np.array([[f[k] for k in FEATURES] for f in feats], dtype=float))
    y = np.array([r["y"] for r in rows])
    w = np.array([r["w"] for r in rows])
    out = {}
    for k in sorted(set(folds)):
        tr = np.where((folds != k) & usable)[0]
        te = np.where(folds == k)[0]
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr], sample_weight=w[tr])
        pred = m.predict(sc.transform(X[te]))
        for i, p in zip(te, pred):
            out[rows[i]["case_id"]] = {"claimant_prevailed_ai": bool(p)} if usable[i] else {"claimant_prevailed_ai": None, "abstained": True, "reason": "no usable pre-decision text"}
    return out


def metadata_length_oof(rows: list[dict], meta: dict, descriptions: dict, folds) -> dict:
    """Holm H5 baseline: LR (class_weight balanced, C=1) on one-hot court, category, state + standardised year and log description length.
    With court-grouped folds the court indicator of a held-out court is unseen (all zeros), which is stated in the registration."""
    import math

    from scipy.sparse import csr_matrix, hstack
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cat = np.array([[str(r.get("court")), str(r.get("category")), str((meta.get(r["case_id"]) or {}).get("state"))] for r in rows], dtype=object)
    num = np.array([[float((meta.get(r["case_id"]) or {}).get("year") or 0), math.log1p(len(descriptions.get(r["case_id"]) or ""))] for r in rows])

    def fp(tr, te, y, w):
        enc, sc = OneHotEncoder(handle_unknown="ignore").fit(cat[tr]), StandardScaler().fit(num[tr])
        X = lambda idx: hstack([enc.transform(cat[idx]), csr_matrix(sc.transform(num[idx]))]).tocsr()  # noqa: E731
        return LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0).fit(X(tr), y[tr], sample_weight=w[tr]).predict(X(te))
    return _oof(rows, folds, fp)


RETRIEVAL_FILE = OUT / "retrieval_top1.json"


def compute_retrieval_top1(case_ids: list[str]) -> dict:
    """Holm H4 baseline: label of the top-1 precedent retrieved exactly as the zero-shot-with-retrieval system (dev precedents, sibling exclusions, keyword). No model."""
    from scripts import paper1_district_dev as dd
    from scripts import paper1_second_run as sr
    from scripts.retrieval_baseline import predict_one

    sr.setup_retrieval()
    want = set(case_ids)
    full = {c["case_id"]: c for c in dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon") if c["case_id"] in want}
    return {cid: predict_one(full[cid]) for cid in case_ids}


def verify_model() -> None:
    import hashlib

    h = hashlib.sha256((MODEL_DIR / "pytorch_model.bin").read_bytes()).hexdigest()
    if h != MODEL_SHA256:
        raise SystemExit(f"Refusing: InLegalBERT weights hash {h} does not match the published {MODEL_SHA256}")


def bert_oof(rows: list[dict], texts: list[str], folds, log=print, train_frac: float = 1.0, only_folds=None, trunc: str = "head") -> dict:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    verify_model()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    if trunc == "head":
        enc = tok(texts, truncation=True, max_length=BERT["max_len"], padding=False)
    else:   # R5 (24 Nov 2026): a different 512-token window of the same text; 'head' (default) is the registered behaviour
        full = tok(texts, truncation=False, padding=False)
        body_len = BERT["max_len"] - 2
        ids_out, mask_out = [], []
        for ids in full["input_ids"]:
            body = ids[1:-1]
            if len(body) > body_len:
                body = body[-body_len:] if trunc == "tail" else body[: body_len // 2] + body[-(body_len - body_len // 2):]
            ids_out.append([ids[0]] + body + [ids[-1]])
            mask_out.append([1] * len(ids_out[-1]))
        enc = {"input_ids": ids_out, "attention_mask": mask_out}
    y = np.array([r["y"] for r in rows]).astype(int)
    w = np.array([r["w"] for r in rows], dtype=float)
    out = np.zeros(len(rows), dtype=bool)

    def batches(idx, shuffle):
        idx = list(idx)
        if shuffle:
            np.random.shuffle(idx)
        for s in range(0, len(idx), BERT["batch"]):
            b = idx[s: s + BERT["batch"]]
            feats = tok.pad({"input_ids": [enc["input_ids"][i] for i in b], "attention_mask": [enc["attention_mask"][i] for i in b]}, return_tensors="pt")
            yield b, feats

    for k in sorted(set(folds)):
        if only_folds is not None and k not in only_folds:
            continue
        t0 = time.time()
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        if train_frac < 1.0:   # data-scaling runs (S-D, 24 Nov 2026): a seeded random share of the training rows; the default 1.0 changes nothing
            tr = np.sort(np.random.RandomState(SEED + int(k)).choice(tr, int(round(train_frac * len(tr))), replace=False))
        model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR), num_labels=2, use_safetensors=False).to(dev)
        # class weights: balanced over the training fold, counting each row with its inverse-probability weight
        tot = w[tr].sum()
        cw = torch.tensor([tot / (2 * w[tr][y[tr] == c].sum()) for c in (0, 1)], dtype=torch.float32, device=dev)
        opt = torch.optim.AdamW(model.parameters(), lr=BERT["lr"], weight_decay=BERT["weight_decay"])
        steps = BERT["epochs"] * int(np.ceil(len(tr) / BERT["batch"] / BERT["grad_accum"]))
        sch = get_linear_schedule_with_warmup(opt, int(BERT["warmup"] * steps), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=BERT["fp16"])
        model.train()
        for ep in range(BERT["epochs"]):
            n = 0
            for i, (b, feats) in enumerate(batches(tr, True)):
                feats = {kk: v.to(dev) for kk, v in feats.items()}
                with torch.autocast("cuda", dtype=torch.float16, enabled=BERT["fp16"]):
                    logits = model(**feats).logits
                lossv = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(y[b], device=dev), weight=cw, reduction="none")
                loss = (lossv * torch.tensor(w[b], dtype=torch.float32, device=dev)).sum() / torch.tensor(w[b], dtype=torch.float32, device=dev).sum() / BERT["grad_accum"]
                scaler.scale(loss).backward()
                if (i + 1) % BERT["grad_accum"] == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad()
                    sch.step()
                n += len(b)
            log(f"  fold {k}: epoch {ep + 1}/{BERT['epochs']} done ({n:,} rows, {time.time() - t0:.0f}s)")
        model.eval()
        with torch.no_grad():
            for b, feats in batches(te, False):
                feats = {kk: v.to(dev) for kk, v in feats.items()}
                with torch.autocast("cuda", dtype=torch.float16, enabled=BERT["fp16"]):
                    out[b] = (model(**feats).logits.argmax(-1) == 1).cpu().numpy()
        log(f"  fold {k}: predicted {len(te):,} rows in {time.time() - t0:.0f}s total")
        del model, opt
        torch.cuda.empty_cache()
    return {r["case_id"]: {"claimant_prevailed_ai": bool(p)} for r, p in zip(rows, out)}


def view_rows(rule: str):
    """Winner-task rows of the registered case set (lean rerun population, fact-free filter on) for tag rule v1 or v2, with court, weight and both texts."""
    from scripts import paper1_second_run_analyze as an

    rows, *_ = an.load(OUT, DATA / "paper1/second_run_v2/predictions.json")
    v = an.view(rows, rule, True)
    cases = {c["case_id"]: c for c in json.loads((DATA / "eval_judgments_with_signals.json").read_text(encoding="utf-8")) if c.get("case_id")}
    ext = {json.loads(l)["case_id"]: json.loads(l) for l in (DATA / "paper1/extractive_v2/extractive_inputs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    from scripts.paper1_second_run import cap_text
    for r in v:
        r["description"] = cases[r["case_id"]]["case_description"]
        r["extract"] = cap_text(ext[r["case_id"]]["text"])[0]
    return v


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bert")
    b.add_argument("--input", choices=["description", "extract"], required=True)
    b.add_argument("--rule", choices=["v1", "v2"], default="v1")
    bc = sub.add_parser("bert-contested", help="same fine-tuning, same settings, seed and registered folds, but TRAINED AND SCORED ON CONTESTED ROWS ONLY (24 Nov 2026, P3)")
    bc.add_argument("--input", choices=["description", "extract"], required=True)
    sub.add_parser("retrieval", help="compute the retrieval-only top-1 baseline for every case of the registered case set (offline; no model)")
    a = ap.parse_args()
    os.environ.pop("SARVAM_API_KEY", None)
    os.environ["DIGINYAYA_USE_LLM"] = "0"
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "retrieval":
        os.environ["DIGINYAYA_LLM_PROVIDER"] = "mock"
        import tempfile

        os.environ["DIGINYAYA_DB"] = str(Path(tempfile.gettempdir()) / "diginyaya_retrieval_top1.db")
        sec = json.loads((DATA / "paper1/second_run_v2/predictions.json").read_text(encoding="utf-8"))
        ids = [c["case_id"] for c in sec["cases"]]
        from app import db

        db.init_db()
        t0 = time.time()
        res = compute_retrieval_top1(ids)
        RETRIEVAL_FILE.write_text(json.dumps({"system": "retrieval_top1", "n": len(ids), "predictions": res}, indent=1), encoding="utf-8")
        print(f"wrote {RETRIEVAL_FILE}: {len(res):,} cases, abstentions {sum(1 for p in res.values() if p.get('abstained')):,} ({time.time() - t0:.0f}s)")
        return 0
    if a.cmd == "bert-contested":
        v = view_rows("v1")
        allfolds = fold_ids(v)
        idx = [i for i, r in enumerate(v) if r["ending"] in ("decreed", "dismissed")]
        rows, fo = [v[i] for i in idx], allfolds[idx]
        print(f"contested-only: {len(rows):,} rows of {len(v):,}; fold sizes {np.bincount(fo).tolist()}", flush=True)
        t0 = time.time()
        preds = bert_oof(rows, [r[a.input] for r in rows], fo, log=lambda s: print(s, flush=True))
        f = OUT / f"inlegalbert_{a.input}_v1_contested.json"
        f.write_text(json.dumps({"system": f"inlegalbert_{a.input}_contested_only", "rule": "v1", "settings": BERT, "seed": SEED, "model_sha256": MODEL_SHA256,
                                 "folds": {r["case_id"]: int(k) for r, k in zip(rows, fo)}, "predictions": preds, "seconds": round(time.time() - t0)}, indent=1), encoding="utf-8")
        print(f"wrote {f} ({time.time() - t0:.0f}s)", flush=True)
        return 0
    v = view_rows(a.rule)
    folds = fold_ids(v)
    print(f"{a.rule} view: {len(v):,} winner-task rows, {len(set(r['court'] for r in v))} courts; fold sizes {np.bincount(folds).tolist()}", flush=True)
    t0 = time.time()
    preds = bert_oof(v, [r[a.input] for r in v], folds, log=lambda s: print(s, flush=True))
    f = OUT / f"inlegalbert_{a.input}_{a.rule}.json"
    f.write_text(json.dumps({"system": f"inlegalbert_{a.input}", "rule": a.rule, "settings": BERT, "seed": SEED, "model_sha256": MODEL_SHA256,
                             "folds": {r["case_id"]: int(k) for r, k in zip(v, folds)}, "predictions": preds, "seconds": round(time.time() - t0)}, indent=1), encoding="utf-8")
    print(f"wrote {f} ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
