"""A3 (registration entry 'A3 and A1', 30 Nov 2026): missing-extract selection check and row-set check for H1 and H2 fully contested rows.

Counts and stored predictions only. No model call, nothing rescored; H1 and H2 were scored once and nothing here replaces those results.
  1. Claimant win rate with against without a v2 extract (counts, Wilson intervals, court-cluster bootstrap difference).
  2. Row sets, by case id, of every method that has stored predictions, compared with assert_same_rows BEFORE any metric is recomputed.

Run:  python -X utf8 audits/own/a3_missing_extracts.py        Output: audits/own/a3_missing_extracts.md and .json
Exit code 0 = row sets identical; 2 = they differ (the report is still written).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACK = HERE.parents[1] / "backend"
os.chdir(BACK)
sys.path.insert(0, str(BACK))

import numpy as np  # noqa: E402

import scripts.h2_run_score as h2  # noqa: E402
import scripts.paper1_district_dev as dd  # noqa: E402
from scripts.row_set_guard import RowSetMismatch, assert_same_rows  # noqa: E402

REPS, SEED = 10000, 20261130
P1 = h2.DATA / "paper1"


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def boot_rate_diff(courts_a, y_a, courts_b, y_b, reps: int = REPS, seed: int = SEED) -> dict:
    """Court-cluster bootstrap of rate(A) - rate(B) with courts resampled jointly over both groups."""
    ucl = sorted(set(courts_a) | set(courts_b))
    ix = {c: i for i, c in enumerate(ucl)}
    k = len(ucl)
    na, wa, nb, wb = (np.zeros(k) for _ in range(4))
    for c, y in zip(courts_a, y_a):
        na[ix[c]] += 1
        wa[ix[c]] += float(y)
    for c, y in zip(courts_b, y_b):
        nb[ix[c]] += 1
        wb[ix[c]] += float(y)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(reps, k))
    W = np.stack([np.bincount(d, minlength=k) for d in draws]).astype(float)
    dena, denb = W @ na, W @ nb
    ok = (dena > 0) & (denb > 0)
    diff = (W @ wa)[ok] / dena[ok] - (W @ wb)[ok] / denb[ok]
    return {"diff": float(sum(y_a) / len(y_a) - sum(y_b) / len(y_b)), "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))], "courts": k, "valid_replicates": int(ok.sum())}


def load(name: str, dirname: str) -> dict:
    hs, L, newx, pcat, rows = h2.rows_for(dirname, False)
    fc_all = [r for r in L.values() if r.get("v1") in hs.CONTESTED and r.get("doc_type") == "judgment" and r.get("kept") and r.get("y") is not None]
    ids_ext = {r["case_id"] for r in rows}
    with_x = [r for r in fc_all if r["case_id"] in ids_ext]
    without_x = [r for r in fc_all if r["case_id"] not in ids_ext]
    out = P1 / dirname
    ck = dd.Checkpoint(out / "chh2_checkpoint.jsonl")
    sarvam = [r["case_id"] for r in fc_all if isinstance(ck.get("C", r["case_id"]), dict) and ck.get("C", r["case_id"]).get("claimant_win_probability") is not None]
    lora = json.loads((P1 / "llm_lora" / ("pred_heldout_apts.json" if name == "H1" else "pred_heldout_apts2.json")).read_text(encoding="utf-8"))["prob"]
    bert = None
    if name == "H1":
        bp = json.loads((out / "bert_preds.json").read_text(encoding="utf-8"))["predictions"]
        bert = {"all_contested_predictions": len(bp), "fully_contested_with_prediction": [r["case_id"] for r in fc_all if r["case_id"] in bp], "answered_with_prediction": [i for i in sarvam if i in bp]}
    return {"hs": hs, "L": L, "fc_all": fc_all, "with": with_x, "without": without_x, "sarvam": sarvam, "lora": list(lora), "bert": bert, "pcat": pcat, "rows_for_ids": [r["case_id"] for r in rows]}


def main() -> int:
    res, rowset_ok, lines = {}, True, []
    for name, d in (("H1", h2.DIR1), ("H2", h2.DIR2)):
        S = load(name, d)
        w, wo = S["with"], S["without"]
        yw = np.array([bool(r["y"]) for r in w])
        yo = np.array([bool(r["y"]) for r in wo])
        r = {"fully_contested": len(S["fc_all"]), "with_extract": len(w), "without_extract": len(wo),
             "claimant_rate_with": float(yw.mean()), "claimant_rate_without": float(yo.mean()) if len(yo) else None,
             "wilson_with": wilson(int(yw.sum()), len(yw)), "wilson_without": wilson(int(yo.sum()), len(yo)),
             "diff_without_minus_with": None, "courts_with": len({x["complex"] for x in w}), "courts_without": len({x["complex"] for x in wo}),
             "without_by_state": {}, "with_by_state": {}}
        if len(yo):
            b = boot_rate_diff([x["complex"] for x in wo], yo, [x["complex"] for x in w], yw)
            r["diff_without_minus_with"] = b
        for grp, key in ((w, "with_by_state"), (wo, "without_by_state")):
            for st in sorted({x["complex"].split("-")[0] for x in grp}):
                sub = [x for x in grp if x["complex"].split("-")[0] == st]
                r[key][st] = {"n": len(sub), "claimant_rate": float(np.mean([bool(x["y"]) for x in sub]))}
        # Row sets, by case id, as the registered code uses them
        sets = {"rows with a v2 extract (rows_for; TF-IDF and case type pairs)": S["rows_for_ids"],
                "frozen Sarvam prompt: parsed answer": S["sarvam"],
                "LoRA Qwen stored probabilities": S["lora"]}
        if S["bert"] is not None:
            sets["InLegalBERT: fully contested rows with a stored prediction"] = S["bert"]["fully_contested_with_prediction"]
        r["row_set_sizes"] = {k: len(set(v)) for k, v in sets.items()}
        try:
            n = assert_same_rows(sets, context=name)
            r["row_sets_identical"], r["row_set_size"] = True, n
        except RowSetMismatch as e:
            r["row_sets_identical"], r["row_set_error"] = False, str(e)
            rowset_ok = False
        if S["bert"] is not None:
            r["inlegalbert_note"] = {"all_contested_predictions": S["bert"]["all_contested_predictions"], "answered_with_prediction": len(S["bert"]["answered_with_prediction"])}
        res[name] = r

    (HERE / "a3_missing_extracts.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    L = ["# A3: missing-extract selection check and row-set check (H1 and H2 fully contested rows)", "",
         "Generated by `audits/own/a3_missing_extracts.py` (registration entry 'A3 and A1', 30 Nov 2026). Counts and stored predictions only; no model call; nothing rescored. 95% intervals: Wilson for a rate; court-cluster bootstrap (10,000 replicates, seed 20261130) for a difference.", "",
         "## 1. Claimant win rate with against without an extract", "",
         "| Set | Fully contested | With extract | Without extract | Claimant rate with (Wilson) | Claimant rate without (Wilson) | Without minus with (court-cluster 95% CI) |", "|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        dm = r["diff_without_minus_with"]
        L.append(f"| {name} | {r['fully_contested']:,} | {r['with_extract']:,} | {r['without_extract']:,} | {pct(r['claimant_rate_with'])} ({pct(r['wilson_with'][0])} to {pct(r['wilson_with'][1])}) | "
                 f"{pct(r['claimant_rate_without'])} ({pct(r['wilson_without'][0])} to {pct(r['wilson_without'][1])}) | "
                 + (f"{100 * dm['diff']:+.1f} pts ({100 * dm['ci95'][0]:+.1f} to {100 * dm['ci95'][1]:+.1f}; {dm['courts']} courts)" if dm else "n/a") + " |")
    L += ["", "By state (the court code prefix: 2 = Andhra Pradesh, 29 = Telangana):", ""]
    for name, r in res.items():
        L.append(f"* {name}, with extract: " + "; ".join(f"state {k}: n {v['n']}, claimant {pct(v['claimant_rate'])}" for k, v in r["with_by_state"].items()) + ". Without extract: " + "; ".join(f"state {k}: n {v['n']}, claimant {pct(v['claimant_rate'])}" for k, v in r["without_by_state"].items()) + ".")
    L += ["", "## 2. Row sets of the methods that have stored predictions (compared by case id)", "",
          "| Set | Method (row set as the registered code builds it) | Rows |", "|---|---|---|"]
    for name, r in res.items():
        for k, v in r["row_set_sizes"].items():
            L.append(f"| {name} | {k} | {v:,} |")
    L += [""]
    for name, r in res.items():
        L.append(f"* **{name}:** " + (f"all listed row sets are identical ({r['row_set_size']:,} rows)." if r["row_sets_identical"] else f"**ROW SETS DIFFER**: {r['row_set_error']}"))
        if "inlegalbert_note" in r:
            L.append(f"  * InLegalBERT stored predictions cover {r['inlegalbert_note']['all_contested_predictions']:,} contested rows with an extract (fully contested and candidate contested); the {r['row_set_size'] if r['row_sets_identical'] else '?'} fully contested rows used in the paired comparison are a subset of them.")
    L += ["", "InLegalBERT has no H2 predictions (the registered H1 run only), so it is not a method in the H2 row-set check.",
          "Case type is also reported by the paper on ALL fully contested rows (rows without an extract get the unknown category); that is a separate, labelled variant and is not part of any paired comparison.", ""]
    (HERE / "a3_missing_extracts.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0 if rowset_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
