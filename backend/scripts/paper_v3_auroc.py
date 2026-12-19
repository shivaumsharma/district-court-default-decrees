"""R15 (docs/paper/PREREGISTRATION.md, 27 Nov 2026): threshold-free check of the four-shot non-debt signal. CPU only; stored probabilities; nothing re-run; no test id.

  python -X utf8 -m scripts.paper_v3_auroc     (from backend/)    Output: data_cache/paper1/review_fixes/paper_v3_auroc.json, docs/paper/PAPER_V3_AUROC.md
AUROC of the four-shot probability against the AUROC of the pre-decision case-type score on the dev non-debt fully contested rows and the H1 non-debt answered rows; paired court-cluster bootstrap (10,000 replicates).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import scripts.fewshot_run as fr  # noqa: E402
import scripts.paper1_d6 as d6  # noqa: E402
import scripts.paper1_district_dev as dd  # noqa: E402
import scripts.paper1_review_fixes as rf  # noqa: E402
from scripts.paper1_bundle_posthoc import ci  # noqa: E402

REPS = 10000
ROOT = Path(__file__).resolve().parents[2]
DEBT = "small_claims_debt_recovery"


def aur(y, s):
    return float(d6.auc_weighted(y, s, np.ones(len(y))))


def block(y, courts, sc: dict) -> dict:
    """sc: name -> score vector. The first entry is the reference (case type)."""
    names = list(sc)
    boots = {k: d6.boot_auc(y, v, courts, reps=REPS) for k, v in sc.items()}
    ref = names[0]
    out = {"n": int(len(y)), "clusters": len(set(courts)), "claimant_rate": float(y.mean())}
    for k in names:
        out[k] = {"auroc": aur(y, sc[k]), "ci95": ci(boots[k])}
        if k != ref:
            out[k]["minus_" + ref] = {"diff": aur(y, sc[k]) - aur(y, sc[ref]), "ci95": ci(boots[k] - boots[ref])}
    return out


def main() -> int:
    sup, an = rf.sup, rf.an
    v, ctx = rf.load_view("v1")
    folds = np.array(ctx["folds"])
    idx = [i for i, r in enumerate(v) if r["ending"] in an.CONTESTED]
    con = [v[i] for i in idx]
    fcon = folds[idx]
    ids = [r["case_id"] for r in con]
    y_all = np.array([bool(r["y"]) for r in con])
    courts_all = np.array([r["court"] for r in con], dtype=object)
    ct = np.array(d6.casetype_scores(con, fcon, category_source="pre_decision"))
    pc = sup.pre_decision_categories(con, fcon)
    fcj = json.loads((rf.OUT / "fully_contested.json").read_text(encoding="utf-8"))["cases"]
    K = np.array([bool(fcj[i]["kept"]) for i in ids])
    nd = K & np.array([pc[i] != DEBT for i in ids])
    ck = dd.Checkpoint(fr.CK)
    fs = np.array([ck.get(fr.SYSTEM, i)["claimant_win_probability"] if isinstance(ck.get(fr.SYSTEM, i), dict) else np.nan for i in ids])
    zs_probs = d6.load_probs()
    zs = np.array([zs_probs[i]["claimant_win_probability"] if i in zs_probs else np.nan for i in ids])
    res = {"dev": {}, "h1": {}}
    for name, m in (("fully_contested", K), ("non_debt", nd)):
        mm = m & ~np.isnan(fs) & ~np.isnan(zs)
        res["dev"][name] = block(y_all[mm], list(courts_all[mm]), {"case_type": ct[mm], "four_shot": fs[mm], "frozen_prompt_zero_shot": zs[mm]})
    hs, L, newx, pcat, rows = fr._h1_rows()
    enc, ctm, _t, _ = hs.dev_fits()
    ckh = dd.Checkpoint(fr.CK_H1)
    ans = [d for d in rows if isinstance(ckh.get(fr.SYSTEM, d["case_id"]), dict)]
    y = np.array([d["y"] for d in ans], bool)
    p = np.array([ckh.get(fr.SYSTEM, d["case_id"])["claimant_win_probability"] for d in ans])
    sc = ctm.predict_proba(enc.transform(np.array([[str(pcat[d["case_id"]])] for d in ans])))[:, 1]
    ckz = dd.Checkpoint(hs.DATA / "paper1" / "heldout_apts" / "chh2_checkpoint.jsonl")
    zz = [ckz.get("C", d["case_id"]) for d in ans]
    okz = np.array([isinstance(x, dict) and x.get("claimant_win_probability") is not None for x in zz])
    pz = np.array([x["claimant_win_probability"] if o else np.nan for x, o in zip(zz, okz)])
    cts = [d["complex"] for d in ans]
    res["h1"]["non_debt"] = block(y, cts, {"case_type": sc, "four_shot": p})
    res["h1"]["non_debt_zero_shot_rows"] = block(y[okz], [c for c, o in zip(cts, okz) if o], {"case_type": sc[okz], "zero_shot_frozen_prompt": pz[okz]})
    z = res["h1"]["non_debt_zero_shot_rows"]
    (rf.OUT / "paper_v3_auroc.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    f = lambda x: f"{x:.3f}"  # noqa: E731
    g = lambda d: f"{d['diff']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f})"  # noqa: E731
    L2 = ["# R15: threshold-free check of the four-shot signal (AUROC, paired court-cluster bootstrap)", ""]
    for part, d in (("Dev fully contested", res["dev"]["fully_contested"]), ("Dev non-debt", res["dev"]["non_debt"]), ("H1 non-debt", res["h1"]["non_debt"])):
        line = f"**{part}** (n {d['n']}, {d['clusters']} courts, claimant rate {100 * d['claimant_rate']:.1f}%): case type {f(d['case_type']['auroc'])}; four-shot {f(d['four_shot']['auroc'])} (minus case type {g(d['four_shot']['minus_case_type'])})"
        if "frozen_prompt_zero_shot" in d:
            line += f"; zero-shot frozen prompt {f(d['frozen_prompt_zero_shot']['auroc'])} (minus case type {g(d['frozen_prompt_zero_shot']['minus_case_type'])})"
        L2.append(line + ".")
    L2.append(f"**H1 non-debt, zero-shot frozen prompt (addendum; {z['n']} rows with a parsed answer):** case type {f(z['case_type']['auroc'])}; zero-shot {f(z['zero_shot_frozen_prompt']['auroc'])} (minus case type {g(z['zero_shot_frozen_prompt']['minus_case_type'])}).")
    (ROOT / "docs" / "paper" / "PAPER_V3_AUROC.md").write_text("\n".join(L2) + "\n", encoding="utf-8")
    print("\n".join(L2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
