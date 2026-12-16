"""Review-fixes analyses on the district DEV split (22 Nov 2026; every analysis here was DEFINED AFTER DEVELOPMENT RESULTS WERE SEEN and is exploratory unless
the prereg changelog says otherwise). Cached dev outputs only: no API call, no test-split case, no answer key. Outputs: data_cache/paper1/review_fixes/.

  python -m scripts.paper1_review_fixes participation     # 2.1 participation x ending, size of the flaw, main table by participation groups
  python -m scripts.paper1_review_fixes design            # 2.2 2x2 design, fixed-mix accuracy, default-share curve, 2.3 abstention
  python -m scripts.paper1_review_fixes tests             # 2.4 cluster-adjusted McNemar + Holm incl. both best-LLM candidates
  python -m scripts.paper1_review_fixes baselines         # 2.5 extra baselines, 2.6 procedure-only debug and the length check
  python -m scripts.paper1_review_fixes memorisation      # 2.9 metadata-only count of cases decided after June 2025
  python -m scripts.paper1_review_fixes table             # 2.11 regenerate the dev results table (old one kept)

Naming: the condition called "at filing" in earlier files is called "procedure-masked" here and in the paper (code identifiers d_zsr_at_filing, x_zsr_at_filing
and the like are unchanged; ALIAS below maps them).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from scripts import paper1_results_table as rt  # noqa: E402
from scripts import paper1_second_run_analyze as an  # noqa: E402
from scripts import paper1_stats as ps  # noqa: E402
from scripts import paper1_supervised as sup  # noqa: E402

DATA = an.DATA
OUT = DATA / "paper1" / "review_fixes"
REPS = 4000
ALIAS = {"d_zsr_at_filing": "procedure-masked (description)", "x_zsr_at_filing": "procedure-masked (v2 extract)"}   # 22 Nov rename: "at filing" -> "procedure-masked"
PART = {True: "appeared", False: "absent", None: "unclear"}
GROUPS_END = {"all winner-task": lambda r: True, "candidate contested": lambda r: r["ending"] in an.CONTESTED, "ex parte": lambda r: r["ending"] == "ex_parte_decreed"}
GROUPS_PART = {"defendant appeared": lambda r: r["respondent_appeared"] is True, "defendant absent": lambda r: r["respondent_appeared"] is False,
               "unclear": lambda r: r["respondent_appeared"] is None}


def label_of(key: str) -> str:
    base = {k: lab for k, lab, _ in rt.ROWS}.get(key, key)
    return base.replace("at filing", "procedure-masked").replace("zsr at filing", "zsr procedure-masked")


def load_view(rule: str = "v1"):
    """The registered dev case set (fact-free filter on, winner task) with every system's predictions attached, as in paper1_results_table.build."""
    os.environ.pop("SARVAM_API_KEY", None)
    os.environ["DIGINYAYA_USE_LLM"] = "0"
    from scripts.procedural_cue_probe import load_raw

    rows, sec, missing_first, lens = an.load(DATA / "paper1/results", DATA / "paper1/second_run_v2/predictions.json")
    want = {r["case_id"] for r in rows}
    allc = {c["case_id"]: c for c in json.loads((DATA / "eval_judgments_with_signals.json").read_text(encoding="utf-8")) if c.get("case_id") in want}
    desc = {k: c.get("case_description") or "" for k, c in allc.items()}
    raw = {k: load_raw(c) for k, c in allc.items()}
    fst = json.loads((DATA / "paper1/district_dev_prelim/predictions.json").read_text(encoding="utf-8"))
    meta = {c["case_id"]: {"state": c.get("state"), "year": c.get("year")} for c in fst["cases"]}
    dpath = DATA / "paper1/second_run_desc/predictions.json"
    dd_ = json.loads(dpath.read_text(encoding="utf-8"))
    idx = {c["case_id"]: i for i, c in enumerate(dd_["cases"])}
    assert set(idx) == want, "the description run's population differs from the registered case set"
    for r in rows:
        for k, preds in dd_["predictions"].items():
            r["preds"][k] = preds[idx[r["case_id"]]]
    v = an.view(rows, rule, True)
    folds = sup.fold_ids(v)
    extra = {"case_type_lr": sup.case_type_oof(v, folds), "tfidf_lr": sup.tfidf_oof(v, [desc[r["case_id"]] for r in v], folds),
             "procedure_only": sup.procedure_only_oof(v, raw, folds), "metadata_length": sup.metadata_length_oof(v, meta, desc, folds)}
    if sup.RETRIEVAL_FILE.exists():
        rtp = json.loads(sup.RETRIEVAL_FILE.read_text(encoding="utf-8"))["predictions"]
        extra["retrieval_top1"] = {r["case_id"]: rtp[r["case_id"]] for r in v}
    for inp in ("description", "extract"):
        f = sup.OUT / f"inlegalbert_{inp}_{rule}.json"
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            assert all(d["folds"].get(r["case_id"]) == int(k) for r, k in zip(v, folds)), f"{f}: folds differ"
            extra[f"inlegalbert_{inp}"] = d["predictions"]
    for r in v:
        r["preds"] = {**r["preds"], **{k: p[r["case_id"]] for k, p in extra.items()}}
    ctx = {"folds": folds, "desc": desc, "raw": raw, "meta": meta, "population": sec["population"], "lens": lens}
    return v, ctx


def system_keys(v: list[dict]) -> list[str]:
    """Registered systems that have a prediction on at least one contested case, in the dev table's order (plus the strict-only local rows excluded)."""
    con = [r for r in v if r["ending"] in an.CONTESTED]
    return [k for k, _, _ in rt.ROWS if any(r["preds"].get(k) is not None for r in con)]


def group_metrics(v: list[dict], key: str, pred_fn, reps: int = 0, cluster: bool = True) -> dict:
    """Metrics of one system on the rows of v (weighted by the registered weights). A system with no prediction on a row (open models on ex parte rows)
    makes the group 'not run'."""
    if not v:
        return {"n": 0}
    if any(r["preds"].get(key) is None for r in v):
        if all(r["preds"].get(key) is None for r in v):
            return {"n": len(v), "not_run": True}
        return {"n": len(v), "not_run": True, "partial": sum(1 for r in v if r["preds"].get(key) is not None)}
    y = [r["y"] for r in v]
    m = an.metrics(y, [pred_fn(r, key) for r in v], [r["w"] for r in v])
    if reps:
        cl = [r["court"] for r in v]
        m["mcc_ci95"] = ps.clustered_mcc_diff(y, ps.wrong_if_missing(y, [pred_fn(r, key) for r in v]), [True] * len(y), cl, reps=reps)["ci95"]
    return m


def pred_of(r: dict, key: str):
    return r["preds"].get(key)


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def mccs(x):
    return "n/a" if x is None else f"{x:+.3f}"


# ------------------------------------------------------------------------------------------------ 2.1 participation
def tag_all_dev() -> dict:
    """v1 ending tag of EVERY dev case (the frozen keyword rule applied to the cached text), to measure the participation flaw on the whole dev split, not only
    on the registered sample. Checked against the freeze file's per-ending counts."""
    from scripts import input_quality as iq
    from scripts import paper1_district_dev as dd
    from scripts.source_district_court_judgments import classify_disposal

    full = dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")
    out = {}
    for c in full:
        out[c["case_id"]] = {"tag": classify_disposal(iq.doc_text(c)), "doc_type": iq.doc_type(iq.doc_text(c))}
    return out


def participation(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    app = json.loads((DATA / "respondent_appearance.json").read_text(encoding="utf-8"))
    flag = lambda cid: PART[app.get(cid, {}).get("appeared")]  # noqa: E731
    res: dict = {"note": "The respondent-appearance flag is an UNVALIDATED extractor (no human labels yet). Q5 participation labels by a person are pending. "
                         "Everything here describes the flag, not the truth."}
    # (a) the whole dev split
    tags = tag_all_dev()
    freeze = json.loads((Path(__file__).resolve().parents[2] / "docs/paper/district_split_freeze.json").read_text(encoding="utf-8"))["counts"]["ending"]
    cnt = Counter(t["tag"] for t in tags.values())
    res["check_vs_freeze_dev_counts"] = {t: {"computed": cnt.get(t, 0), "freeze": freeze[t]["dev"]} for t in freeze if t != "untagged"}
    full = defaultdict(Counter)
    full_ff = defaultdict(Counter)
    for cid, t in tags.items():
        full[t["tag"]][flag(cid)] += 1
        if t["doc_type"] == "judgment":
            full_ff[t["tag"]][flag(cid)] += 1
    res["all_dev_by_tag"] = {t: dict(c) for t, c in full.items()}
    res["all_dev_by_tag_fact_free_filter_on"] = {t: dict(c) for t, c in full_ff.items()}

    def flaw(tab):
        out = {}
        for name, ends in (("dismissed", ("dismissed",)), ("decreed", ("decreed",)), ("candidate contested (decreed + dismissed)", ("decreed", "dismissed"))):
            c = Counter()
            for e in ends:
                c.update(tab.get(e, {}))
            n = sum(c.values())
            out[name] = {"n": n, "absent": c.get("absent", 0), "appeared": c.get("appeared", 0), "unclear": c.get("unclear", 0),
                         "absent_share": c.get("absent", 0) / n if n else None, "absent_share_of_flagged": c.get("absent", 0) / (c.get("absent", 0) + c.get("appeared", 0))
                         if (c.get("absent", 0) + c.get("appeared", 0)) else None}
        ex = tab.get("ex_parte_decreed", {})
        n = sum(ex.values())
        out["ex parte decreed (for contrast)"] = {"n": n, "absent": ex.get("absent", 0), "appeared": ex.get("appeared", 0), "unclear": ex.get("unclear", 0),
                                                  "absent_share": ex.get("absent", 0) / n if n else None}
        return out
    res["flaw_all_dev"] = flaw(res["all_dev_by_tag"])
    res["flaw_all_dev_fact_free_filter_on"] = flaw(res["all_dev_by_tag_fact_free_filter_on"])
    # (b) the registered case set (v1, filter on), raw and weighted
    v, ctx = load_view("v1")
    reg, regw = defaultdict(Counter), defaultdict(Counter)
    for r in v:
        reg[r["ending"]][PART[r["respondent_appeared"]]] += 1
        regw[r["ending"]][PART[r["respondent_appeared"]]] += r["w"]
    res["registered_set_by_tag_raw"] = {t: dict(c) for t, c in reg.items()}
    res["registered_set_by_tag_weighted"] = {t: {k: round(x, 1) for k, x in c.items()} for t, c in regw.items()}
    res["flaw_registered_set"] = flaw({t: dict(c) for t, c in reg.items()})
    # (c) the main table by participation groups (and the ending groups beside it)
    keys = system_keys(v)
    tab = {}
    for gname, gf in {**GROUPS_PART, **GROUPS_END}.items():
        rows = [r for r in v if gf(r)]
        tab[gname] = {"n": len(rows), "weighted_n": round(sum(r["w"] for r in rows), 1), "base_rate": (sum(r["y"] for r in rows) / len(rows)) if rows else None,
                      "systems": {k: group_metrics(rows, k, pred_of, reps=REPS if gname in ("defendant appeared", "candidate contested") else 0) for k in keys}}
    res["table"] = tab
    res["system_labels"] = {k: label_of(k) for k in keys}
    (OUT / "participation.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (OUT / "PARTICIPATION.md").write_text(format_participation_md(res, keys), encoding="utf-8")
    print("wrote participation.json / PARTICIPATION.md")
    return 0


def format_participation_md(res: dict, keys: list[str]) -> str:
    L = ["# Participation groups on the district DEV split (review fixes, 22 Nov 2026)", "",
         "**DEV ONLY. Defined after development results were seen. Exploratory.** " + res["note"], "",
         "## Check: my tag counts vs the freeze file (dev)", "", "| tag | computed | freeze |", "|---|---|---|"]
    L += [f"| {t} | {c['computed']:,} | {c['freeze']:,} |" for t, c in res["check_vs_freeze_dev_counts"].items()]
    L += ["", "## Ending tag x respondent-appearance flag, ALL dev cases (not only the registered sample)", "",
          "| tag | appeared | absent | unclear |", "|---|---|---|---|"]
    for t, c in sorted(res["all_dev_by_tag"].items()):
        L.append(f"| {t} | {c.get('appeared', 0):,} | {c.get('absent', 0):,} | {c.get('unclear', 0):,} |")
    L += ["", "## Size of the flaw: how many 'candidate contested' cases have an absent defendant (by the flag)", "",
          "| group | n | flagged absent | flagged appeared | unclear | absent share of all | absent share of flagged |", "|---|---|---|---|---|---|---|"]
    for title, key in (("all dev", "flaw_all_dev"), ("all dev, fact-free filter on", "flaw_all_dev_fact_free_filter_on"), ("registered case set (sample)", "flaw_registered_set")):
        for g, d in res[key].items():
            L.append(f"| {title}: {g} | {d['n']:,} | {d['absent']:,} | {d['appeared']:,} | {d['unclear']:,} | {pct(d['absent_share'])} | {pct(d.get('absent_share_of_flagged'))} |")
    L += ["", "## Main dev table rebuilt on participation groups (tag v1 for the winner label, filter on)", "",
          "Groups: defendant appeared / absent / unclear by the (unvalidated) flag. The ending groups follow as the secondary view. Weights are the registered ones. "
          "Local open models ran only on contested cases, so their rows are n/a outside that group until the ex parte run (2.7).", ""]
    for gname, g in res["table"].items():
        L += [f"### {gname} (n = {g['n']:,}, weighted n {g['weighted_n']:,.0f}, claimant base rate {pct(g['base_rate'])})", "",
              "| System | Accuracy | Balanced accuracy | MCC (95% CI, court clusters where shown) | Coverage |", "|---|---|---|---|---|"]
        for k in keys:
            m = g["systems"][k]
            if not m or m.get("not_run") or m.get("n") == 0:
                L.append(f"| {res['system_labels'][k]} | n/a | n/a | n/a | n/a |")
                continue
            ci = m.get("mcc_ci95")
            L.append(f"| {res['system_labels'][k]} | {pct(m['accuracy'])} | {pct(m['balanced_accuracy'])} | {mccs(m['mcc'])}"
                     + (f" ({m['mcc_ci95'][0]:+.3f} to {m['mcc_ci95'][1]:+.3f})" if ci else "") + f" | {pct(m['coverage'])} |")
        L.append("")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ 2.9 memorisation feasibility
def memorisation(args) -> int:
    """How many cases were decided after the model's stated cutoff (30 June 2025)? DEV: the decision date is read from the cached judgment text with the
    registered parser (scripts.memorisation_check.decision_date); only the date is kept. TEST: the test split is touched ONLY through the case-id list and the
    registration-year metadata (source.year) of each case; no judgment text, no label, no prediction is read. The test count after the cutoff is therefore an
    ESTIMATE: registration-year counts in test x the dev share decided after the cutoff within the same registration year (an assumption: test and dev are
    random halves of the same hash split, stratified by ending, state and category)."""
    import datetime as dt

    from scripts.memorisation_check import decision_date
    from scripts.procedural_cue_probe import load_raw

    OUT.mkdir(parents=True, exist_ok=True)
    cutoff = dt.date(2025, 6, 30)
    man = json.loads((DATA / "heldout_manifest_all.json").read_text(encoding="utf-8"))
    dev, test = set(man["dev_ids"]), set(man["test_ids"])
    cases = json.loads((DATA / "eval_judgments_with_signals.json").read_text(encoding="utf-8"))
    reg_year = {c["case_id"]: (c.get("source") or {}).get("year") for c in cases if c.get("case_id") in dev | test}
    dev_by_decision, dev_after_by_reg, dev_by_reg, undated, implausible = Counter(), Counter(), Counter(), 0, 0
    latest_possible = dt.date(2026, 9, 16)       # newest modification time of the downloaded district tar files (prereg section 2 retrieval-date proxy)
    for c in cases:
        cid = c.get("case_id")
        if cid not in dev:
            continue                                   # test text is never opened
        d = decision_date(load_raw(c))
        ry = str(reg_year.get(cid))
        dev_by_reg[ry] += 1
        if d is None:
            undated += 1
            continue
        if d > latest_possible:                       # a date later than the newest download cannot be a decision date (parser picked up another date)
            implausible += 1
            continue
        dev_by_decision[("before 2015" if d.year < 2015 else d.year) if d <= cutoff else "after-cutoff-" + str(d.year)] += 1
        if d > cutoff:
            dev_after_by_reg[ry] += 1
    test_by_reg = Counter(str(reg_year.get(cid)) for cid in test)
    share = {y: dev_after_by_reg[y] / dev_by_reg[y] for y in dev_by_reg if dev_by_reg[y]}
    est = {y: test_by_reg[y] * share.get(y, 0.0) for y in test_by_reg}
    res = {"cutoff": cutoff.isoformat(), "cutoff_source": "vendor-stated Sarvam-105B knowledge cutoff, June 2025 (prereg 20 Nov item b) [VERIFY the exact day; the registered text says June 2025]",
           "dev_n": len(dev), "dev_undated": undated, "dev_implausible_future_date": implausible, "dev_decided_after_cutoff": int(sum(dev_after_by_reg.values())),
           "dev_by_decision_year": {str(k): v for k, v in sorted(dev_by_decision.items(), key=lambda kv: str(kv[0]))},
           "dev_after_cutoff_by_registration_year": dict(sorted(dev_after_by_reg.items())), "dev_by_registration_year": dict(sorted(dev_by_reg.items())),
           "test_n": len(test), "test_by_registration_year": dict(sorted(test_by_reg.items())),
           "test_after_cutoff_estimate": round(sum(est.values()), 1), "test_estimate_method": "registration-year counts in test x dev share decided after the cutoff within that registration year",
           "note": "Test access was limited to ids and registration-year metadata. The decision DATE of a test case was not read (it exists only in the judgment text)."}
    (OUT / "memorisation_feasibility.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    L = ["# S3 memorisation check: how many cases were decided after the cutoff? (dev counted, test estimated)", "",
         f"Cutoff {res['cutoff']} ({res['cutoff_source']}).", "",
         f"* Dev: {res['dev_n']:,} cases; decision date unreadable for {undated:,} and implausible (after the newest download, 2026-09-16) for {implausible:,}; **decided after the cutoff: {res['dev_decided_after_cutoff']:,}**.",
         f"* Test (ids and registration year only): {res['test_n']:,} cases; **estimated decided after the cutoff: {res['test_after_cutoff_estimate']:,.0f}** (method: {res['test_estimate_method']}).", "",
         "| dev decision year | cases |", "|---|---|"]
    L += [f"| {k} | {v:,} |" for k, v in res["dev_by_decision_year"].items()]
    L += ["", "| registration year | dev cases | dev decided after cutoff | test cases | test after-cutoff estimate |", "|---|---|---|---|---|"]
    for y in sorted(set(dev_by_reg) | set(test_by_reg)):
        if dev_after_by_reg.get(y) or int(y) >= 2022 if y.isdigit() else True:
            L.append(f"| {y} | {dev_by_reg.get(y, 0):,} | {dev_after_by_reg.get(y, 0):,} | {test_by_reg.get(y, 0):,} | {est.get(y, 0):.0f} |")
    L += ["", res["note"]]
    (OUT / "MEMORISATION_FEASIBILITY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:8]))
    return 0


# ------------------------------------------------------------------------------------------------ 2.2 2x2 design, fixed mix, default-share curve; 2.3 abstention
FIGURE_SYSTEMS = ["always_claimant", "case_type_lr", "inlegalbert_description", "tfidf_lr", "d_zs", "first_zsr (description)", "d_zsr_at_filing", "d_pipeline_gate_off",
                  "first_pipeline_gated (description)"]


def rank_desc(vals: dict) -> dict:
    order = sorted((k for k, x in vals.items() if x is not None), key=lambda k: -vals[k])
    return {k: i + 1 for i, k in enumerate(order)}


def spearman(a: dict, b: dict) -> float | None:
    ks = [k for k in a if k in b]
    if len(ks) < 3:
        return None
    ra, rb = rank_desc({k: a[k] for k in ks}), rank_desc({k: b[k] for k in ks})
    n = len(ks)
    d2 = sum((ra[k] - rb[k]) ** 2 for k in ks)
    return 1 - 6 * d2 / (n * (n * n - 1))


def answered_only(v: list[dict], key: str) -> dict:
    """Abstention (2.3): metrics over ANSWERED cases only, confusion matrix, and the zero-credit numbers beside them."""
    y_all = [r["y"] for r in v]
    ans = [(r["y"], an.answer(r["preds"].get(key))) for r in v]
    ans = [(y, a) for y, a in ans if a is not None]
    tp = sum(1 for y, a in ans if y and a)
    fn = sum(1 for y, a in ans if y and not a)
    fp = sum(1 for y, a in ans if not y and a)
    tn = sum(1 for y, a in ans if not y and not a)
    n = len(ans)
    full = an.metrics(y_all, [r["preds"].get(key) for r in v])
    return {"n_all": len(v), "n_answered": n, "coverage": n / len(v) if v else None,
            "answered_only": {"accuracy": (tp + tn) / n if n else None, "mcc": ps._mcc(tp, fn, fp, tn) if n else None,
                              "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
                              "claimant_recall": tp / (tp + fn) if tp + fn else None, "respondent_recall": tn / (tn + fp) if tn + fp else None},
            "zero_credit_all_cases": {"accuracy": full["accuracy"], "balanced_accuracy": full["balanced_accuracy"]},
            "sensitivity_abstain_is_opposite_answer": {"mcc": full["mcc"], "note": "the registered convention (abstention scored as the opposite of the real winner); kept only as a labelled sensitivity row"},
            "abstained": len(v) - n}


def risk_coverage(v: list[dict], key: str, conf_key: str | None = None, steps: int = 20) -> list[dict]:
    """Answered cases sorted by the pipeline's own confidence (high first); accuracy among the top fraction of ALL cases (coverage on the x axis)."""
    rows = []
    for r in v:
        p = r["preds"].get(conf_key or key)
        a = an.answer(r["preds"].get(key))
        c = p.get("confidence") if isinstance(p, dict) else None
        if a is not None and isinstance(c, (int, float)):
            rows.append((c, a == r["y"]))
    rows.sort(key=lambda t: -t[0])
    out = []
    for i in range(1, steps + 1):
        k = max(1, round(len(rows) * i / steps))
        top = rows[:k]
        out.append({"coverage_of_all": k / len(v), "accuracy": sum(1 for _, ok in top if ok) / k, "risk": 1 - sum(1 for _, ok in top if ok) / k, "n": k})
    return out


def design(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    v, ctx = load_view("v1")
    keys = system_keys(v)
    con = [r for r in v if r["ending"] in an.CONTESTED]
    ex = [r for r in v if r["ending"] == "ex_parte_decreed"]
    res = {"note": "DEV ONLY; defined after development results were seen; exploratory. Tag rule v1 (primary), fact-free filter on, registered weights.",
           "n_all": len(v), "n_contested": len(con), "n_ex_parte_rows": len(ex), "weighted_default_share": sum(r["w"] for r in ex) / sum(r["w"] for r in v)}
    rows = {}
    for k in keys:
        a_all = group_metrics(v, k, pred_of)
        a_con = group_metrics(con, k, pred_of, reps=REPS)
        a_ex = group_metrics(ex, k, pred_of)
        by_end = {e: group_metrics([r for r in v if r["ending"] == e], k, pred_of) for e in ("decreed", "dismissed", "ex_parte_decreed")}
        rows[k] = {"label": label_of(k), "pooled_all": a_all, "candidate_contested": a_con, "ex_parte": a_ex, "by_ending": by_end}
    res["systems"] = rows
    # fixed-mix accuracy: sum over endings of (stated mix share x within-ending accuracy)
    wt = defaultdict(float)
    for r in v:
        wt[r["ending"]] += r["w"]
    tot = sum(wt.values())
    cd = wt["decreed"] / (wt["decreed"] + wt["dismissed"])
    mixes = {"registered weighted mix (dev population of winner-task cases)": {e: wt[e] / tot for e in wt},
             "50% default / 50% candidate contested": {"ex_parte_decreed": 0.5, "decreed": 0.5 * cd, "dismissed": 0.5 * (1 - cd)},
             "contested only (0% default)": {"ex_parte_decreed": 0.0, "decreed": cd, "dismissed": 1 - cd},
             "default only (100% default)": {"ex_parte_decreed": 1.0, "decreed": 0.0, "dismissed": 0.0}}
    res["mixes"] = {m: {e: round(x, 4) for e, x in d.items()} for m, d in mixes.items()}
    for k in keys:
        be = rows[k]["by_ending"]
        rows[k]["fixed_mix_accuracy"] = {m: (None if any(be[e].get("not_run") or be[e].get("n") == 0 for e in d if d[e] > 0)
                                             else sum(d[e] * be[e]["accuracy"] for e in d if d[e] > 0)) for m, d in mixes.items()}
    # default-share curve: pooled accuracy = s * accuracy(default) + (1 - s) * accuracy(candidate contested)
    grid = [i / 20 for i in range(21)]
    curve = {}
    for k in keys:
        ad, ac = rows[k]["ex_parte"].get("accuracy"), rows[k]["candidate_contested"].get("accuracy")
        if ad is not None and ac is not None:
            curve[k] = [{"default_share": s, "pooled_accuracy": s * ad + (1 - s) * ac} for s in grid]
    res["default_share_curve"] = curve
    # reversal: ranks by pooled accuracy vs by contested MCC
    # C6 (24 Nov 2026): the gated pipeline abstains on about half of the cases, so its pooled accuracy and its MCC are not comparable with systems that always answer; it is kept in every
    # table and in the selective-prediction results but is NOT ranked (not in the rank dictionaries, not in the Spearman correlation, not in panel (a) of the figure).
    RANK_EXCLUDED = {"first_pipeline_gated (description)"}
    pooled = {k: rows[k]["pooled_all"].get("accuracy") for k in keys if not rows[k]["pooled_all"].get("not_run") and k not in RANK_EXCLUDED}
    mcc_c = {k: rows[k]["candidate_contested"].get("mcc") for k in keys if not rows[k]["candidate_contested"].get("not_run") and k not in RANK_EXCLUDED}
    res["rank_by_pooled_accuracy"], res["rank_by_contested_mcc"] = rank_desc(pooled), rank_desc(mcc_c)
    res["spearman_pooled_accuracy_vs_contested_mcc"] = spearman(pooled, mcc_c)
    # abstention (2.3)
    res["abstention"] = {}
    gk = "first_pipeline_gated (description)"
    d = {"candidate_contested": answered_only(con, gk), "all_winner_task": answered_only(v, gk), "ex_parte": answered_only(ex, gk)}
    d["risk_coverage_contested"] = risk_coverage(con, gk)
    res["abstention"][gk] = d
    res["abstention"]["d_pipeline_gate_off (confidence only; never abstains)"] = {"risk_coverage_contested": risk_coverage(con, "d_pipeline_gate_off"),
                                                                                  "candidate_contested": answered_only(con, "d_pipeline_gate_off")}
    (OUT / "design_2x2.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (OUT / "DESIGN_2X2.md").write_text(format_design_md(res, keys), encoding="utf-8")
    make_figure(res, keys)
    print("wrote design_2x2.json, DESIGN_2X2.md and the figure; spearman(pooled acc, contested MCC) =", res["spearman_pooled_accuracy_vs_contested_mcc"])
    return 0


def format_design_md(res: dict, keys: list[str]) -> str:
    S = res["systems"]
    L = ["# 2x2 design: pooled accuracy vs candidate-contested performance, per system (district DEV)", "",
         "**DEV ONLY. Defined after development results were seen. Exploratory.** Tag rule v1, fact-free filter on, registered weights. 'Candidate contested' = decrees and "
         "dismissals not tagged ex parte (the flaw in that name is measured in PARTICIPATION.md). Missing answers count as the opposite of the real winner (registered convention) "
         "except in the abstention section.", "",
         f"Cases: {res['n_all']:,} winner-task rows ({res['n_contested']:,} candidate contested, {res['n_ex_parte_rows']:,} ex parte rows; weighted default share {pct(res['weighted_default_share'])}).", "",
         "## Table A: every system on (a) all winner-task cases and (b) candidate contested cases", "",
         "| System | All: acc | All: bal. acc | All: MCC | Contested: acc | Contested: bal. acc | Contested: MCC (95% CI) | Rank all-acc | Rank contested-MCC |", "|---|---|---|---|---|---|---|---|---|"]
    for k in keys:
        a, c = S[k]["pooled_all"], S[k]["candidate_contested"]
        if a.get("not_run"):
            a = {"accuracy": None, "balanced_accuracy": None, "mcc": None}
        ci = c.get("mcc_ci95")
        L.append(f"| {S[k]['label']} | {pct(a.get('accuracy'))} | {pct(a.get('balanced_accuracy'))} | {mccs(a.get('mcc'))} | {pct(c.get('accuracy'))} | {pct(c.get('balanced_accuracy'))} | "
                 f"{mccs(c.get('mcc'))}" + (f" ({ci[0]:+.3f} to {ci[1]:+.3f})" if ci else "") + f" | {res['rank_by_pooled_accuracy'].get(k, 'n/a')} | {res['rank_by_contested_mcc'].get(k, 'n/a')} |")
    sp = res["spearman_pooled_accuracy_vs_contested_mcc"]
    L += ["", f"Spearman correlation between the two rankings: {sp:+.2f}." if sp is not None else "", "",
          "'All' columns are pooled over the registered weights; open models have no ex parte run yet (n/a) unless section 2.7 has filled them in.", "",
          "## Table B: accuracy standardised to a fixed, stated mix of endings", "",
          "Accuracy within each ending (decreed, dismissed, ex parte) times the stated mix. The mixes: " + "; ".join(
              f"**{m}** = " + ", ".join(f"{e} {100 * x:.1f}%" for e, x in d.items()) for m, d in res["mixes"].items()), ""]
    ms = list(res["mixes"])
    L += ["| System | " + " | ".join(ms) + " |", "|---|" + "---|" * len(ms)]
    for k in keys:
        L.append(f"| {S[k]['label']} | " + " | ".join(pct(S[k]["fixed_mix_accuracy"][m]) for m in ms) + " |")
    L += ["", "## Table C: abstention (gated pipeline), 2.3", ""]
    g = res["abstention"]["first_pipeline_gated (description)"]
    for grp in ("candidate_contested", "all_winner_task", "ex_parte"):
        a = g[grp]
        ao = a["answered_only"]
        c = ao["confusion"]
        L += [f"**{grp.replace('_', ' ')}** (n = {a['n_all']:,}): coverage {pct(a['coverage'])} ({a['n_answered']:,} answered, {a['abstained']:,} abstained). Answered-only accuracy {pct(ao['accuracy'])}, "
              f"MCC {mccs(ao['mcc'])}; claimant recall {pct(ao['claimant_recall'])}, respondent recall {pct(ao['respondent_recall'])}. Confusion (answered): TP {c['tp']}, FN {c['fn']}, FP {c['fp']}, TN {c['tn']}. "
              f"Zero-credit accuracy over all cases {pct(a['zero_credit_all_cases']['accuracy'])}. *Sensitivity row (registered convention, abstain = opposite answer): MCC {mccs(a['sensitivity_abstain_is_opposite_answer']['mcc'])}.*", ""]
    L += ["Risk-coverage on candidate contested cases (gated pipeline, answered cases sorted by its own confidence):", "", "| coverage of all contested | accuracy | n |", "|---|---|---|"]
    L += [f"| {pct(p['coverage_of_all'])} | {pct(p['accuracy'])} | {p['n']:,} |" for p in g["risk_coverage_contested"][::4]]
    L += ["", "Figure: `fig_2x2_design.pdf` / `.png` (rank reversal and the default-share curve)."]
    return "\n".join(L) + "\n"


def make_figure(res: dict, keys: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    S = res["systems"]
    show = [k for k in FIGURE_SYSTEMS if k in res["default_share_curve"]]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
    ra, rb = res["rank_by_pooled_accuracy"], res["rank_by_contested_mcc"]
    for k in show:
        if k in ra and k in rb:
            ax[0].plot([0, 1], [ra[k], rb[k]], marker="o", lw=1.4, color="0.55" if k != "d_zsr_at_filing" else "C3")
            ax[0].text(-0.04, ra[k], S[k]["label"][:34], ha="right", va="center", fontsize=6)
    ax[0].set_xticks([0, 1])
    ax[0].set_xticklabels(["rank by pooled\naccuracy (all cases)", "rank by candidate-\ncontested MCC"], fontsize=7)
    ax[0].invert_yaxis()
    ax[0].set_xlim(-1.15, 1.15)
    ax[0].set_ylabel("rank (1 = best)", fontsize=7)
    ax[0].tick_params(labelsize=7)
    ax[0].set_title("(a) the ranking reverses", fontsize=8)
    for k in show:
        c = res["default_share_curve"][k]
        ax[1].plot([100 * p["default_share"] for p in c], [100 * p["pooled_accuracy"] for p in c], lw=1.6 if k in ("always_claimant", "d_zsr_at_filing") else 0.9,
                   color="C3" if k == "d_zsr_at_filing" else None, label=S[k]["label"][:34])
    ax[1].axvline(100 * res["weighted_default_share"], color="0.3", ls=":", lw=0.8)
    ax[1].text(100 * res["weighted_default_share"], 3, " registered\n dev mix", fontsize=6)
    ax[1].set_xlabel("share of default (ex parte) cases in the evaluated mix, %", fontsize=7)
    ax[1].set_ylabel("pooled accuracy, %", fontsize=7)
    ax[1].tick_params(labelsize=7)
    ax[1].set_title("(b) accuracy depends on the mix of endings", fontsize=8)
    ax[1].legend(fontsize=5, loc="lower right", ncol=1)
    fig.tight_layout()
    fig.savefig(OUT / "fig_2x2_design.pdf")
    fig.savefig(OUT / "fig_2x2_design.png", dpi=170)


# ------------------------------------------------------------------------------------------------ 2.4 cluster-aware paired tests
def _correct(v: list[dict], key: str) -> list[bool]:
    y = [r["y"] for r in v]
    return [p == yy for p, yy in zip(ps.wrong_if_missing(y, [r["preds"].get(key) for r in v]), y)]


def cluster_paired(ca: list[bool], cb: list[bool], clusters: list[str]) -> dict:
    """Paired comparison of two systems' per-case correctness when cases are clustered (courts). Two cluster-aware tests beside the registered exact McNemar:
      * ratio-estimator (Wald) test of the paired accuracy difference: p_hat = sum_i D_i / sum_i n_i with D_i = sum_j (a_ij - b_ij) over the cases of cluster i; variance
        C/(C-1) * sum_i (D_i - p_hat n_i)^2 / (sum n_i)^2. This is the clustered-correlated-proportions construction of Obuchowski (1998) [VERIFY formula and citation].
      * clustered McNemar: chi2 = (sum_i d_i)^2 / sum_i d_i^2 with d_i = b_i - c_i (discordant counts per cluster), 1 df; the matched-pair clustered form of
        Durkalski, Palesch, Lipsitz and Rust (2003) [VERIFY formula and citation].
    The court-cluster bootstrap stays PRIMARY; these are reported beside it."""
    by: dict = defaultdict(lambda: [0, 0, 0, 0])      # n, D, b, c
    for x, z, c in zip(ca, cb, clusters):
        t = by[c]
        t[0] += 1
        t[1] += int(x) - int(z)
        t[2] += int(x and not z)
        t[3] += int(z and not x)
    n = sum(t[0] for t in by.values())
    C = len(by)
    D = sum(t[1] for t in by.values())
    p = D / n
    var = (C / (C - 1)) * sum((t[1] - p * t[0]) ** 2 for t in by.values()) / n ** 2 if C > 1 else float("nan")
    z_wald = p / math.sqrt(var) if var and var > 0 else None
    p_wald = math.erfc(abs(z_wald) / math.sqrt(2)) if z_wald is not None else None
    d = [t[2] - t[3] for t in by.values()]
    ssq = sum(x * x for x in d)
    chi2 = (sum(d)) ** 2 / ssq if ssq else None
    p_chi = math.erfc(math.sqrt(chi2) / math.sqrt(2)) if chi2 is not None else None     # chi-square(1) tail = two-sided normal tail of sqrt(chi2)
    b, c_ = sum(t[2] for t in by.values()), sum(t[3] for t in by.values())
    return {"clusters": C, "n": n, "a_only_correct": b, "b_only_correct": c_, "acc_diff": p, "ratio_estimator_se": math.sqrt(var) if var == var else None,
            "ratio_estimator_p": p_wald, "clustered_mcnemar_chi2": chi2, "clustered_mcnemar_p": p_chi, "exact_mcnemar_p_ignoring_clusters": ps.exact_mcnemar(b, c_)}


CANDIDATES = {"registered best LLM (zero-shot + retrieval, description)": "first_zsr (description)",
              "amended best LLM (zero-shot + retrieval, procedure-masked, description)": "d_zsr_at_filing"}


def tests(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    v, ctx = load_view("v1")
    con = [r for r in v if r["ending"] in an.CONTESTED]
    cl = [r["court"] for r in con]
    y = [r["y"] for r in con]
    ref = ps.wrong_if_missing(y, [r["preds"]["ending_aware_rule"] for r in con])
    res = {"note": "DEV ONLY; defined after development results were seen. Candidate contested cases, tag v1, filter on. The court-cluster bootstrap on contested MCC is PRIMARY "
                   "and unchanged; the cluster-aware paired tests are reported beside it. Both best-LLM candidates are carried: the originally registered one and the amended one (19 Nov).",
           "n_contested": len(con), "clusters": len(set(cl)), "candidates": {}}
    for cname, cand in CANDIDATES.items():
        d = ps.clustered_mcc_diff(y, ps.wrong_if_missing(y, [r["preds"][cand] for r in con]), ref, cl, reps=REPS)
        family = [(cand, "always_claimant", "H1 vs always-claimant"), (cand, "tfidf_lr", "H2 vs TF-IDF + LR"), (cand, "procedure_only", "H3 vs procedure-only"),
                  (cand, "retrieval_top1", "H4 vs retrieval-only"), (cand, "metadata_length", "H5 vs metadata + length"),
                  ("d_pipeline_gate_off", cand, "H6 System D (gate off) vs this single-call LLM")]
        rows, p_exact, p_cl, p_wald = {}, {}, {}, {}
        for a, b, name in family:
            t = cluster_paired(_correct(con, a), _correct(con, b), cl)
            m = ps.clustered_mcc_diff(y, ps.wrong_if_missing(y, [r["preds"][a] for r in con]), ps.wrong_if_missing(y, [r["preds"][b] for r in con]), cl, reps=REPS)
            rows[name] = {**t, "mcc_a": m["mcc_a"], "mcc_b": m["mcc_b"], "mcc_diff": m["diff"], "mcc_diff_ci95": m["ci95"], "mcc_bootstrap_p": m["p_two_sided"]}
            p_exact[name], p_cl[name], p_wald[name] = t["exact_mcnemar_p_ignoring_clusters"], t["clustered_mcnemar_p"], t["ratio_estimator_p"]
        res["candidates"][cname] = {"key": cand, "primary_endpoint_dev": {"mcc": d["mcc_a"], "mcc_ending_aware": d["mcc_b"], "diff": d["diff"], "ci95": d["ci95"], "p_bootstrap": d["p_two_sided"]},
                                    "rows": rows,
                                    "holm_exact_mcnemar": ps.holm(p_exact), "holm_clustered_mcnemar": ps.holm({k: x for k, x in p_cl.items() if x is not None}),
                                    "holm_ratio_estimator": ps.holm({k: x for k, x in p_wald.items() if x is not None})}
    # one Holm over the 12 hypotheses of both candidates (clustered McNemar p)
    allp = {f"{cn[:12]}|{k}": r["clustered_mcnemar_p"] for cn, c in res["candidates"].items() for k, r in c["rows"].items() if r["clustered_mcnemar_p"] is not None}
    res["holm_over_both_candidates_clustered_mcnemar"] = ps.holm(allp)
    (OUT / "paired_tests.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    L = ["# Cluster-aware paired tests and Holm, both best-LLM candidates (district DEV, candidate contested)", "", "**DEV ONLY. Defined after development results were seen. Exploratory.** " + res["note"], "",
         f"n = {res['n_contested']:,} candidate contested cases, {res['clusters']} court clusters. Formulas are marked [VERIFY] in the code docstring (`cluster_paired`).", ""]
    for cname, c in res["candidates"].items():
        pe = c["primary_endpoint_dev"]
        L += [f"## {cname} (`{c['key']}`)", "",
              f"Primary-endpoint shape on dev: contested MCC {pe['mcc']:+.3f} vs ending-aware rule {pe['mcc_ending_aware']:+.3f}; difference {pe['diff']:+.3f} (95% CI {pe['ci95'][0]:+.3f} to {pe['ci95'][1]:+.3f}), bootstrap p {pe['p_bootstrap']:.4f}.", "",
              "| Hypothesis | acc diff | a-only / b-only correct | exact McNemar p (ignores clusters) | ratio-estimator p | clustered McNemar p | Holm p (exact) | Holm p (clustered McNemar) | MCC diff (95% CI) bootstrap p |",
              "|---|---|---|---|---|---|---|---|---|"]
        for name, r in c["rows"].items():
            he, hc = c["holm_exact_mcnemar"].get(name, {}), c["holm_clustered_mcnemar"].get(name, {})
            f = lambda x: "n/a" if x is None else f"{x:.4g}"  # noqa: E731
            L.append(f"| {name} | {100 * r['acc_diff']:+.1f} pts | {r['a_only_correct']} / {r['b_only_correct']} | {f(r['exact_mcnemar_p_ignoring_clusters'])} | {f(r['ratio_estimator_p'])} | "
                     f"{f(r['clustered_mcnemar_p'])} | {f(he.get('holm_p'))} | {f(hc.get('holm_p'))} | {r['mcc_diff']:+.3f} ({r['mcc_diff_ci95'][0]:+.3f} to {r['mcc_diff_ci95'][1]:+.3f}), p {r['mcc_bootstrap_p']:.4f} |")
        L.append("")
    (OUT / "PAIRED_TESTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote paired_tests.json / PAIRED_TESTS.md")
    return 0


# ------------------------------------------------------------------------------------------------ 2.5 extra baselines; 2.6 procedure-only debug and the length check
def case_type_majority_oof(rows: list[dict], folds) -> dict:
    """Weighted majority winner within each case type (category), learned on the training folds only; an unseen type gets the overall training majority."""
    y = np.array([r["y"] for r in rows])
    w = np.array([r["w"] for r in rows])
    cat = [str(r.get("category")) for r in rows]
    out = {}
    for k in sorted(set(folds)):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        tally = defaultdict(lambda: [0.0, 0.0])
        for i in tr:
            tally[cat[i]][int(y[i])] += w[i]
        overall = bool(w[tr][y[tr]].sum() >= w[tr][~y[tr]].sum())
        for i in te:
            t = tally.get(cat[i])
            out[rows[i]["case_id"]] = {"claimant_prevailed_ai": (bool(t[1] >= t[0]) if t else overall)}
    return out


def text_case_type_oof(rows: list[dict], texts: list[str], folds) -> dict:
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder

    cats = np.array([[str(r.get("category"))] for r in rows])

    def fp(tr, te, y, w):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
        enc = OneHotEncoder(handle_unknown="ignore").fit(cats[tr])
        Xtr = hstack([vec.fit_transform([texts[i] for i in tr]), enc.transform(cats[tr])]).tocsr()
        Xte = hstack([vec.transform([texts[i] for i in te]), enc.transform(cats[te])]).tocsr()
        return LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0).fit(Xtr, y[tr], sample_weight=w[tr]).predict(Xte)
    return sup._oof(rows, folds, fp)


def metadata_text_oof(rows: list[dict], texts: list[str], meta: dict, folds, with_length: bool = False) -> dict:
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cat = np.array([[str(r.get("court")), str(r.get("category")), str((meta.get(r["case_id"]) or {}).get("state"))] for r in rows], dtype=object)
    num = np.array([[float((meta.get(r["case_id"]) or {}).get("year") or 0)] + ([math.log1p(len(texts[i]))] if with_length else []) for i, r in enumerate(rows)])

    def fp(tr, te, y, w):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
        enc, sc = OneHotEncoder(handle_unknown="ignore").fit(cat[tr]), StandardScaler().fit(num[tr])
        Xtr = hstack([vec.fit_transform([texts[i] for i in tr]), enc.transform(cat[tr]), csr_matrix(sc.transform(num[tr]))]).tocsr()
        Xte = hstack([vec.transform([texts[i] for i in te]), enc.transform(cat[te]), csr_matrix(sc.transform(num[te]))]).tocsr()
        return LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0).fit(Xtr, y[tr], sample_weight=w[tr]).predict(Xte)
    return sup._oof(rows, folds, fp)


def metadata_variant_oof(rows: list[dict], meta: dict, texts: list[str], folds, use_length: bool, use_year: bool = True) -> dict:
    """Same model as the registered metadata + length LR (paper1_supervised.metadata_length_oof) with the numeric block switched: year only, length only or none."""
    from scipy.sparse import csr_matrix, hstack
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cat = np.array([[str(r.get("court")), str(r.get("category")), str((meta.get(r["case_id"]) or {}).get("state"))] for r in rows], dtype=object)
    cols = []
    if use_year:
        cols.append([float((meta.get(r["case_id"]) or {}).get("year") or 0) for r in rows])
    if use_length:
        cols.append([math.log1p(len(texts[i])) for i in range(len(rows))])
    num = np.array(cols).T if cols else np.zeros((len(rows), 0))

    def fp(tr, te, y, w):
        enc = OneHotEncoder(handle_unknown="ignore").fit(cat[tr])
        if num.shape[1]:
            sc = StandardScaler().fit(num[tr])
            X = lambda idx: hstack([enc.transform(cat[idx]), csr_matrix(sc.transform(num[idx]))]).tocsr()  # noqa: E731
        else:
            X = lambda idx: enc.transform(cat[idx]).tocsr()  # noqa: E731
        return LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0).fit(X(tr), y[tr], sample_weight=w[tr]).predict(X(te))
    return sup._oof(rows, folds, fp)


def baselines(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    v, ctx = load_view("v1")
    folds, desc, meta = ctx["folds"], ctx["desc"], ctx["meta"]
    texts = [desc[r["case_id"]] for r in v]
    extra = {"case_type_majority": case_type_majority_oof(v, folds), "text_case_type_lr": text_case_type_oof(v, texts, folds),
             "metadata_text_lr": metadata_text_oof(v, texts, meta, folds, with_length=False),
             "metadata_no_length": metadata_variant_oof(v, meta, texts, folds, use_length=False),
             "metadata_length_only": metadata_variant_oof(v, meta, texts, folds, use_length=True, use_year=False),
             "metadata_year_length_registered_check": metadata_variant_oof(v, meta, texts, folds, use_length=True)}
    for r in v:
        r["preds"] = {**r["preds"], **{k: p[r["case_id"]] for k, p in extra.items()}}
    con = [r for r in v if r["ending"] in an.CONTESTED]
    cl = [r["court"] for r in con]
    yc = [r["y"] for r in con]
    labels = {"always_claimant": "Always-claimant (identical to the ending-aware rule on every case in this set)", "case_type_majority": "Case-type majority (new)",
              "case_type_lr": "Case-type-only LR", "text_case_type_lr": "Text + case-type LR (new)", "metadata_text_lr": "Metadata + text LR (new, no length feature)",
              "metadata_no_length": "Metadata, no length (court, case type, state, year) (new)", "metadata_length": "Metadata + description length (registered H5)",
              "metadata_length_only": "Description length only, plus court/case type/state (new)", "tfidf_lr": "TF-IDF + LR, description",
              "inlegalbert_description": "InLegalBERT fine-tuned, description"}
    same = sum(1 for r in v if r["preds"]["always_claimant"].get("claimant_prevailed_ai") != r["preds"]["ending_aware_rule"].get("claimant_prevailed_ai"))
    res = {"note": "DEV ONLY; defined after development results were seen; exploratory. Same five court-grouped folds as every supervised row (StratifiedGroupKFold(5, seed 11), groups = court).",
           "ending_aware_vs_always_claimant_differing_rows": same, "rows": {}}
    for k, lab in labels.items():
        if any(r["preds"].get(k) is None for r in v):
            continue
        res["rows"][k] = {"label": lab, "contested": group_metrics(con, k, pred_of, reps=REPS), "pooled_all": group_metrics(v, k, pred_of),
                          "ex_parte": group_metrics([r for r in v if r["ending"] == "ex_parte_decreed"], k, pred_of)}
    # paired: case-type LR vs InLegalBERT (description)
    pc = {}
    for a, b in (("case_type_lr", "inlegalbert_description"), ("case_type_lr", "case_type_majority")):
        if all(r["preds"].get(x) is not None for r in con for x in (a, b)):
            t = cluster_paired(_correct(con, a), _correct(con, b), cl)
            m = ps.clustered_mcc_diff(yc, ps.wrong_if_missing(yc, [r["preds"][a] for r in con]), ps.wrong_if_missing(yc, [r["preds"][b] for r in con]), cl, reps=REPS)
            pc[f"{a} vs {b}"] = {**t, "mcc_a": m["mcc_a"], "mcc_b": m["mcc_b"], "mcc_diff": m["diff"], "mcc_diff_ci95": m["ci95"], "mcc_bootstrap_p": m["p_two_sided"]}
    res["paired"] = pc
    # the length check (2.6): what is "length"?
    lens = [len(desc[r["case_id"]]) for r in con]
    res["length_check"] = {
        "what_length_is": "log(1 + number of characters) of the LLM-WRITTEN case description (case_description), NOT the length of the judgment. Source: paper1_supervised.metadata_length_oof "
                          "(`math.log1p(len(descriptions.get(case_id)))`); descriptions come from the registered 120-200 word prompt.",
        "year_is": "meta['year'] = the case's REGISTRATION year (source.year), known at filing, not the decision year. [VERIFY with the corpus builder if this matters for the paper]",
        "description_chars_contested": {"min": min(lens), "median": float(np.median(lens)), "max": max(lens)},
        "point_biserial_corr_with_claimant_win_contested": float(np.corrcoef(np.log1p(lens), np.array(yc, dtype=float))[0, 1])}
    (OUT / "baselines.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    pct_ = pct
    L = ["# Extra baselines, paired comparison and the length check (district DEV, same five court-grouped folds)", "", "**DEV ONLY. Defined after development results were seen. Exploratory.** " + res["note"], "",
         f"Ending-aware rule vs always-claimant: they give a different answer on {same} of the rows in the registered set (0 = identical everywhere).", "",
         "| System | Contested acc | Contested bal. acc | Contested MCC (95% CI) | Ex parte acc | Pooled weighted acc |", "|---|---|---|---|---|---|"]
    for k, d in res["rows"].items():
        c = d["contested"]
        ci = c.get("mcc_ci95")
        L.append(f"| {d['label']} | {pct_(c['accuracy'])} | {pct_(c['balanced_accuracy'])} | {mccs(c['mcc'])}" + (f" ({ci[0]:+.3f} to {ci[1]:+.3f})" if ci else "") +
                 f" | {pct_(d['ex_parte'].get('accuracy'))} | {pct_(d['pooled_all'].get('accuracy'))} |")
    L += ["", "## Paired comparisons (candidate contested)", "", "| Pair | MCC a / b | MCC diff (95% CI) | bootstrap p | acc diff | clustered McNemar p | ratio-estimator p | exact McNemar p |", "|---|---|---|---|---|---|---|---|"]
    for k, r in pc.items():
        L.append(f"| {k} | {r['mcc_a']:+.3f} / {r['mcc_b']:+.3f} | {r['mcc_diff']:+.3f} ({r['mcc_diff_ci95'][0]:+.3f} to {r['mcc_diff_ci95'][1]:+.3f}) | {r['mcc_bootstrap_p']:.4f} | "
                 f"{100 * r['acc_diff']:+.1f} pts | {r['clustered_mcnemar_p']:.4g} | {r['ratio_estimator_p']:.4g} | {r['exact_mcnemar_p_ignoring_clusters']:.4g} |")
    lc = res["length_check"]
    L += ["", "## What 'length' is in the metadata + length model", "", lc["what_length_is"], "", lc["year_is"], "",
          f"Description length over the candidate contested cases: min {lc['description_chars_contested']['min']}, median {lc['description_chars_contested']['median']:.0f}, max {lc['description_chars_contested']['max']} characters; "
          f"correlation of log length with a claimant win: {lc['point_biserial_corr_with_claimant_win_contested']:+.3f}."]
    (OUT / "BASELINES.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote baselines.json / BASELINES.md")
    return 0


def debug(args) -> int:
    """2.6: why is the procedure-only LR at -0.259 on candidate contested cases? Checks: (1) the sign of each cue feature against the winner inside each stratum;
    (2) the same model trained on contested cases only; (3) the same model trained on the ex parte stratum only and tested on contested; (4) a label-flip sanity check."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from scripts.procedural_cue_probe import FEATURES, cue_features

    OUT.mkdir(parents=True, exist_ok=True)
    v, ctx = load_view("v1")
    folds, raw = ctx["folds"], ctx["raw"]
    feats = [cue_features(raw.get(r["case_id"])) for r in v]
    usable = np.array([bool(f["usable"]) for f in feats])
    X = np.log1p(np.array([[f[k] for k in FEATURES] for f in feats], dtype=float))
    y = np.array([r["y"] for r in v])
    w = np.array([r["w"] for r in v])
    con = np.array([r["ending"] in an.CONTESTED for r in v])
    exm = np.array([r["ending"] == "ex_parte_decreed" for r in v])
    res = {"note": "DEV ONLY; defined after development results were seen. Diagnosis of the registered procedure-only LR (H3).", "features": list(FEATURES),
           "unusable_text": {"contested": int((~usable & con).sum()), "ex_parte": int((~usable & exm).sum())}}

    def corr(mask, j):
        a, b = X[mask & usable, j], y[mask & usable].astype(float)
        return None if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1])
    res["cue_vs_winner_correlation"] = {FEATURES[j]: {"contested": corr(con, j), "ex_parte": corr(exm, j), "all": corr(np.ones(len(v), bool), j)} for j in range(len(FEATURES))}
    res["cue_means_contested"] = {FEATURES[j]: {"claimant_won": float(X[con & usable & y, j].mean()), "respondent_won": float(X[con & usable & ~y, j].mean())} for j in range(len(FEATURES))}

    def run(train_mask_fn, name, flip=False):
        out = np.zeros(len(v), dtype=bool)
        ok = np.zeros(len(v), dtype=bool)
        for k in sorted(set(folds)):
            tr = np.where((folds != k) & usable & train_mask_fn)[0]
            te = np.where((folds == k) & usable)[0]
            if len(set(y[tr])) < 2:
                continue
            sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc.transform(X[tr]), (~y[tr] if flip else y[tr]), sample_weight=w[tr])
            out[te] = m.predict(sc.transform(X[te]))
            ok[te] = True
        if flip:
            out = ~out
        sel = con & ok
        yy = [bool(t) for t in y[sel]]
        pp = [{"claimant_prevailed_ai": bool(p)} for p in out[sel]]
        mt = an.metrics(yy, pp)
        selx = exm & ok
        mx = an.metrics([bool(t) for t in y[selx]], [{"claimant_prevailed_ai": bool(p)} for p in out[selx]])
        return {"name": name, "n_contested": int(sel.sum()), "contested_mcc": mt["mcc"], "contested_accuracy": mt["accuracy"], "ex_parte_accuracy": mx["accuracy"],
                "claimant_share_predicted_contested": float(out[sel].mean()) if sel.any() else None}
    res["fits"] = [run(np.ones(len(v), bool), "registered: trained on all winner-task rows (pooled, balanced, IPW weights)"),
                   run(con, "trained on candidate contested rows only"), run(exm, "trained on ex parte rows only"),
                   run(np.ones(len(v), bool), "registered model with the label flipped, predictions flipped back (sanity: must equal the registered row)", flip=True)]
    # which sign does the pooled model learn for ex parte-type cues?
    sc = StandardScaler().fit(X[usable])
    m = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc.transform(X[usable]), y[usable], sample_weight=w[usable])
    res["pooled_coefficients_standardised"] = {FEATURES[j]: float(m.coef_[0][j]) for j in range(len(FEATURES))}
    (OUT / "procedure_only_debug.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    L = ["# Why is the procedure-only LR negative on candidate contested cases? (district DEV)", "", "**DEV ONLY. Defined after development results were seen. Exploratory.**", "",
         f"Unusable text (abstains): contested {res['unusable_text']['contested']}, ex parte {res['unusable_text']['ex_parte']}.", "",
         "## Fits", "", "| Fit | contested MCC | contested acc | ex parte acc | share predicted claimant (contested) |", "|---|---|---|---|---|"]
    for f in res["fits"]:
        L.append(f"| {f['name']} | {mccs(f['contested_mcc'])} | {pct(f['contested_accuracy'])} | {pct(f['ex_parte_accuracy'])} | {pct(f['claimant_share_predicted_contested'])} |")
    L += ["", "## Cue vs winner, correlation inside each stratum (log1p count, usable text)", "", "| cue | contested | ex parte | all rows | pooled model coefficient |", "|---|---|---|---|---|"]
    for k, d in res["cue_vs_winner_correlation"].items():
        f = lambda x: "n/a" if x is None else f"{x:+.3f}"  # noqa: E731
        L.append(f"| {k} | {f(d['contested'])} | {f(d['ex_parte'])} | {f(d['all'])} | {res['pooled_coefficients_standardised'][k]:+.3f} |")
    L += ["", "Reading guide: a cue whose correlation has opposite signs in the contested and ex parte strata is the mechanism (the pooled model learns the ex parte-stratum sign, which is wrong inside the contested stratum). "
          "The flipped-label row must equal the registered row; if it does, there is no sign bug in the model code."]
    (OUT / "PROCEDURE_ONLY_DEBUG.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote procedure_only_debug.json / PROCEDURE_ONLY_DEBUG.md")
    return 0


# ------------------------------------------------------------------------------------------------ 2.11 consolidated dev table
def table(args) -> int:
    """Regenerate the dev results table with everything from 2.1-2.10 (the old DEV_RESULTS_TABLE.md / .json stay untouched for reference). Reads the review_fixes JSON
    outputs (so run participation, design, tests, baselines, debug, memorisation and the local analyses first); sections whose input is missing say so."""
    def load(name):
        p = OUT / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    des, par, tst, bas, dbg, mem = (load(n) for n in ("design_2x2.json", "participation.json", "paired_tests.json", "baselines.json", "procedure_only_debug.json", "memorisation_feasibility.json"))
    leak, kw, exo = (load(n) for n in ("leakage_local.json", "description_keywords.json", "open_models_exparte.json"))
    L = ["# Paper 1, district DEV: results table, review-fixes version (22 Nov 2026)", "",
         "**DEV ONLY. Replaces nothing: the earlier table (`DEV_RESULTS_TABLE.md`/`.json`) is kept unchanged for reference.** Everything below marked 'review fixes' was DEFINED AFTER DEVELOPMENT RESULTS WERE SEEN. "
         "The condition earlier called 'at filing' is called 'procedure-masked' here (code identifiers `d_zsr_at_filing`, `x_zsr_at_filing` are unchanged). "
         "'Candidate contested' = decrees and dismissals not tagged ex parte; the ending tags, the winner labels and the respondent-appearance flag are all unvalidated until the human labels exist.", ""]
    if des:
        S = des["systems"]
        L += ["## 1. Registered layout with both groupings (tag v1, fact-free filter on, registered weights)", "",
              f"Candidate contested n = {des['n_contested']:,}; ex parte rows {des['n_ex_parte_rows']:,}; weighted default share {pct(des['weighted_default_share'])}.", "",
              "| System | Contested acc | Contested bal. acc | Contested MCC (95% CI, court clusters) | Coverage | Default-case acc | Pooled weighted acc | Pooled MCC | Rank pooled acc | Rank contested MCC |", "|---|---|---|---|---|---|---|---|---|---|"]
        for k, d in S.items():
            c, a, e = d["candidate_contested"], d["pooled_all"], d["ex_parte"]
            ci = c.get("mcc_ci95")
            L.append(f"| {d['label']} | {pct(c.get('accuracy'))} | {pct(c.get('balanced_accuracy'))} | {mccs(c.get('mcc'))}" + (f" ({ci[0]:+.3f} to {ci[1]:+.3f})" if ci else "") +
                     f" | {pct(c.get('coverage'))} | {pct(e.get('accuracy'))} | {pct(a.get('accuracy'))} | {mccs(a.get('mcc'))} | {des['rank_by_pooled_accuracy'].get(k, 'n/a')} | {des['rank_by_contested_mcc'].get(k, 'n/a')} |")
        L += ["", "Fixed-mix accuracy, abstention rows and the default-share figure: `DESIGN_2X2.md`, `fig_2x2_design.pdf`.", ""]
    else:
        L += ["## 1. (design_2x2.json missing: run `design`)", ""]
    if par:
        L += ["## 2. Participation groups (defendant appeared / absent / unclear, by the UNVALIDATED appearance flag)", "",
              "Size of the flaw (all dev, fact-free filter on): " + "; ".join(
                  f"{g}: {d['absent']:,} of {d['n']:,} flagged absent ({pct(d['absent_share'])})" for g, d in par["flaw_all_dev_fact_free_filter_on"].items() if g.startswith(("dismissed", "decreed", "candidate"))) + ".", ""]
        for gname in ("defendant appeared", "defendant absent", "unclear"):
            g = par["table"][gname]
            L += [f"### {gname} (n = {g['n']:,}, weighted n {g['weighted_n']:,.0f}, claimant base rate {pct(g['base_rate'])})", "", "| System | Accuracy | Balanced accuracy | MCC | Coverage |", "|---|---|---|---|---|"]
            for k, m in g["systems"].items():
                if not m or m.get("not_run") or m.get("n") == 0:
                    L.append(f"| {par['system_labels'][k]} | n/a | n/a | n/a | n/a |")
                else:
                    ci = m.get("mcc_ci95")
                    L.append(f"| {par['system_labels'][k]} | {pct(m['accuracy'])} | {pct(m['balanced_accuracy'])} | {mccs(m['mcc'])}" + (f" ({ci[0]:+.3f} to {ci[1]:+.3f})" if ci else "") + f" | {pct(m['coverage'])} |")
            L.append("")
    if tst:
        L += ["## 3. Both best-LLM candidates: cluster-aware paired tests and Holm", "", "Full table: `PAIRED_TESTS.md`.", ""]
        for cname, c in tst["candidates"].items():
            pe = c["primary_endpoint_dev"]
            L.append(f"* {cname}: contested MCC {pe['mcc']:+.3f} vs {pe['mcc_ending_aware']:+.3f}, difference {pe['diff']:+.3f} (95% CI {pe['ci95'][0]:+.3f} to {pe['ci95'][1]:+.3f}).")
        L.append("")
    if bas:
        L += ["## 4. Added baselines (same five court-grouped folds)", "", "| System | Contested acc | Contested MCC | Ex parte acc | Pooled weighted acc |", "|---|---|---|---|---|"]
        for k, d in bas["rows"].items():
            c = d["contested"]
            L.append(f"| {d['label']} | {pct(c['accuracy'])} | {mccs(c['mcc'])} | {pct(d['ex_parte'].get('accuracy'))} | {pct(d['pooled_all'].get('accuracy'))} |")
        L.append("")
    if dbg:
        f = dbg["fits"]
        L += ["## 5. Procedure-only LR: cause of the negative contested MCC", "",
              f"Registered fit: contested MCC {mccs(f[0]['contested_mcc'])}; the same features trained on contested rows only: {mccs(f[1]['contested_mcc'])}; label-flip sanity check equals the registered row: "
              f"{'yes' if abs(f[3]['contested_mcc'] - f[0]['contested_mcc']) < 1e-9 else 'NO'}. Details: `PROCEDURE_ONLY_DEBUG.md`.", ""]
    if leak:
        L += ["## 6. Leakage checks with a local model (exploratory)", ""] + [f"* {n}: accuracy {pct(m['accuracy'])}, MCC {mccs(m['mcc'])}" for n, m in leak["arms"].items()] + [""]
    if kw:
        L += ["## 7. Outcome language in the LLM-written descriptions", "", "See `DESCRIPTION_KEYWORDS.md`.", ""]
    if exo:
        L += ["## 8. Open models on the ex parte dev sample", "", "See `OPEN_MODELS_EXPARTE.md`.", ""]
    if mem:
        L += ["## 9. S3 memorisation feasibility", "", f"Dev decided after {mem['cutoff']}: {mem['dev_decided_after_cutoff']:,}; test estimate {mem['test_after_cutoff_estimate']:,.0f} (ids and registration year only). `MEMORISATION_FEASIBILITY.md`.", ""]
    res_dir = DATA / "paper1" / "results"
    (res_dir / "DEV_RESULTS_TABLE_REVIEW.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (res_dir / "DEV_RESULTS_TABLE_REVIEW.json").write_text(json.dumps({"design": des, "participation": par, "paired_tests": tst, "baselines": bas, "procedure_only_debug": dbg, "leakage_local": leak,
                                                                       "description_keywords": kw, "open_models_exparte": exo, "memorisation": mem}, indent=1, default=str), encoding="utf-8")
    print("wrote DEV_RESULTS_TABLE_REVIEW.md / .json in", res_dir)
    return 0


def coverage(args) -> int:
    """Extractive-input coverage (registration condition 1) on (a) every dev case and (b) the registered denominator: winner-task dev cases (decreed, dismissed, ex parte decreed
    under the v1 tag). Read from the cut-rule-v2 inputs file; counts only."""
    path = DATA / "paper1" / "extractive_v2" / "extractive_inputs.jsonl"
    allc, wt, kept = Counter(), Counter(), Counter()
    with path.open(encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            d = json.loads(ln)
            cut = d["method"] != "failed"
            allc[cut] += 1
            if d["ending"] in ("decreed", "dismissed", "ex_parte_decreed"):
                wt[cut] += 1
                kept[d["method"]] += 1
    res = {"all_dev": {"n": sum(allc.values()), "cut": allc[True], "share": allc[True] / sum(allc.values())},
           "winner_task_denominator": {"n": sum(wt.values()), "cut": wt[True], "share": wt[True] / sum(wt.values()), "by_method": dict(kept)},
           "threshold": 0.85, "condition_1_met": wt[True] / sum(wt.values()) >= 0.85, "source": str(path.relative_to(DATA))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "extract_coverage.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))
    return 0


def main(argv=None) -> int:
    global REPS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["participation", "design", "tests", "baselines", "debug", "memorisation", "coverage", "table"])
    ap.add_argument("--reps", type=int, default=REPS)
    a = ap.parse_args(argv)
    REPS = a.reps
    fn = {"participation": participation}.get(a.cmd)
    if fn is None:
        fn = globals().get(a.cmd)
    if fn is None:
        raise SystemExit(f"{a.cmd}: not implemented yet")
    return fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
