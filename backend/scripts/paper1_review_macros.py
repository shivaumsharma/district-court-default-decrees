"""LaTeX macros and tables for every number added by the review fixes (22 Nov 2026). Called by make_paper_results.py (`review_macros`); can also be run alone:

  python -m scripts.paper1_review_macros            # reads data_cache/paper1/results/DEV_RESULTS_TABLE_REVIEW.json + review_fixes/*.json, writes paper/generated/numbers_review.tex + tables

Reads only outputs of the review-fix scripts (dev data and audit aggregates). Never calls a model, never touches the test split. A missing input leaves a visible [pending] macro.
Macro names are letters only: \\Num<Block><System or group><Metric>, e.g. \\NumDevDZsrMaskedConMcc.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from scripts import make_paper_results as mp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data_cache" / "paper1"
RF = DATA / "review_fixes"
OUT_DEFAULT = ROOT.parent / "research" / "paper" / "generated"
SYS = {"always_claimant": "AlwaysClaimant", "ending_aware_rule": "EndingAware", "case_type_lr": "CaseTypeLr", "tfidf_lr": "TfidfLr", "inlegalbert_description": "BertDesc",
       "inlegalbert_extract": "BertExtract", "procedure_only": "ProcOnly", "retrieval_top1": "RetrTop", "metadata_length": "MetaLen", "d_zs": "DZs", "first_zsr (description)": "DZsr",
       "d_zsr_at_filing": "DZsrMasked", "d_pipeline_gate_off": "DPipeOff", "first_pipeline_gated (description)": "DPipeGated", "x_zs": "XZs", "x_zsr": "XZsr",
       "x_zsr_at_filing": "XZsrMasked", "llama_x_zs": "LlamaXZs", "llama_x_zsr": "LlamaXZsr", "qwen_x_zs": "QwenXZs", "qwen_x_zsr": "QwenXZsr",
       "case_type_majority": "CaseTypeMajority", "text_case_type_lr": "TextCaseTypeLr", "metadata_text_lr": "MetaTextLr", "metadata_no_length": "MetaNoLen",
       "metadata_length_only": "LenOnly", "metadata_year_length_registered_check": "MetaLenCheck"}
PG = {"defendant appeared": "App", "defendant absent": "Abs", "unclear": "Unc"}
MIX = {"registered weighted mix (dev population of winner-task cases)": "Reg", "50% default / 50% candidate contested": "Half", "contested only (0% default)": "Con", "default only (100% default)": "Def"}
HYP = {"H1": "HOne", "H2": "HTwo", "H3": "HThree", "H4": "HFour", "H5": "HFive", "H6": "HSix"}
CAND = {"registered best LLM (zero-shot + retrieval, description)": "Reg", "amended best LLM (zero-shot + retrieval, procedure-masked, description)": "Amend"}


def sg(x):
    """MCC / difference with an explicit sign (LaTeX math minus), three decimals; None -> the visible [pending] marker."""
    if x is None:
        return mp.PENDING
    return "0.000" if abs(x) < 0.0005 else ("$+$" if x > 0 else "$-$") + f"{abs(x):.3f}"


def _j(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _mcc_ci(m):
    ci = (m or {}).get("mcc_ci95")
    return (ci[0], ci[1]) if ci else (None, None)


def build(M, out: Path) -> dict:
    """Adds macros to M (a make_paper_results.Macros) and writes tables under out/tables. Returns {name: sha-of-input} for the manifest."""
    rev = _j(DATA / "results" / "DEV_RESULTS_TABLE_REVIEW.json") or {}
    des, par, tst, bas, dbg = (rev.get(k) for k in ("design", "participation", "paired_tests", "baselines", "procedure_only_debug"))
    leak, kw, exo, mem = (rev.get(k) for k in ("leakage_local", "description_keywords", "open_models_exparte", "memorisation"))
    ny, contam = _j(RF / "nyaya_audit_checks.json"), _j(RF / "contamination_scan.json")
    inputs = {n: mp.sha(p) for n, p in (("dev_table_review", DATA / "results" / "DEV_RESULTS_TABLE_REVIEW.json"), ("nyaya_audit_checks", RF / "nyaya_audit_checks.json"),
                                          ("contamination_scan", RF / "contamination_scan.json"))}
    A = M.add
    pend = mp.PENDING
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    import shutil
    for src, dst in ((RF / "fig_2x2_design.pdf", "dev_2x2_design.pdf"), (RF / "fig_2x2_design.png", "dev_2x2_design.png")):
        if src.exists():
            shutil.copy(src, out / "figures" / dst)

    # ---- design (registered layout with both groupings) --------------------------------------------------------------------------------
    if des:
        A("DevNAll", mp.intg(des["n_all"]), des["n_all"])
        A("DevNCon", mp.intg(des["n_contested"]), des["n_contested"])
        A("DevNEx", mp.intg(des["n_ex_parte_rows"]), des["n_ex_parte_rows"])
        A("DevDefaultShare", mp.pct(des["weighted_default_share"]), des["weighted_default_share"])
        A("TwoByTwoSpearman", f"{des['spearman_pooled_accuracy_vs_contested_mcc']:+.2f}".replace("-", "$-$").replace("+", "$+$"), des["spearman_pooled_accuracy_vs_contested_mcc"])
        for k, d in des["systems"].items():
            S = SYS.get(k)
            if not S:
                continue
            c, a, e = d["candidate_contested"], d["pooled_all"], d["ex_parte"]
            lo, hi = _mcc_ci(c)
            for nm, v, f in (("ConAcc", c.get("accuracy"), mp.pct), ("ConBal", c.get("balanced_accuracy"), mp.pct), ("ConMcc", c.get("mcc"), sg), ("ConMccLo", lo, sg),
                             ("ConMccHi", hi, sg), ("ConCov", c.get("coverage"), mp.pct), ("DefAcc", e.get("accuracy"), mp.pct), ("PoolAcc", a.get("accuracy"), mp.pct),
                             ("PoolBal", a.get("balanced_accuracy"), mp.pct), ("PoolMcc", a.get("mcc"), sg)):
                A(f"Dev{S}{nm}", f(v) if v is not None else pend, v)
            A(f"Dev{S}RankPool", str(des["rank_by_pooled_accuracy"].get(k, "n/a")), des["rank_by_pooled_accuracy"].get(k))
            A(f"Dev{S}RankMcc", str(des["rank_by_contested_mcc"].get(k, "n/a")), des["rank_by_contested_mcc"].get(k))
            for mname, tag in MIX.items():
                v = d["fixed_mix_accuracy"].get(mname)
                A(f"Mix{tag}{S}", mp.pct(v) if v is not None else "n/a", v)
        for mname, tag in MIX.items():
            for e, x in des["mixes"][mname].items():
                A(f"Mix{tag}Share{mp.camel(e)}", mp.pct(x), x)
        g = des["abstention"]["first_pipeline_gated (description)"]
        for grp, tag in (("candidate_contested", "Con"), ("all_winner_task", "All"), ("ex_parte", "Ex")):
            a = g[grp]
            ao, c = a["answered_only"], a["answered_only"]["confusion"]
            for nm, v, f in (("N", a["n_all"], mp.intg), ("Answered", a["n_answered"], mp.intg), ("Abstained", a["abstained"], mp.intg), ("Cov", a["coverage"], mp.pct), ("AnsAcc", ao["accuracy"], mp.pct),
                             ("AnsMcc", ao["mcc"], sg), ("RecC", ao["claimant_recall"], mp.pct), ("RecR", ao["respondent_recall"], mp.pct), ("TP", c["tp"], mp.intg), ("FN", c["fn"], mp.intg),
                             ("FP", c["fp"], mp.intg), ("TN", c["tn"], mp.intg), ("ZeroAcc", a["zero_credit_all_cases"]["accuracy"], mp.pct),
                             ("SensMcc", a["sensitivity_abstain_is_opposite_answer"]["mcc"], sg)):
                A(f"Gated{tag}{nm}", f(v) if v is not None else "n/a", v)
        _table_design(out, des)
    else:
        A("DevNAll", pend)

    # ---- participation -----------------------------------------------------------------------------------------------------------------
    if par:
        for key, tag in (("flaw_all_dev", "AllDev"), ("flaw_all_dev_fact_free_filter_on", "AllDevFF"), ("flaw_registered_set", "Reg")):
            for gname, d in par[key].items():
                gtag = ("Dismissed" if gname == "dismissed" else "Decreed" if gname == "decreed" else "Cand" if gname.startswith("candidate") else "ExParte")
                for nm, v, f in (("N", d["n"], mp.intg), ("Absent", d["absent"], mp.intg), ("Appeared", d["appeared"], mp.intg), ("Unclear", d["unclear"], mp.intg),
                                 ("AbsentShare", d["absent_share"], mp.pct), ("AbsentShareFlagged", d.get("absent_share_of_flagged"), mp.pct)):
                    A(f"Flaw{tag}{gtag}{nm}", f(v) if v is not None else "n/a", v)
        for gname, d in par["all_dev_by_tag_fact_free_filter_on"].items():
            for k2, v in d.items():
                A(f"FlawTagFF{mp.camel(gname)}{mp.camel(k2)}", mp.intg(v), v)
        for gname, tag in PG.items():
            g = par["table"][gname]
            A(f"Part{tag}N", mp.intg(g["n"]), g["n"])
            A(f"Part{tag}Base", mp.pct(g["base_rate"]), g["base_rate"])
            for k, m in g["systems"].items():
                S = SYS.get(k)
                if not S or not m or m.get("not_run") or m.get("n") == 0:
                    continue
                lo, hi = _mcc_ci(m)
                for nm, v, f in (("Acc", m.get("accuracy"), mp.pct), ("Bal", m.get("balanced_accuracy"), mp.pct), ("Mcc", m.get("mcc"), sg), ("MccLo", lo, sg), ("MccHi", hi, sg)):
                    if v is not None:
                        A(f"Part{tag}{S}{nm}", f(v), v)
        _table_participation(out, par)

    # ---- paired tests ------------------------------------------------------------------------------------------------------------------
    if tst:
        A("TestNClusters", mp.intg(tst["clusters"]), tst["clusters"])
        for cname, c in tst["candidates"].items():
            ct = CAND[cname]
            pe = c["primary_endpoint_dev"]
            for nm, v, f in (("Mcc", pe["mcc"], sg), ("EndAware", pe["mcc_ending_aware"], sg), ("Diff", pe["diff"], sg), ("Lo", pe["ci95"][0], sg), ("Hi", pe["ci95"][1], sg),
                             ("BootP", pe["p_bootstrap"], mp.pval)):
                A(f"Test{ct}Primary{nm}", f(v), v)
            for name, r in c["rows"].items():
                h = HYP[name.split(" ")[0]]
                he, hc = c["holm_exact_mcnemar"].get(name, {}), c["holm_clustered_mcnemar"].get(name, {})
                for nm, v, f in (("AccDiff", r["acc_diff"], mp.pts), ("AOnly", r["a_only_correct"], mp.intg), ("BOnly", r["b_only_correct"], mp.intg), ("ExactP", r["exact_mcnemar_p_ignoring_clusters"], mp.pval),
                                 ("WaldP", r["ratio_estimator_p"], mp.pval), ("ClusterP", r["clustered_mcnemar_p"], mp.pval), ("HolmExact", he.get("holm_p"), mp.pval), ("HolmCluster", hc.get("holm_p"), mp.pval),
                                 ("MccDiff", r["mcc_diff"], sg), ("MccDiffLo", r["mcc_diff_ci95"][0], sg), ("MccDiffHi", r["mcc_diff_ci95"][1], sg), ("MccBootP", r["mcc_bootstrap_p"], mp.pval)):
                    A(f"Test{ct}{h}{nm}", f(v) if v is not None else "n/a", v)
        _table_tests(out, tst)

    # ---- baselines, debug, length -----------------------------------------------------------------------------------------------------
    if bas:
        A("BaseEndAwareDiffRows", mp.intg(bas["ending_aware_vs_always_claimant_differing_rows"]), bas["ending_aware_vs_always_claimant_differing_rows"])
        for k, d in bas["rows"].items():
            S = SYS.get(k)
            if not S:
                continue
            c = d["contested"]
            lo, hi = _mcc_ci(c)
            for nm, v, f in (("ConAcc", c.get("accuracy"), mp.pct), ("ConMcc", c.get("mcc"), sg), ("ConMccLo", lo, sg), ("ConMccHi", hi, sg), ("ExAcc", d["ex_parte"].get("accuracy"), mp.pct),
                             ("PoolAcc", d["pooled_all"].get("accuracy"), mp.pct)):
                A(f"Base{S}{nm}", f(v) if v is not None else "n/a", v)
        for k, r in bas["paired"].items():
            tag = "CaseTypeVsBert" if k.endswith("inlegalbert_description") else "CaseTypeVsMajority"
            for nm, v, f in (("MccDiff", r["mcc_diff"], sg), ("Lo", r["mcc_diff_ci95"][0], sg), ("Hi", r["mcc_diff_ci95"][1], sg), ("BootP", r["mcc_bootstrap_p"], mp.pval),
                             ("AccDiff", r["acc_diff"], mp.pts), ("ClusterP", r["clustered_mcnemar_p"], mp.pval)):
                A(f"Pair{tag}{nm}", f(v), v)
        lc = bas["length_check"]
        A("LenMedianChars", mp.intg(round(lc["description_chars_contested"]["median"])), lc["description_chars_contested"]["median"])
        A("LenCorr", sg(lc["point_biserial_corr_with_claimant_win_contested"]), lc["point_biserial_corr_with_claimant_win_contested"])
        _table_baselines(out, bas)
    if dbg:
        for i, tag in ((0, "Pooled"), (1, "ContOnly")):
            f = dbg["fits"][i]
            for nm, v, fm in (("Mcc", f["contested_mcc"], sg), ("Acc", f["contested_accuracy"], mp.pct), ("ExAcc", f["ex_parte_accuracy"], mp.pct), ("ShareC", f["claimant_share_predicted_contested"], mp.pct)):
                A(f"ProcFit{tag}{nm}", fm(v) if v is not None else "n/a", v)
        for cue, d in dbg["cue_vs_winner_correlation"].items():
            if d["contested"] is not None:
                A(f"ProcCorrContested{mp.camel(cue)}", sg(d["contested"]), d["contested"])

    # ---- local-model checks, keywords, memorisation ----------------------------------------------------------------------------------
    if leak:
        A("LeakLocNCommon", mp.intg(leak["n_common"]), leak["n_common"])
        for name, m in leak["arms"].items():
            tag = "Orig" if name.startswith("original") else "Pos" if name.startswith("positive") else "Mask"
            lo, hi = _mcc_ci(m)
            for nm, v, f in (("Acc", m["accuracy"], mp.pct), ("Bal", m["balanced_accuracy"], mp.pct), ("Mcc", m["mcc"], sg), ("MccLo", lo, sg), ("MccHi", hi, sg), ("Cov", m["coverage"], mp.pct)):
                A(f"LeakLoc{tag}{nm}", f(v) if v is not None else "n/a", v)
        for name, d in leak["paired"].items():
            tag = "Pos" if name.startswith("positive") else "Mask"
            for nm, v, f in (("Diff", d["acc_diff"], mp.pts), ("Lo", d["ci95"][0], mp.pts), ("Hi", d["ci95"][1], mp.pts), ("LoNinety", d["ci90"][0], mp.pts), ("HiNinety", d["ci90"][1], mp.pts)):
                A(f"LeakLoc{tag}{nm}", f(v), v)
            A(f"LeakLoc{tag}Equiv", "yes" if d["equivalent_within_5_points_tost"] else "no", d["equivalent_within_5_points_tost"])
    if kw:
        for e, d in kw["by_ending"].items():
            for grp, v in d.items():
                if isinstance(v, dict):
                    A(f"Kw{mp.camel(e)}{mp.camel(grp)}", mp.pct(v["share"]), v["share"])
            A(f"Kw{mp.camel(e)}N", mp.intg(d["n"]), d["n"])
    if exo:
        for name, d in exo["rows"].items():
            if "status" in d:
                continue
            tag = ("Llama" if name.startswith("Llama") else "Qwen") + ("Zsr" if name.endswith("x_zsr") else "Zs")
            for nm, v, f in (("ExAcc", d["ex_parte_accuracy"], mp.pct), ("PoolAcc", d["pooled_weighted_accuracy"], mp.pct), ("Rows", d["ex_parte_answered_rows"], mp.intg)):
                A(f"Open{tag}{nm}", f(v), v)
    if mem:
        A("MemDevAfter", mp.intg(mem["dev_decided_after_cutoff"]), mem["dev_decided_after_cutoff"])
        A("MemDevUndated", mp.intg(mem["dev_undated"]), mem["dev_undated"])
        A("MemTestEst", mp.intg(round(mem["test_after_cutoff_estimate"])), mem["test_after_cutoff_estimate"])
        A("MemDevN", mp.intg(mem["dev_n"]), mem["dev_n"])
    # ---- NyayaAnumana audit checks ----------------------------------------------------------------------------------------------------
    if ny:
        r = ny["metric_reconciliation"]
        for nm, v, f in (("N", r["n"], mp.intg), ("Acc", r["accuracy"], lambda x: f"{x:.4f}"), ("FStd", r["macro_f1_standard"], lambda x: f"{x:.4f}"), ("FTheirs", r["macro_f1_their_definition"], lambda x: f"{x:.4f}"),
                         ("FReported", r["reported_by_the_paper_their_table_5"], lambda x: f"{x:.4f}")):
            A(f"Ny{nm}", f(v), v)
        oth = r["other_rows_where_the_definitions_differ"].get("recipe_majority_fill") or {}
        if oth:
            A("NyRecipeFStd", f"{oth['standard']:.3f}", oth["standard"])
            A("NyRecipeFTheirs", f"{oth['theirs']:.3f}", oth["theirs"])
        gs = ny["gain_share_definition"]
        A("NyMajorityAcc", f"{gs['acc_majority']:.3f}", gs["acc_majority"])
        A("NyTypeOnlyAcc", f"{gs['acc_type_only']:.3f}", gs["acc_type_only"])
        for mname, d in gs["models"].items():
            tag = "Bert" if mname.startswith("InLegalBERT") else "Tfidf"
            A(f"NyGain{tag}Total", f"{d['gain_over_majority']:.3f}", d["gain_over_majority"])
            A(f"NyGain{tag}Mix", f"{d['case_mix_component']:.3f}", d["case_mix_component"])
            A(f"NyGain{tag}Within", f"{d['within_type_skill']:.3f}", d["within_type_skill"])
            A(f"NyGain{tag}Share", mp.pct(d["share_explained_by_case_mix"]), d["share_explained_by_case_mix"])
        ht = ny["head_vs_tail"]["data"]
        for side, key in (("End", "end_only_last510"), ("Open", "opening_only_first510")):
            v = ht.get(key) or {}
            for nm, k2, f in (("F", "macro_f1", lambda x: f"{x:.3f}"), ("Acc", "acc", lambda x: f"{x:.3f}"), ("Mcc", "mcc", lambda x: f"{x:.2f}")):
                if v.get(k2) is not None:
                    A(f"NyHt{side}{nm}", f(v[k2]), v[k2])
        d = ht.get("macro_f1_end_minus_opening") or {}
        if d:
            A("NyHtGap", f"{d['point']:.3f}", d["point"])
            A("NyHtGapLo", f"{d['ci'][0]:.3f}", d["ci"][0])
            A("NyHtGapHi", f"{d['ci'][1]:.3f}", d["ci"][1])
        lo = ht.get("docs_over_1020_tokens_head_and_tail_windows_disjoint") or {}
        for side, key in (("End", "end_only"), ("Open", "opening_only")):
            v = lo.get(key) or {}
            if v.get("macro_f1") is not None:
                A(f"NyHtLong{side}F", f"{v['macro_f1']:.3f}", v["macro_f1"])
        if lo.get("n") is not None:
            A("NyHtLongN", mp.intg(lo["n"]), lo["n"])
            A("NyHtLongShare", mp.pct(lo["share"]), lo["share"])
        A("NyHtN", mp.intg(ht["n"]), ht["n"])
        for pref, d in ny.get("by_prefix", {}).items():
            A(f"NyPrefix{mp.camel(pref)}N", mp.intg(d["n"]), d["n"])
            A(f"NyPrefix{mp.camel(pref)}Share", mp.pct(d["share"]), d["share"])
        it = ny.get("items", {})
        if it:
            A("NyItemsN", mp.intg(it["n"]), it["n"])
            A("NyLabelShare", mp.pct(it["label_share_1"]), it["label_share_1"])
            A("NyFactFreeShare", mp.pct(it["fact_free_share"]), it["fact_free_share"])
            A("NyDuplicates", mp.intg(it["duplicate_text_rows"]), it["duplicate_text_rows"])
            A("NyCivilDecreeN", mp.intg(it["civil_decree_tags_by_our_rules"]), it["civil_decree_tags_by_our_rules"])
    # ---- extractive coverage, first-cut positive control, input filter -----------------------------------------------------------------
    cov = _j(RF / "extract_coverage.json")
    if cov:
        A("ExtractCoverageAll", mp.pct(cov["all_dev"]["share"]), cov["all_dev"]["share"])
        A("ExtractCoverageRegistered", mp.pct(cov["winner_task_denominator"]["share"]), cov["winner_task_denominator"]["share"])
        A("ExtractCoverageRegisteredN", mp.intg(cov["winner_task_denominator"]["n"]), cov["winner_task_denominator"]["n"])
        A("ExtractCoverageRegisteredCut", mp.intg(cov["winner_task_denominator"]["cut"]), cov["winner_task_denominator"]["cut"])
    pcj = _j(DATA / "second_run" / "analysis" / "second_run_analysis.json")
    if pcj:
        v1 = next((v for v in pcj["views"] if v["rule"] == "v1" and v["fact_free_filter"]), None)
        for k, tag in (("x_zs", "XZs"), ("x_zsr", "XZsr"), ("x_zsr_at_filing", "XZsrMasked")):
            m = (v1 or {}).get("contested", {}).get(k)
            if m:
                A(f"PosCtrl{tag}Acc", mp.pct(m["accuracy"]), m["accuracy"])
                A(f"PosCtrl{tag}Mcc", sg(m["mcc"]), m["mcc"])
    if par:
        from scripts.input_quality import SHORT_ORDER_MAX_CHARS
        A("FilterThreshold", mp.intg(SHORT_ORDER_MAX_CHARS), SHORT_ORDER_MAX_CHARS)
        allt, ff = par["all_dev_by_tag"], par["all_dev_by_tag_fact_free_filter_on"]
        tot_all = sum(sum(d.values()) for d in allt.values())
        tot_ff = sum(sum(d.values()) for d in ff.values())
        A("FilterTotalAll", mp.intg(tot_all), tot_all)
        A("FilterRemovedAll", mp.intg(tot_all - tot_ff), tot_all - tot_ff)
        for tag, name in (("decreed", "Decreed"), ("dismissed", "Dismissed"), ("ex_parte_decreed", "ExParteDecreed")):
            n_all, n_ff = sum(allt[tag].values()), sum(ff[tag].values())
            A(f"FilterTotal{name}", mp.intg(n_all), n_all)
            A(f"FilterRemoved{name}", mp.intg(n_all - n_ff), n_all - n_ff)
            A(f"FilterShare{name}", mp.pct((n_all - n_ff) / n_all), (n_all - n_ff) / n_all)
    # ---- contamination -----------------------------------------------------------------------------------------------------------------
    if contam:
        files = contam["files"]
        A("ContamFiles", mp.intg(len(files)), len(files))
        A("ContamAfterFreeze", mp.intg(sum(1 for f in files if not f["before_freeze"])), sum(1 for f in files if not f["before_freeze"]))
        A("ContamTestN", mp.intg(contam["test_n"]), contam["test_n"])
    return inputs


def _write(out: Path, name: str, caption: str, label: str, header: list[str], rows: list[list[str]], colspec: str, note: str = "", wide: bool = False) -> None:
    mp.tex_table(out / "tables" / name, caption, label, header, rows, colspec, note, wide)


def _tx(v, kind="pct"):
    return "n/a" if v is None else (mp.pct(v) if kind == "pct" else sg(v))


def _table_design(out: Path, des: dict) -> None:
    rows = []
    for k, d in des["systems"].items():
        c, a = d["candidate_contested"], d["pooled_all"]
        lo, hi = _mcc_ci(c)
        a_ok = not a.get("not_run")
        label = d["label"].replace("&", "\\&").replace("%", "\\%")
        rows.append([label, _tx(a.get("accuracy") if a_ok else None), _tx(a.get("mcc") if a_ok else None, "m"), _tx(c.get("accuracy")), _tx(c.get("balanced_accuracy")),
                     (_tx(c.get("mcc"), "m") + (f" ({sg(lo)} to {sg(hi)})" if lo is not None else "")),
                     str(des["rank_by_pooled_accuracy"].get(k, "n/a")), str(des["rank_by_contested_mcc"].get(k, "n/a"))])
    _write(out, "dev_2x2.tex", "District development split, tag rule v1: every system on all winner-task cases (pooled, registered weights) and on candidate contested cases. "
           "Supervised rows use court-grouped out-of-fold predictions; LLM rows are zero-shot. The procedure-masked condition was selected on these data. Dev only.", "tab:dev2x2",
           ["System", "All: acc.", "All: MCC", "Cand. contested: acc.", "Bal. acc.", "MCC (95\\% CI)", "Rank all-acc.", "Rank MCC"], rows, "lrrrrlrr", wide=True)
    S = des["systems"]
    mixes = list(des["mixes"])
    rows2 = [[d["label"].replace("&", "\\&").replace("%", "\\%")] + [_tx(d["fixed_mix_accuracy"][m]) for m in mixes] for k, d in S.items() if k in ("always_claimant", "case_type_lr", "inlegalbert_description", "tfidf_lr",
                                                                                                                                         "d_zs", "first_zsr (description)", "d_zsr_at_filing", "d_pipeline_gate_off")]
    _write(out, "dev_fixedmix.tex", "Accuracy standardised to stated mixes of endings (dev). Mix shares are in the text.", "tab:devfixedmix", ["System", "Registered mix", "50/50", "Contested only", "Default only"], rows2, "lrrrr")


def _table_participation(out: Path, par: dict) -> None:
    rows = []
    for k in ("always_claimant", "case_type_lr", "inlegalbert_description", "d_zs", "first_zsr (description)", "d_zsr_at_filing", "d_pipeline_gate_off"):
        row = [par["system_labels"].get(k, k).replace("&", "\\&").replace("%", "\\%")]
        for g in ("defendant appeared", "defendant absent", "unclear"):
            m = par["table"][g]["systems"].get(k)
            ok = m and not m.get("not_run") and m.get("n") != 0
            row.append(f"{mp.pct(m['accuracy'])} / {sg(m['mcc'])}" if ok else "n/a")
        rows.append(row)
    _write(out, "dev_participation.tex", "District development split: accuracy / MCC by participation group, using the unvalidated respondent-appearance flag (defendant appeared, absent, unclear). Dev only.", "tab:devparticipation",
           ["System", "Defendant appeared", "Defendant absent", "Unclear"], rows, "lrrr")


def _table_tests(out: Path, tst: dict) -> None:
    rows = []
    for cname, c in tst["candidates"].items():
        for name, r in c["rows"].items():
            hc = c["holm_clustered_mcnemar"].get(name, {})
            rows.append([CAND[cname], name.split(" ")[0], mp.pts(r["acc_diff"]), mp.pval(r["exact_mcnemar_p_ignoring_clusters"]), mp.pval(r["clustered_mcnemar_p"]),
                         mp.pval(hc.get("holm_p")) if hc.get("holm_p") is not None else "n/a", f"{sg(r['mcc_diff'])} ({sg(r['mcc_diff_ci95'][0])} to {sg(r['mcc_diff_ci95'][1])})"])
    _write(out, "dev_tests.tex", "Paired tests on candidate contested dev cases for both best-LLM candidates (Reg = zero-shot + retrieval as first registered; Amend = procedure-masked, selected 19 Nov). "
           "Exact McNemar ignores court clusters; the clustered McNemar does not; Holm is over the six hypotheses per candidate. The court-cluster bootstrap on MCC is primary.", "tab:devtests",
           ["Candidate", "H", "Acc. diff.", "Exact McNemar $p$", "Clustered McNemar $p$", "Holm $p$ (clustered)", "MCC diff. (95\\% CI)"], rows, "llrrrrl", wide=True)


def _table_baselines(out: Path, bas: dict) -> None:
    rows = []
    for k, d in bas["rows"].items():
        c = d["contested"]
        lo, hi = _mcc_ci(c)
        rows.append([d["label"].replace("&", "\\&").replace("%", "\\%"), _tx(c.get("accuracy")), _tx(c.get("mcc"), "m") + (f" ({sg(lo)} to {sg(hi)})" if lo is not None else ""),
                     _tx(d["ex_parte"].get("accuracy")), _tx(d["pooled_all"].get("accuracy"))])
    _write(out, "dev_baselines.tex", "Added baselines on the same five court-grouped folds (dev).", "tab:devbaselines", ["System", "Cand. contested acc.", "MCC (95\\% CI)", "Ex parte acc.", "Pooled acc."], rows, "lrlrr")


def main() -> int:
    M = mp.Macros()
    out = OUT_DEFAULT
    build(M, out)
    (out / "numbers_review.tex").write_text(M.tex().replace("make_paper_results.py", "paper1_review_macros.py"), encoding="utf-8")
    (out / "numbers_review.json").write_text(json.dumps({"macros": M.items, "values": M.raw}, indent=1, default=str), encoding="utf-8")
    print(f"wrote {len(M.items)} review macros -> {out / 'numbers_review.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
