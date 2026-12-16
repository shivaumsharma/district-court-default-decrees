"""Macros and tables for the round 2 and round 3 results of the paper (24 Nov 2026). Reads stored result files only (no model call, no test case) and writes
paper/generated/numbers_round3.tex and paper/generated/tables/r3_*.tex. The older macros of numbers.tex are untouched.

Run (from backend/):  python -m scripts.paper_round3_macros
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D1 = ROOT / "backend" / "data_cache" / "paper1"
GEN = ROOT / "research" / "paper" / "generated"
RF = D1 / "review_fixes"
MAC: dict[str, str] = {}


def sg(x, nd=3) -> str:
    if x is None or x != x:
        return "n/a"
    s = f"{abs(x):.{nd}f}"
    return ("$+$" if x >= 0 and round(x, nd) != 0 else "$-$" if x < 0 and round(x, nd) != 0 else "") + s


def f3(x, nd=3) -> str:
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def pc(x, nd=1) -> str:
    return "n/a" if x is None or x != x else f"{100 * x:.{nd}f}\\%"


def ints(n) -> str:
    return f"{int(n):,}".replace(",", "{,}")


def rng(a) -> str:
    return f"{sg(a[0])} to {sg(a[1])}"


def M(name: str, val: str) -> None:
    name = re.sub(r"\d", lambda m: ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"][int(m.group(0))], name)   # control sequences cannot hold digits
    assert re.fullmatch(r"[A-Za-z]+", name), name
    MAC["NumRound" + name] = val


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> int:
    # ------------------------------------------------------------ paired gaps on the fully contested rows
    g = load(RF / "fc_gaps.json")
    keymap = {"case type LR (canonical, reference)": "GapCt", "TF-IDF + LR on descriptions": "GapTfidf", "TF-IDF class-balanced (L1 settings)": "GapTfidfLone", "procedure-only LR": "GapProc",
              "metadata + length LR": "GapMeta", "TF-IDF + case type LR": "GapTfidfCt", "InLegalBERT on descriptions (contested-only training)": "GapBertDesc", "InLegalBERT on extracts (contested-only training)": "GapBertExt"}
    M("FcN", ints(g["n_scored"]))
    M("FcRate", pc(g["claimant_rate"]))
    gap_rows = []
    for k, m in g["models"].items():
        n = keymap[k]
        M(n + "Mcc", sg(m["mcc"]))
        M(n + "MccCi", rng(m["mcc_ci95"]))
        if m["difference_ci95"]:
            M(n + "Diff", sg(m["difference_to_case_type"]))
            M(n + "DiffCi", rng(m["difference_ci95"]))
        gap_rows.append((k, m))
    # ------------------------------------------------------------ C+H2, case type (bundle_full) and LLM scale (E3)
    be = load(D1 / "bundle_full" / "eval.json")["sets"]
    for tag, key in (("All", "all contested | pooled"), ("Fc", "fully contested | pooled"), ("FcAp", "fully contested | Andhra Pradesh"), ("FcTs", "fully contested | Telangana")):
        s = be[key]
        M(f"Chh2{tag}N", ints(s["n"]))
        M(f"Chh2{tag}Mcc", sg(s["C+H2"]["mcc"]))
        M(f"Chh2{tag}MccCi", rng(s["C+H2"]["ci95"]))
        M(f"Ct{tag}Mcc", sg(s["case-type LR (registered folds)"]["mcc"]))
        d = s["C+H2 minus case-type LR (registered folds)"]
        M(f"Chh2{tag}Diff", sg(d["difference"]))
        M(f"Chh2{tag}DiffCi", rng(d["ci95"]))
        M(f"Chh2{tag}Rate", pc(s["claimant_rate"]))
    e3 = load(D1 / "e3" / "e3_eval.json")["models"]
    names = {"llama3.1:8b": "Llama", "qwen2.5:14b": "Qwen", "openai/gpt-oss-120b": "Groq"}
    e3_rows = []
    for tag, n in names.items():
        d = e3.get(tag, {})
        if "mcc_H2" in d:
            M(n + "Rows", ints(d["usable"]))
            M(n + "Plan", ints(d["rows_in_plan"]))
            M(n + "Status", d["status"])
            M(n + "Mcc", sg(d["mcc_H2"]))
            M(n + "MccCi", rng(d["mcc_H2_ci95"]))
            M(n + "CtMcc", sg(d["mcc_case_type"]))
            M(n + "Diff", sg(d["difference"]))
            M(n + "DiffCi", rng(d["difference_ci95"]))
            M(n + "Auroc", f3(d["auroc"]))
            M(n + "AurocCt", f3(d["auroc_case_type"]))
            M(n + "Usable", pc(d["usable_share_of_lines"]))
            e3_rows.append((tag, d))
        else:
            M(n + "Status", d.get("status", "not run"))
    for fn, nm in (("out_gpt-oss-120b.jsonl", "GroqLines"), ("role_gpt-oss-120b.jsonl", "GroqRoleLines")):
        f = D1 / "e3" / fn
        M(nm, ints(sum(1 for x in f.read_text(encoding="utf-8").splitlines() if x.strip())) if f.exists() else "0")
    M("GroqQueue", ints(2061))
    # ------------------------------------------------------------ canonical (contested-only trained) supervised rows, all contested and fully contested
    pp = load(RF / "p2_p3_p4.json")["supervised"]
    for key, n in (("inlegalbert_description", "CanBertDesc"), ("inlegalbert_extract", "CanBertExt"), ("procedure_only", "CanProc"), ("tfidf_lr", "CanTfidf"), ("tfidf_L1_settings", "CanTfidfLone"),
                   ("case_type_lr", "CanCt"), ("metadata_length", "CanMeta"), ("text_case_type_lr", "CanTfidfCt")):
        for sub, tag in (("all_contested", "All"), ("fully_contested", "Fc")):
            x = pp[key]["trained_on_contested_only"][sub]
            M(f"{n}{tag}Mcc", sg(x["mcc"]))
            M(f"{n}{tag}MccCi", rng(x["mcc_ci95"]))
            M(f"{n}{tag}Acc", pc(x["accuracy"]))
    au = load(D1 / "d6" / "auroc.json")["sets"]
    for key, tag in (("all contested", "All"), ("fully contested", "Fc")):
        x = au[key]
        M(f"Auroc{tag}Chh2", f3(x["auroc_C+H2_probability"]))
        M(f"Auroc{tag}Ct", f3(x["auroc_case_type_LR"]))
        M(f"Auroc{tag}Diff", sg(x["difference"]))
        M(f"Auroc{tag}DiffCi", rng(x["difference_ci95"]))
    # ------------------------------------------------------------ D6 stability
    d6 = load(D1 / "d6" / "d6_eval.json")
    rr = d6["D6b_rerun"]
    M("RerunN", ints(rr["answered_both_times"]))
    M("RerunFlip", pc(rr["answer_flip_rate"]))
    M("RerunDp", f3(rr["mean_abs_probability_change"]))
    M("RerunOver", pc(rr["share_with_probability_change_over_0.1"]))
    for key, n in (("D6c_label_swap", "Label"), ("D6c_role_swap", "Role")):
        d = d6[key]
        M(n + "N", ints(d["n"]))
        M(n + "Cons", pc(d["answer_consistent_share"]))
        M(n + "Orig", sg(d["mcc_original_answers_on_these_rows"]))
        M(n + "Swap", sg(d["mcc_swapped_answers_mapped_back"]))
        M(n + "SwapCi", rng(d["mcc_swapped_mapped_back_ci95"]))
        M(n + "Diff", sg(d["mcc_difference_swapped_minus_original"]))
        M(n + "DiffCi", rng(d["mcc_difference_ci95"]))
    # ------------------------------------------------------------ stress.json (S-A to S-G)
    st = load(RF / "stress.json")
    if st:
        order = ["all contested (v1 tags)", "contested under v2 tags (scored against the v2 label)", "A: appearance flag true", "B: written statement or defendant witness or exhibits", "A and B",
                 "C: no absence cue", "A and C", "A and B and C (fully contested, registered)"]
        short = {order[0]: "all contested, v1 tags", order[1]: "contested, v2 tags", order[2]: "A: defendant appeared (flag)", order[3]: "B: defence activity", order[4]: "A and B",
                 order[5]: "C: no absence cue", order[6]: "A and C", order[7]: "A, B and C (fully contested)"}
        mnames = ["case type LR", "procedure-only LR", "TF-IDF class-balanced", "InLegalBERT (descriptions)", "C+H2 (sarvam-105b)"]
        L = ["% GENERATED by backend/scripts/paper_round3_macros.py", "\\begin{table*}[t]", "\\centering",
             "\\caption{Definition stress test: contested MCC of each system on every definition of the evaluation set the stored flags allow (dev; court-cluster 95\\% intervals for the case-type model). All models are trained on contested rows only with the registered court-grouped folds.}",
             "\\label{tab:r3defs}", "\\footnotesize", "\\begin{tabular}{lrrrrrrr}", "\\toprule", "Evaluation set & $n$ & Claimant rate & Case type (95\\% CI) & Procedure-only & TF-IDF (L1) & InLegalBERT & C+H2 \\\\", "\\midrule"]
        for k in order:
            s = st["S_A_definitions"][k]
            m = s["models"]
            ct = m["case type LR"]
            L.append(f"{short[k]} & {ints(s['n'])} & {pc(s['claimant_rate'])} & {sg(ct['mcc'])} ({rng(ct['mcc_ci95'])}) & {sg(m['procedure-only LR']['mcc'])} & {sg(m['TF-IDF class-balanced']['mcc'])} & {sg(m['InLegalBERT (descriptions)']['mcc'])} & {sg(m['C+H2 (sarvam-105b)']['mcc'])} \\\\")
        L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
        (GEN / "tables" / "r3_definitions.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
        a = st["S_A_definitions"]
        M("DefProcAll", sg(a[order[0]]["models"]["procedure-only LR"]["mcc"]))
        M("DefProcAB", sg(a[order[4]]["models"]["procedure-only LR"]["mcc"]))
        M("DefProcFc", sg(a[order[7]]["models"]["procedure-only LR"]["mcc"]))
        M("DefProcA", sg(a[order[2]]["models"]["procedure-only LR"]["mcc"]))
        M("DefProcB", sg(a[order[3]]["models"]["procedure-only LR"]["mcc"]))
        bd = [(v["models"]["InLegalBERT (descriptions)"]["diff_to_case_type"], v["models"]["InLegalBERT (descriptions)"]["diff_ci95"]) for v in a.values()]
        cd = [(v["models"]["C+H2 (sarvam-105b)"]["diff_to_case_type"], v["models"]["C+H2 (sarvam-105b)"]["diff_ci95"]) for v in a.values()]
        M("DefBertDiffMin", sg(min(x[0] for x in bd)))
        M("DefBertDiffMax", sg(max(x[0] for x in bd)))
        M("DefBertLoMin", sg(min(x[1][0] for x in bd)))
        M("DefChhDiffMin", sg(min(x[0] for x in cd)))
        M("DefChhDiffMax", sg(max(x[0] for x in cd)))
        M("DefCtMin", sg(min(v["models"]["case type LR"]["mcc"] for v in a.values())))
        M("DefCtMax", sg(max(v["models"]["case type LR"]["mcc"] for v in a.values())))
        M("DefVtwoDrop", ints(a[order[0]]["n"] - a[order[1]]["n"]))
        ag = load(RF / "ecourts_disp_large.json")["summary"]
        for lab, x in (("Ap", ag["by_state"]["Andhra Pradesh"]["agreement_v1_unweighted"]), ("Ts", ag["by_state"]["Telangana"]["agreement_v1_unweighted"]), ("Pool", ag["pooled"]["agreement_v1_unweighted"])):
            M("Agree" + lab, pc(x["rate"]))
            M("Agree" + lab + "N", ints(x["n"]))
        M("AgreeRandom", pc(load(RF / "ecourts_disp_random.json")["summary"]["winner_direction_agreement_v1"]["rate"]))
        M("AgreeRandomN", ints(load(RF / "ecourts_disp_random.json")["summary"]["winner_direction_agreement_v1"]["n_both_have_a_winner"]))
        M("DefProcC", sg(a[order[5]]["models"]["procedure-only LR"]["mcc"]))
        for i, nm in enumerate(["All", "Vtwo", "A", "B", "AB", "C", "AC", "Fc"]):
            M(f"Def{nm}N", ints(a[order[i]]["n"]))
            M(f"Def{nm}Rate", pc(a[order[i]]["claimant_rate"]))
            M(f"Def{nm}Ct", sg(a[order[i]]["models"]["case type LR"]["mcc"]))
            M(f"Def{nm}Chh2", sg(a[order[i]]["models"]["C+H2 (sarvam-105b)"]["mcc"]))
            M(f"Def{nm}Bert", sg(a[order[i]]["models"]["InLegalBERT (descriptions)"]["mcc"]))
        cr = st["check_reproduces_earlier_numbers"]
        M("Chh2FcThrAll", sg(cr["C+H2_fc_mcc_threshold_on_all_contested_rows"]))
        M("Chh2FcThrFc", sg(cr["C+H2_fc_mcc_threshold_on_fc_rows_only (the E3 way)"]))
        # ceiling
        cb = st["S_B_ceiling"]
        for sub, lab in (("fully contested", "Fc"), ("all contested", "All")):
            for a_, nm in ((0.90, "A90"), (0.932, "A932"), (0.96, "A96"), (0.98, "A98")):
                c = cb[sub][f"a={a_}"]
                M(f"Ceil{lab}{nm}Sym", f3(c["symmetric"], 2))
                M(f"Ceil{lab}{nm}Cl", f3(c["claimant_labelled_respondent"], 2))
                M(f"Ceil{lab}{nm}Re", f3(c["respondent_labelled_claimant"], 2))
        # Priest-Klein
        pk = st["S_C_priest_klein"]
        for sub, lab in (("fully contested", "Fc"), ("all contested", "All")):
            M(f"Pk{lab}Rate", pc(pk[sub]["claimant_rate"]))
            M(f"Pk{lab}Ci", f"{pc(pk[sub]['ci95'][0])} to {pc(pk[sub]['ci95'][1])}")
            M(f"Pk{lab}Courts", ints(pk[sub]["courts"]))
            for s_, v_ in pk[sub]["by_state"].items():
                tag = "Ap" if s_.startswith("Andhra") else "Ts"
                M(f"Pk{lab}{tag}Rate", pc(v_["rate"]))
                M(f"Pk{lab}{tag}Ci", f"{pc(v_['ci95'][0])} to {pc(v_['ci95'][1])}")
                M(f"Pk{lab}{tag}N", ints(v_["n"]))
        h = pk["heterogeneity_chi2_ignoring_clusters"]
        M("PkChi", f3(h["chi2"], 1))
        M("PkDof", ints(h["dof"]))
        M("PkCats", ints(h["categories"]))
        M("PkRangeLo", pc(h["range_of_rates"][0]))
        M("PkRangeHi", pc(h["range_of_rates"][1]))
        M("PkP", "$<0.001$" if h["p"] < 0.001 else f"${h['p']:.3f}$")
        # scaling
        sc = st["S_D_data_scaling_fully_contested"]
        for fr, nm in (("25%", "S25"), ("50%", "S50"), ("100%", "S100")):
            for mname, tag in (("case type LR", "Ct"), ("TF-IDF class-balanced", "Tf"), ("InLegalBERT (descriptions)", "Bert")):
                if mname in sc.get(fr, {}):
                    M(f"Scale{nm}{tag}", sg(sc[fr][mname]["mcc"]))
                    M(f"Scale{nm}{tag}Ci", rng(sc[fr][mname]["mcc_ci95"]))
        if "S_D_bert_100_minus_25" in st:
            M("ScaleBertGain", sg(st["S_D_bert_100_minus_25"]["diff"]))
            M("ScaleBertGainCi", rng(st["S_D_bert_100_minus_25"]["ci95"]))
        # time and state splits
        ts = st["S_E_time_split"]
        M("TimeCut", str(ts["cut_year"]))
        M("TimeNTrain", ints(ts["n_train"]))
        M("TimeNTest", ints(ts["n_test"]))
        M("TimeYears", f"{min(ts['test_years'])} to {max(ts['test_years'])}")
        x_ = ts["models"]["case type LR"]["later-year fully contested rows"]
        M("TimeCtFc", sg(x_["time_split_mcc"]))
        M("TimeNFc", ints(x_["n"]))
        b_ = ts["models"].get("InLegalBERT (descriptions)")
        if isinstance(b_, dict):
            M("TimeBertCon", sg(b_["later-year contested rows"]["time_split_mcc"]))
            M("TimeBertConReg", sg(b_["later-year contested rows"]["registered_court_fold_mcc_same_rows"]))
        tl = ["% GENERATED by backend/scripts/paper_round3_macros.py", "\\begin{table}[t]", "\\centering",
              "\\caption{Time split within the development split: models trained on years up to the cut and scored on later years, against the registered court-grouped out-of-fold predictions of the same models on the same later-year rows (contested MCC; paired court-cluster 95\\% interval for the difference).}",
              "\\label{tab:r3time}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{\\columnwidth}{!}{%", "\\begin{tabular}{llrrr}", "\\toprule", "Model & Rows & Time split & Court folds & Difference (95\\% CI) \\\\", "\\midrule"]
        for mn, d in ts["models"].items():
            if isinstance(d, str):
                tl.append(f"{mn} & & {d} & & \\\\")
                continue
            for rw, lab in (("later-year contested rows", "contested"), ("later-year fully contested rows", "fully contested")):
                x = d[rw]
                tl.append(f"{mn} & {lab} ({ints(x['n'])}) & {sg(x['time_split_mcc'])} & {sg(x['registered_court_fold_mcc_same_rows'])} & {sg(x['difference_time_minus_court_folds'])} ({rng(x['difference_ci95'])}) \\\\")
        tl += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
        (GEN / "tables" / "r3_time.tex").write_text("\n".join(tl) + "\n", encoding="utf-8")
        sx = st["S_E_state_transfer_exploratory"]
        for mn, tag in (("case type LR", "Ct"), ("TF-IDF class-balanced", "Tf"), ("procedure-only LR", "Pr")):
            for lab, nm in (("Andhra Pradesh, fully contested", "ApFc"), ("Telangana, fully contested", "TsFc")):
                M(f"State{tag}{nm}", sg(sx[mn][lab]["trained_on_the_other_state_mcc"]))
                M(f"State{tag}{nm}Reg", sg(sx[mn][lab]["registered_court_folds_mcc"]))
        # abstention
        ab = st["S_F_abstention_fully_contested"]
        for q in ("100%", "75%", "50%", "25%"):
            x = ab[q]
            n = "Q" + q.rstrip("%")
            M(n + "N", ints(x["rows_answered"]))
            M(n + "Chh2", sg(x["a_mcc"]))
            M(n + "Ct", sg(x["b_mcc"]))
            M(n + "Diff", sg(x["diff_a_minus_b"]))
            M(n + "DiffCi", rng(x["diff_ci95"]))
        # by case type table
        bc = st["S_G_by_case_type_fully_contested"]
        L = ["% GENERATED by backend/scripts/paper_round3_macros.py", "\\begin{table}[t]", "\\centering",
             "\\caption{Fully contested dev rows by case category (categories with at least 40 rows): claimant rate and accuracy of the case-type model, the category majority, C+H2 and InLegalBERT.}",
             "\\label{tab:r3bycat}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{\\columnwidth}{!}{%", "\\begin{tabular}{lrrrrrr}", "\\toprule",
             "Category & $n$ & Claimant & Case type & Majority & C+H2 & InLegalBERT \\\\", "\\midrule"]
        for c, x in bc.items():
            cn = c.replace("&", "\\&").replace("_", " ")[:44]
            L.append(f"{cn} & {x['n']} & {pc(x['claimant_rate'])} & {pc(x['acc_case_type'])} & {pc(x['acc_case_majority'])} & {pc(x['acc_C+H2'])} & {pc(x['acc_InLegalBERT'])} \\\\")
        L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
        (GEN / "tables" / "r3_bycat.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
        M("ByCatN", ints(len(bc)))
    # ------------------------------------------------------------ gaps table (trained models and LLMs)
    L = ["% GENERATED by backend/scripts/paper_round3_macros.py", "\\begin{table}[t]", "\\centering",
         "\\caption{Fully contested dev rows: contested MCC of each system and its paired difference to the canonical case-type model on the same rows (court-cluster 95\\% intervals, 4{,}000 replicates). Trained models use contested rows only.}",
         "\\label{tab:r3gaps}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{\\columnwidth}{!}{%", "\\begin{tabular}{lrr}", "\\toprule", "System & MCC (95\\% CI) & Difference to case type (95\\% CI) \\\\", "\\midrule"]
    order = ["case type LR (canonical, reference)", "InLegalBERT on descriptions (contested-only training)", "TF-IDF class-balanced (L1 settings)", "TF-IDF + case type LR", "metadata + length LR", "TF-IDF + LR on descriptions", "InLegalBERT on extracts (contested-only training)", "procedure-only LR"]
    disp = {"case type LR (canonical, reference)": "Case-type LR (reference)", "InLegalBERT on descriptions (contested-only training)": "InLegalBERT, descriptions", "TF-IDF class-balanced (L1 settings)": "TF-IDF, class-balanced",
            "TF-IDF + case type LR": "TF-IDF + case type", "metadata + length LR": "Metadata + length", "TF-IDF + LR on descriptions": "TF-IDF + LR (Table II setting)", "InLegalBERT on extracts (contested-only training)": "InLegalBERT, extracts", "procedure-only LR": "Procedure-only LR"}
    for k in order:
        m = g["models"][k]
        L.append(f"{disp[k]} & {sg(m['mcc'])} ({rng(m['mcc_ci95'])}) & " + ("--" if not m["difference_ci95"] else f"{sg(m['difference_to_case_type'])} ({rng(m['difference_ci95'])})") + " \\\\")
    L.append("\\midrule")
    s = be["fully contested | pooled"]
    d = s["C+H2 minus case-type LR (registered folds)"]
    L.append(f"C+H2, sarvam-105b (frozen prompt) & {sg(s['C+H2']['mcc'])} ({rng(s['C+H2']['ci95'])}) & {sg(d['difference'])} ({rng(d['ci95'])}) \\\\")
    lab = {"llama3.1:8b": "Llama 3.1 8B, same prompt", "qwen2.5:14b": "Qwen2.5 14B, same prompt", "openai/gpt-oss-120b": "gpt-oss-120b via Groq, same prompt"}
    for tag, d_ in e3_rows:
        part = "" if d_["usable"] >= 0.97 * d_["rows_in_plan"] else f" ($n={d_['usable']}$, partial)"
        L.append(f"{lab[tag]}{part} & {sg(d_['mcc_H2'])} ({rng(d_['mcc_H2_ci95'])}) & {sg(d_['difference'])} ({rng(d_['difference_ci95'])}) \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (GEN / "tables" / "r3_gaps.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    # ------------------------------------------------------------ external replication (E1)
    dl, ka = load(D1 / "e1_delhi" / "layers.json"), load(D1 / "e1_karnataka" / "layers.json")
    kc, ke = load(D1 / "e1_karnataka" / "counts.json"), load(D1 / "e1_kerala" / "counts.json")
    ch = load(D1 / "e1_delhi" / "chh2.json")
    ly = lambda x, k: next(v for kk, v in x["layers"].items() if kk.startswith(k))  # noqa: E731
    M("DelhiCases", ints(dl["cases_with_text"]))
    M("DelhiClusters", ints(dl["complexes"]))
    for lab, x in (("Delhi", dl), ("Karn", ka)):
        M(lab + "Winner", ints(ly(x, "winner_task")["n"]))
        M(lab + "WinnerRate", pc(ly(x, "winner_task")["claimant_rate"]))
        M(lab + "Con", ints(ly(x, "contested")["n"]))
        M(lab + "ConRate", pc(ly(x, "contested")["claimant_rate"]))
        M(lab + "Fc", ints(ly(x, "fully contested")["n"]))
        M(lab + "FcRate", pc(ly(x, "fully contested")["claimant_rate"]))
        M(lab + "Cases", ints(x["cases_with_text"]))
        M(lab + "ExParte", ints(x["ending_mix_v1"]["ex_parte_decreed"]))
        M(lab + "Compromise", ints(x["ending_mix_v1"]["compromise"]))
    M("DelhiNoTag", pc(dl["tag_rule_health"]["unknown_or_other_share_of_english"]))
    for k, v in dl["models"].items():
        if k.startswith("procedure-only (AP/Telangana-trained)"):
            M("DelhiProc" + ("Fc" if "fully" in k else "Con"), sg(v["mcc"]))
    for k, v in ka["models"].items():
        if k.startswith("procedure-only (AP/Telangana-trained)"):
            M("KarnProc" + ("Fc" if "fully" in k else "Con"), sg(v["mcc"]))
            if "fully" not in k:
                M("KarnProcConCi", rng(v["ci95"]))
    M("KarnEnglish", ints(kc["english_civil_suits_judgment_type"]))
    M("KeralaEnglish", ints(ke["english_civil_suits_judgment_type"]))
    M("KarnCutoff", ints(kc["cutoff"]))
    M("DelhiChhN", ints(ch["sample"]))
    M("DelhiChhMcc", sg(ch["mcc_H2"]))
    L = ["% GENERATED by backend/scripts/paper_round3_macros.py", "\\begin{table}[t]", "\\centering",
         "\\caption{External courts, frozen tag rules applied unchanged (descriptive only: Delhi has \\NumRoundDelhiClusters{} court clusters and Karnataka four, so no interval is meaningful). Claimant rate and always-claimant accuracy coincide on each layer.}",
         "\\label{tab:r3ext}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lrrrr}", "\\toprule", "Layer & \\multicolumn{2}{c}{Delhi (2025)} & \\multicolumn{2}{c}{Karnataka} \\\\", "& $n$ & claimant & $n$ & claimant \\\\", "\\midrule"]
    for lab_, key in (("Winner-task rows", "winner_task"), ("Contested", "contested"), ("Fully contested", "fully contested")):
        a1, b1 = ly(dl, key), ly(ka, key)
        L.append(f"{lab_} & {ints(a1['n'])} & {pc(a1['claimant_rate'])} & {ints(b1['n'])} & {pc(b1['claimant_rate'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (GEN / "tables" / "r3_external.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    out = ["% GENERATED by backend/scripts/paper_round3_macros.py. Do not edit: rerun the script."] + [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MAC.items())]
    # one macro of numbers.tex is stale after the 2x2 design was rerun (Spearman of the two rankings): take the regenerated value from numbers_review.tex, nothing else
    rv = (GEN / "numbers_review.tex").read_text(encoding="utf-8")
    m = re.search(r"\\newcommand\{\\NumTwoByTwoSpearman\}\{([^}]*)\}", rv)
    if m:
        out.append("\\renewcommand{\\NumTwoByTwoSpearman}{" + m.group(1) + "}")
    (GEN / "numbers_round3.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(len(MAC), "macros;", "stress.json present" if st else "stress.json NOT present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
