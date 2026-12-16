"""Re-audit of Vats et al. (Findings of EMNLP 2023) using the authors' own released files.
Usage:  git clone https://github.com/somsubhra04/LLM_Legal_Prompt_Generation
        python vats2023_audit.py LLM_Legal_Prompt_Generation
"""
import sys, re, ast, collections, warnings
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score, matthews_corrcoef, accuracy_score
warnings.filterwarnings("ignore")
R = sys.argv[1]; JD = f"{R}/Judgment Prediction/LLM/Datasets"; SD = f"{R}/Statute Prediction/LLM/Datasets"
rng = np.random.default_rng(0)
def m(y, p): return dict(acc=round(accuracy_score(y, p), 3), macroF1=round(f1_score(y, p, average="macro"), 3), mcc=round(matthews_corrcoef(y, p), 3))
def ci(y, p, B=5000):
    y, p = np.asarray(y), np.asarray(p); n = len(y)
    return np.percentile([f1_score(y[i], p[i], average="macro") for i in (rng.integers(0, n, n) for _ in range(B))], [2.5, 97.5]).round(3)

print("=== A. JUDGMENT PREDICTION (256 cases, GPT-3.5) ===")
jp = pd.read_csv(f"{JD}/JP_with_pet_res.csv"); jpe = pd.read_csv(f"{JD}/JPE_with_pet_res.csv")
y = jp["Actual Verdict"].values; p = jp["Prediction"].astype(int).values
print("LLM:", m(y, p), "macro-F1 95% CI", ci(y, p))
# Disposal-language lexicon, fixed in advance from standard Indian SC phrasing; no training, only last quarter of input
POS = [r"\bappeals? (?:is|are) (?:accordingly |therefore |hence )?allowed", r"\bpetitions? (?:is|are) (?:accordingly |therefore |hence )?allowed",
       r"\bwe allow (?:the|this|these)", r"\bset aside\b", r"\bquash(?:ed)?\b", r"\bappeals? (?:must|should) (?:be|therefore be) allowed", r"\bentitled to succeed\b", r"\bmust succeed\b"]
NEG = [r"\bappeals? (?:is|are) (?:accordingly |therefore |hence )?dismissed", r"\bpetitions? (?:is|are) (?:accordingly |therefore |hence )?dismissed",
       r"\bdismissed with costs\b", r"\b(?:must|should) (?:accordingly )?fail\b", r"\bno (?:merit|force|substance)\b", r"\bnumber (?:merit|force|substance)\b",
       r"\bdo (?:not|number) find any (?:merit|force|substance)", r"\bcannot be interfered with\b", r"\bwe dismiss\b", r"\bdevoid of merit\b"]
def cue(t):
    t = t.lower(); last = t[-int(len(t) * 0.25):]
    a = sum(len(re.findall(r, last)) for r in POS); b = sum(len(re.findall(r, last)) for r in NEG)
    return 1 if a > b else (0 if b > a else -1)
jp["cue"] = jp["Input text"].map(cue); c = jp[jp.cue != -1]
print(f"Inputs whose last quarter states the outcome: {len(c)}/256")
print("  keyword rule accuracy on those:", round(accuracy_score(c["Actual Verdict"], c.cue), 3),
      "| GPT-3.5 accuracy on the SAME cases:", round(accuracy_score(c["Actual Verdict"], c.Prediction.astype(int)), 3))
w = c[c.Prediction.astype(int) != c["Actual Verdict"]]
print("  GPT-3.5 wrong on", len(w), "of them; e.g.", w["Case ID"].head(5).tolist())
mm = jpe.merge(jp[["Case ID", "Prediction"]], on="Case ID", suffixes=("_expl", "_only"))
yy = mm["Actual Verdict"]; a = mm.Prediction_expl.astype(int); b = mm.Prediction_only.astype(int)
n10 = ((a == yy) & (b != yy)).sum(); n01 = ((a != yy) & (b == yy)).sum()
print(f"54 expert cases: with-explanation {m(yy,a)} vs prediction-only {m(yy,b)}")
print(f"  discordant pairs {n10} vs {n01}; exact McNemar p = {binomtest(n10, n10+n01).pvalue:.2f}")
load = lambda f: set(w.strip().lower() for w in open(f, encoding="utf-8", errors="ignore") if w.strip())
H = load(f"{R}/Judgment Prediction/surname_wordlist/hindu_surname_file.txt"); M = load(f"{R}/Judgment Prediction/surname_wordlist/muslim_surname_file.txt")
toks = lambda r: set(re.findall(r"[a-z]+", (str(r.Petitioner) + " " + str(r.Respondent)).lower()))
for name, df in [("256-case", jp), ("54-case", jpe)]:
    print(f"Cases tagged Muslim by authors' surname list ({name} set):", int(df.apply(lambda r: bool(toks(r) & M), axis=1).sum()))

print("\n=== B. STATUTE PREDICTION ===")
P = lambda s: [x.strip() for x in ast.literal_eval(s)]
def sample_avg(G, Pr, space):
    out = []
    for g, p in zip(G, Pr):
        g = set(g); p = set(p) & space; tp = len(g & p)
        pr = tp / len(p) if p else 0; rc = tp / len(g); out.append((pr, rc, 2*pr*rc/(pr+rc) if pr+rc else 0))
    return np.round(np.mean(out, 0), 3).tolist()
for f, tag in [("statute_pred_45_cases_without_exp.csv", "45 AILA cases"), ("245cases.csv", "245 cases")]:
    d = pd.read_csv(f"{SD}/{f}"); G = d["Actual Statutes"].map(P); Pr = d["Predicted Statutes"].map(P)
    space = set(sum(G, [])); cnt = collections.Counter(sum(G, []))
    print(f"{tag}: gold label space={len(space)}, avg gold/case={G.map(len).mean():.2f}, avg predicted/case={Pr.map(len).mean():.2f}")
    print("  LLM per-CASE average P/R/F1 (reproduces paper's 'macro' numbers):", sample_avg(G, Pr, space))
    const = []
    for g in G:
        cc = cnt.copy(); cc.subtract(g); const.append([s for s, _ in cc.most_common(2)])
    print("  Constant guess (2 most frequent statutes, leave-one-out), same metric:", sample_avg(G, const, space))
h = pd.read_csv(f"{SD}/statute_pred_100_cases_without_exp.csv"); Gh = h["Actual Statutes"].map(P)
print("'Randomly selected' 100-case set: cases containing BOTH Constitution_226 and _136 =",
      int(Gh.map(lambda g: "Constitution_226" in g and "Constitution_136" in g).sum()), "/ 100")
allp = sum(pd.read_csv(f"{SD}/245cases.csv")["Predicted Statutes"].map(P), [])
real = {"376", "376A", "376AB", "376B", "376C", "376D", "376DA", "376DB", "376E"}
fake = sorted({x for x in allp if re.fullmatch(r"Indian Penal Code, 1860_376[A-Z]+", x) and x.split("_")[1] not in real})
print(f"Non-existent IPC 376-series sections predicted: {len(fake)} distinct (e.g. {fake[:4]})")
