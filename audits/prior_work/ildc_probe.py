"""Probe ILDC test inputs (last-512-token versions, as released by Vats et al. 2023) for outcome leakage.
Usage: python ildc_probe.py LLM_Legal_Prompt_Generation
"""
import sys, re, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, matthews_corrcoef
d = pd.read_csv(f"{sys.argv[1]}/Judgment Prediction/LLM/Datasets/JP.csv")
X, y = d["Input text"].str.lower(), d["Actual Verdict"].values
print("n =", len(d), "| accepted share =", round(y.mean(), 3))
# 1) TF-IDF + logistic regression, trained ONLY on these 256 docs, repeated 5-fold CV
accs, aucs = [], []
for seed in range(20):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    pipe_p = np.zeros(len(y))
    for tr, te in cv.split(X, y):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        m = LogisticRegression(C=1.0, max_iter=2000).fit(v.fit_transform(X.iloc[tr]), y[tr])
        pipe_p[te] = m.predict_proba(v.transform(X.iloc[te]))[:, 1]
    accs.append(accuracy_score(y, pipe_p > 0.5)); aucs.append(roc_auc_score(y, pipe_p))
print(f"TF-IDF+LR (trained on ~205 docs per fold): accuracy {np.mean(accs):.3f} (range {min(accs):.3f}-{max(accs):.3f}), AUROC {np.mean(aucs):.3f}")
# show the most outcome-predictive n-grams, fit on all 256 (descriptive only)
v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True); M = v.fit_transform(X)
lr = LogisticRegression(C=1.0, max_iter=2000).fit(M, y); f = np.array(v.get_feature_names_out()); w = lr.coef_[0]
print("top 'accepted' n-grams:", list(f[np.argsort(w)[-15:]][::-1]))
print("top 'rejected' n-grams:", list(f[np.argsort(w)[:15]]))
# 2) Evaluative-language rule: words judges use to praise or fault the decision under appeal. Fixed list, no training.
FAULT = [r"\berred\b", r"\berror\b", r"cannot be sustained", r"(?:not|number) sustainable", r"\bunsustainable\b", r"\bmisdirected\b",
         r"\bwrongly\b", r"\billegal\b", r"\bperverse\b", r"set aside", r"\bquash", r"\ballowed\b"]
UPHOLD = [r"no infirmity", r"rightly", r"correctly (?:held|found|decided)", r"no (?:merit|force|substance)", r"number (?:merit|force|substance)",
          r"no (?:ground|reason) to interfere", r"number (?:ground|reason) to interfere", r"\bdismissed\b", r"\bfail(?:s)?\b", r"\bupheld\b", r"cannot be faulted"]
def rule(t):
    a = sum(len(re.findall(p, t)) for p in FAULT); b = sum(len(re.findall(p, t)) for p in UPHOLD)
    return 1 if a > b else 0 if b > a else -1
r = X.map(rule); fired = r != -1
print(f"Evaluative-language rule fires on {fired.sum()}/256 ({fired.mean():.0%}); accuracy where it fires: {accuracy_score(y[fired], r[fired]):.3f}")
full = np.where(r == -1, 0, r)
print(f"  on all 256 (no cue -> 'rejected'): accuracy {accuracy_score(y, full):.3f}, macro-F1 {f1_score(y, full, average='macro'):.3f}, MCC {matthews_corrcoef(y, full):.3f}")
print("  (for reference, GPT-3.5 in Vats et al. on these 256: accuracy 0.566, macro-F1 0.565)")
# 3) Text corruption check ("no"/"not" -> "number", "co" -> "company")
e = set(pd.read_csv(f"{sys.argv[1]}/Judgment Prediction/LLM/Datasets/JPE.csv")["Case ID"])
bad = X.str.contains(r"cannumber|companyrt|numberice|knumber|anumberher|companysider|companytend|\bdo number\b|\bis number\b")
exp = d["Case ID"].isin(e)
print(f"Corrupted text: {bad[~exp].sum()}/{(~exp).sum()} corpus docs vs {bad[exp].sum()}/{exp.sum()} expert-annotated docs")
print("  word counts across all 256 inputs: 'number'", X.str.count(r"\bnumber\b").sum(), "| 'not'", X.str.count(r"\bnot\b").sum(),
      "| 'companyrt'", X.str.count(r"\bcompanyrt\b").sum(), "| 'court'", X.str.count(r"\bcourt\b").sum())
