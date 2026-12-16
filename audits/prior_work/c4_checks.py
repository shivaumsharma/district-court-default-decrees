"""C4 step 2 (DL1; descriptive checks of released test files; no training, no model call, no label by a model).

  python -I audits/prior_work/c4_checks.py > audits/prior_work/c4_checks.out.txt

For each downloaded test file: size, majority-class share (label 1 = accepted in the Nigam-group files; the polarity is assumed from the papers),
and the share of inputs whose LAST QUARTER states the outcome by the same fixed lexicon used for the Vats re-analysis (vats2023_audit.py; no training),
with the rule's accuracy on those inputs. The lexicon is copied verbatim from vats2023_audit.py.
"""
import csv
import re
import sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)
B = Path(__file__).resolve().parents[2] / "backend" / "data_cache" / "prior_work_downloads"

POS = [r"\bappeals? (?:is|are) (?:accordingly |therefore |hence )?allowed", r"\bpetitions? (?:is|are) (?:accordingly |therefore |hence )?allowed",
       r"\bwe allow (?:the|this|these)", r"\bset aside\b", r"\bquash(?:ed)?\b", r"\bappeals? (?:must|should) (?:be|therefore be) allowed", r"\bentitled to succeed\b", r"\bmust succeed\b"]
NEG = [r"\bappeals? (?:is|are) (?:accordingly |therefore |hence )?dismissed", r"\bpetitions? (?:is|are) (?:accordingly |therefore |hence )?dismissed",
       r"\bdismissed with costs\b", r"\b(?:must|should) (?:accordingly )?fail\b", r"\bno (?:merit|force|substance)\b", r"\bnumber (?:merit|force|substance)\b",
       r"\bdo (?:not|number) find any (?:merit|force|substance)", r"\bcannot be interfered with\b", r"\bwe dismiss\b", r"\bdevoid of merit\b"]


def cue(t: str, tail: float = 0.25) -> int:
    t = t.lower()
    last = t[-int(len(t) * tail):] if tail < 1 else t
    a = sum(len(re.findall(r, last)) for r in POS)
    b = sum(len(re.findall(r, last)) for r in NEG)
    return 1 if a > b else (0 if b > a else -1)


def load(path: Path):
    return list(csv.DictReader(path.open(encoding="utf-8", errors="replace", newline="")))


def report(name: str, rows, label_col: str, text_cols: list[str]) -> None:
    y = [int(float(r[label_col])) for r in rows]
    n = len(y)
    maj = max(sum(y), n - sum(y)) / n
    print(f"\n## {name}: n={n}; label 1 share {sum(y) / n:.4f}; majority-class accuracy {maj:.4f} (always-{'accept' if sum(y) >= n - sum(y) else 'reject'})")
    for col, tail in text_cols:
        fired, correct = 0, 0
        empty = 0
        for r, yy in zip(rows, y):
            t = r[col] or ""
            if not t.strip():
                empty += 1
                continue
            c = cue(t, tail)
            if c != -1:
                fired += 1
                correct += int(c == yy)
        label = f"last quarter of {col!r}" if tail < 1 else f"all of {col!r}"
        print(f"   {label}: empty inputs {empty}; outcome stated by the rule on {fired} ({100 * fired / n:.1f}% of rows); rule accuracy where it fires {correct / max(fired, 1):.3f} (assumes label 1 = accepted)")


report("PredEx test (Nigam 2024; HF L-NLProc/PredEx test.csv)", load(B / "predex" / "test.csv"), "Label", [("Input", 0.25), ("Input", 1.0)])
report("TathyaNyaya NyayaFacts test (expert-marked facts)", load(B / "nyayafacts" / "test.csv"), "label", [("text", 0.25), ("text", 1.0)])
report("TathyaNyaya NyayaScrape test (automatic segments)", load(B / "nyayascrape" / "scra_test.csv"), "label", [("text", 0.25), ("facts", 1.0)])
