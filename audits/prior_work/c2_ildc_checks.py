"""C2 (registration entry DL1): descriptive checks on the ILDC data as released in IL-TUR (config cjpe), parquet files given by the author.

  python -E audits/prior_work/c2_ildc_checks.py > audits/prior_work/c2_ildc_checks.out.txt
Reads backend/data_cache/prior_work_downloads/iltur/cjpe/{test,single_dev,multi_dev,expert}-00000-of-00001.parquet (data only; nothing is executed from them).
No training, no model call, no label made by a model. Text corruption markers and the outcome lexicon are copied from ildc_probe.py and vats2023_audit.py.
"""
import re
from pathlib import Path

import pyarrow.parquet as pq

B = Path(__file__).resolve().parents[2] / "backend" / "data_cache" / "prior_work_downloads" / "iltur" / "cjpe"
BAD = re.compile(r"cannumber|companyrt|numberice|knumber|anumberher|companysider|companytend|\bdo number\b|\bis number\b")
POS = [r"\bappeals? (?:is|are) (?:accordingly |therefore |hence )?allowed", r"\bpetitions? (?:is|are) (?:accordingly |therefore |hence )?allowed",
       r"\bwe allow (?:the|this|these)", r"\bset aside\b", r"\bquash(?:ed)?\b", r"\bappeals? (?:must|should) (?:be|therefore be) allowed", r"\bentitled to succeed\b", r"\bmust succeed\b"]
NEG = [r"\bappeals? (?:is|are) (?:accordingly |therefore |hence )?dismissed", r"\bpetitions? (?:is|are) (?:accordingly |therefore |hence )?dismissed",
       r"\bdismissed with costs\b", r"\b(?:must|should) (?:accordingly )?fail\b", r"\bno (?:merit|force|substance)\b", r"\bnumber (?:merit|force|substance)\b",
       r"\bdo (?:not|number) find any (?:merit|force|substance)", r"\bcannot be interfered with\b", r"\bwe dismiss\b", r"\bdevoid of merit\b"]


def cue(t: str) -> int:
    t = t.lower()
    last = t[-int(len(t) * 0.25):]
    a = sum(len(re.findall(r, last)) for r in POS)
    b = sum(len(re.findall(r, last)) for r in NEG)
    return 1 if a > b else (0 if b > a else -1)


def load(name):
    t = pq.read_table(B / f"{name}-00000-of-00001.parquet", columns=["id", "text", "label"])
    return t.column("text").to_pylist(), t.column("label").to_pylist()


print("# C2: ILDC (IL-TUR cjpe) descriptive checks; labels: 1 = accepted (assumed polarity)")
for name in ("test", "single_dev", "multi_dev", "expert"):
    X, y = load(name)
    n = len(X)
    low = [x.lower() for x in X]
    bad = sum(1 for x in low if BAD.search(x))
    num = sum(len(re.findall(r"\bnumber\b", x)) for x in low)
    nots = sum(len(re.findall(r"\bnot\b", x)) for x in low)
    comp = sum(len(re.findall(r"\bcompanyrt\b", x)) for x in low)
    court = sum(len(re.findall(r"\bcourt\b", x)) for x in low)
    fired = acc = 0
    for x, yy in zip(X, y):
        c = cue(x)
        if c != -1:
            fired += 1
            acc += int(c == yy)
    maj = max(sum(y), n - sum(y)) / n
    print(f"\n## {name}: n={n}; accepted share {sum(y) / n:.3f}; majority-class accuracy {maj:.3f}")
    print(f"   documents with a corruption marker: {bad} of {n} ({100 * bad / n:.1f}%)")
    print(f"   word counts: 'number' {num:,} vs 'not' {nots:,}; 'companyrt' {comp:,} vs 'court' {court:,}")
    print(f"   outcome stated in the last quarter by the fixed lexicon: {fired} of {n} ({100 * fired / n:.1f}%); rule accuracy where it fires {acc / max(fired, 1):.3f}")
