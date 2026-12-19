"""Print requirements.txt with the exact versions installed on this machine.

Run it in the Python environment that produced the paper's results:
    python tools/pin_from_my_machine.py > requirements.txt
"""
from importlib.metadata import PackageNotFoundError, version

GROUPS = [
    ("", ["numpy", "scipy", "scikit-learn", "pandas", "pyarrow", "matplotlib", "PyYAML", "requests",
          "python-dotenv", "pydantic", "SQLAlchemy"]),
    ("# Supervised baselines (InLegalBERT fine-tuning)", ["torch", "transformers", "huggingface_hub"]),
    ("# Data download and text extraction (not needed to rebuild anything from this repository)",
     ["boto3", "botocore", "PyMuPDF", "pillow", "pytesseract", "spacy", "sarvamai"]),
]

print("# Python 3.11 or later. Versions taken from the machine that ran the analysis.")
print("# Figures and the checks in paper/reproduce.sh need only numpy and matplotlib.")
for header, names in GROUPS:
    if header:
        print(header)
    for name in names:
        try:
            print(f"{name}=={version(name)}")
        except PackageNotFoundError:
            print(f"# {name}: not installed on this machine")
