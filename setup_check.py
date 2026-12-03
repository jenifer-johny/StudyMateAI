#!/usr/bin/env python3
"""
setup_check.py — verifies your Python environment and imports.
Run with:  python setup_check.py
"""
import sys
import importlib

print(f"Python: {sys.version}")
print(f"Executable: {sys.executable}\n")

REQUIRED = [
    ("streamlit",              "streamlit"),
    ("langchain",              "langchain"),
    ("langchain_community",    "langchain-community"),
    ("transformers",           "transformers"),
    ("sentence_transformers",  "sentence-transformers"),
    ("faiss",                  "faiss-cpu"),
    ("fitz",                   "pymupdf"),
    ("pypdf",                  "pypdf"),
    ("torch",                  "torch"),
    ("numpy",                  "numpy"),
]

ok = True
for mod, pkg in REQUIRED:
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "?")
        print(f"  ✅ {pkg:<30} ({ver})")
    except ImportError:
        print(f"  ❌ {pkg:<30} NOT FOUND — run: pip install {pkg}")
        ok = False

print()
if ok:
    print("✅ All dependencies satisfied. Run:  streamlit run main.py")
else:
    print("⚠️  Missing packages. Install with:  pip install -r requirements.txt")
