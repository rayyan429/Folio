"""Runs the full pipeline on one test case folder and prints the folders it proposes.

Run it:  python -m tests.run_case tests/cases/02_ac_circuits_complex
         python -m tests.run_case            (runs every case folder that has files in it)
"""
import json
import sys
import time
from pathlib import Path

from folio.pipeline import analyze

CASES = Path(__file__).parent / "cases"


def run(folder: Path):
    files = [(p, p.name) for p in sorted(folder.iterdir()) if p.is_file()]
    expected = {c["id"]: c["expected"] for c in json.loads((Path(__file__).parent / "cases.json").read_text())}
    print(f"\n=== {folder.name} ({len(files)} files)")
    if folder.name in expected:
        print(f"Expected: {expected[folder.name]}")
    start = time.time()
    result = analyze(files)
    for f in result["folders"]:
        print(f"  {f['name']}: {', '.join(f['files'])}")
    for u in result["unsorted"]:
        print(f"  Unsorted: {u['file']} ({u['reason']})")
    for w in result["warnings"]:
        print(f"  Warning: {w}")
    print(f"  {time.time() - start:.1f}s")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        folders = [Path(sys.argv[1])]
    else:
        folders = [d for d in sorted(CASES.iterdir()) if d.is_dir() and any(d.iterdir())] if CASES.exists() else []
        if not folders:
            print(f"No test files found. Put them in {CASES}/<case id>/ (see tests/READ_TESTS.md).")
    for folder in folders:
        run(folder)
