"""Repo style rules that CI enforces."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LONG_DASHES = (chr(0x2014), chr(0x2013))  # em dash, en dash (built from code points so this file passes too)


def test_no_long_dashes_in_tracked_text_files():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    bad = []
    for name in files:
        path = ROOT / name
        if path.suffix in {".png", ".csv"} or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        bad += [f"{name}:{i}" for i, line in enumerate(text.splitlines(), 1) if any(d in line for d in LONG_DASHES)]
    assert not bad, bad


def test_no_unverifiable_pre_registration_claim():
    """The promotion criteria were fixed before the shadow runs, but public git history cannot show it."""
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    hits = [n for n in files if Path(ROOT / n).suffix in {".md", ".py"}
            and "pre-registered" in (ROOT / n).read_text(encoding="utf-8").lower()
            and n != "tests/test_style.py"]
    assert not hits, hits
