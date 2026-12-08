"""Run the walkthrough notebook headless (no Jupyter needed) and report its self-check.

Executes the code cells in order in one namespace, with plots off-screen.
Env vars TRIPWIRE_PROCESSED / TRIPWIRE_ARTIFACTS / TRIPWIRE_RETRAIN are passed through.

Usage: python -m training.run_notebook
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

NOTEBOOK = "training/notebooks/01_walkthrough.ipynb"


def code_cells(path: Path) -> list[str]:
    nb = json.loads(Path(path).read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def run(path: Path, env: dict[str, str] | None = None) -> dict:
    os.environ.setdefault("MPLBACKEND", "Agg")
    old = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    ns: dict = {"__name__": "__notebook__", "display": print}
    try:
        for i, src in enumerate(code_cells(path)):
            try:
                exec(compile(src, f"<cell {i}>", "exec"), ns)
            except Exception as err:
                raise RuntimeError(f"notebook cell {i} failed: {err}") from err
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return ns


def main() -> None:
    ns = run(Path(NOTEBOOK))
    check = ns["CHECK"]
    print(f"\nnotebook self-check: {check['n_checked']} numbers compared with metrics.json, "
          f"all match: {check['all_match']}")
    sys.exit(0 if check["all_match"] else 1)


if __name__ == "__main__":
    main()
