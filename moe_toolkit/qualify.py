"""Run the project's release checks without suppressing diagnostics."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from moe_toolkit.storage import write_json


def main() -> None:
    """Run checks and save their full results to a new directory."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    checks = {
        "tests": ["pytest", "-q", "-W", "error"],
        "ruff": ["ruff", "check", "moe_toolkit", "tests"],
        "mypy": ["mypy", "moe_toolkit", "--strict"],
        "pyright": [
            "pyright",
            "--warnings",
            "--pythonpath",
            sys.executable,
            "moe_toolkit",
        ],
        "wemake": ["flake8", "moe_toolkit"],
    }
    results: dict[str, int] = {}
    for name, command in checks.items():
        completed = subprocess.run(
            [sys.executable, "-m", *command],
            capture_output=True,
            text=True,
            check=False,
        )
        (output / f"{name}.txt").write_text(
            completed.stdout + completed.stderr, encoding="utf-8"
        )
        results[name] = completed.returncode
    write_json(output / "results.json", results)
    if any(results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
