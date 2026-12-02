"""Run the test suite against the lowest and the latest allowed dependency versions.

Usage: uv run scripts/test_versions.py [pytest args...]

Each run uses a throwaway environment (--isolated), so .venv and uv.lock are untouched.
"""

import os
import subprocess
import sys

# Keep the Python version in step with requires-python in pyproject.toml.
RUNS = {
    "lowest": ["--resolution", "lowest-direct", "--python", "3.11"],
    "latest": ["--upgrade"],
}


def main() -> int:
    uv = os.environ.get("UV", "uv")  # `uv run` sets UV to its own path
    failed = []
    for name, flags in RUNS.items():
        print(f"\n=== {name} versions ===", flush=True)
        cmd = [uv, "run", "--isolated", *flags, "pytest", *sys.argv[1:]]
        if subprocess.run(cmd, check=False).returncode != 0:
            failed.append(name)
    if failed:
        print(f"\nFailed with {', '.join(failed)} versions", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
