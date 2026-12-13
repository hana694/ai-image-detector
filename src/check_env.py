"""Stop with an error if any installed package differs from its pin in requirements.txt.

Run from the repo root:  python -m src.check_env
Exit code 0 = every pin matches; 1 = at least one mismatch or missing package.
"""
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parent.parent / "requirements.txt"


def read_pins(path: Path = REQUIREMENTS) -> dict:
    """Return {package: pinned_version}; refuses any line that is not package==X.Y.Z."""
    pins = {}
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("--"):  # blank, comment, or pip option such as --extra-index-url
            continue
        if "==" not in line:
            raise SystemExit(f"requirements.txt: '{line}' is not pinned with ==")
        name, pinned = (s.strip() for s in line.split("==", 1))
        pins[name] = pinned
    return pins


def main() -> int:
    problems = []
    for name, pinned in read_pins().items():
        try:
            installed = version(name)
        except PackageNotFoundError:
            problems.append(f"{name}: not installed (pinned {pinned})")
            continue
        if installed.split("+")[0] != pinned.split("+")[0]:
            problems.append(f"{name}: installed {installed}, pinned {pinned}")
    if problems:
        print("ENVIRONMENT MISMATCH - restart the runtime and re-run the start cell:")
        for p in problems:
            print("  -", p)
        return 1
    print(f"check_env: all {len(read_pins())} pinned packages match requirements.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
