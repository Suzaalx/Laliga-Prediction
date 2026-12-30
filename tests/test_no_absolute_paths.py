"""No machine-specific absolute paths in tracked source files."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SUFFIXES = {".py", ".ts", ".tsx", ".js", ".yml", ".yaml", ".toml", ".sh", ".cfg", ".ini"}
PATTERN = re.compile(r"/(Users|home)/[A-Za-z0-9_.-]+/")


def test_no_home_directory_paths():
    files = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    offenders = []
    for f in files:
        p = ROOT / f
        if p.suffix not in SOURCE_SUFFIXES or "node_modules" in p.parts or not p.exists():
            continue
        for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            if PATTERN.search(line) and Path(f).name != "test_no_absolute_paths.py":
                offenders.append(f"{f}:{i}")
    assert not offenders, offenders
