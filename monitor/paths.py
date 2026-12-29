"""Folder layout used by every step."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
RUNS = ROOT / "runs"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"


def ensure_dirs():
    for folder in (RAW, RUNS, FIGURES):
        folder.mkdir(parents=True, exist_ok=True)


def replace(tmp, final):
    """Move a finished file into place, so a crash never leaves half a file."""
    os.replace(tmp, final)
