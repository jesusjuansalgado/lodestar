"""Where the catalogues live.

Override with the LODESTAR_DATA environment variable; defaults to ``data/``
at the repository root so a fresh clone works without configuration.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("LODESTAR_DATA", ROOT / "data"))
FIGURES = Path(os.environ.get("LODESTAR_FIGURES", ROOT / "figures"))


def data(name: str) -> str:
    """Absolute path to a catalogue file, as a string for astropy.Table.read."""
    return str(DATA / name)


def figure(name: str) -> str:
    FIGURES.mkdir(parents=True, exist_ok=True)
    return str(FIGURES / name)
