import argparse
from dataclasses import dataclass
from pathlib import Path

from .fdtd import Grid
from .reference import run


@dataclass(frozen=True)
class ThickAbsorber(Grid):
    pml: int = 32
    pml_shift: float = .002


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=120000)
    parser.add_argument("--load", type=float)
    args = parser.parse_args()
    settings = ThickAbsorber(steps=args.steps, sample_mm=3.048 if args.load is not None else 0.,
                             sample_er=1. if args.load is None else args.load)
    run(settings, args.output, "y")
