"""Launch one study. The original CLI defaults to the weight-generation study."""

import argparse
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDIES = ("main_replication", "weight_generation", "derivative_audit")


def run(out, profile, workers, study="weight_generation"):
    if study not in STUDIES:
        raise ValueError("Unknown experiment: " + study)
    module = import_module("experiments." + study + ".run")
    module.run(Path(out).resolve(), profile, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, default="weight_generation")
    parser.add_argument("--profile", choices=("smoke", "formal"), default="formal")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = ROOT / "results"
    if args.study != "weight_generation":
        output = output / args.study
    run(args.output_dir or output / args.profile, args.profile, args.workers, args.study)
