from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import train
import utils


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run JSover-INR on the preprocessed XCAT phantoms."
    )
    parser.add_argument(
        "--case",
        type=int,
        action="append",
        choices=(1, 2),
        help="Phantom case to run. Repeat the option to run both; default: both.",
    )
    parser.add_argument("--gpu", type=int, help="CUDA device index; default: value in YAML.")
    parser.add_argument(
        "--epochs",
        type=int,
        help="Override the number of epochs. Use 1 only for a smoke test.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory; default: release/JSover/outputs.",
    )
    return parser.parse_args()


def apply_overrides(config: dict, gpu: int | None, epochs: int | None) -> dict:
    updated = copy.deepcopy(config)
    if gpu is not None:
        updated["train"]["gpu"] = gpu
    if epochs is not None:
        if epochs < 1:
            raise ValueError("--epochs must be at least 1.")
        updated["train"]["epoch"] = epochs
        updated["train"]["save_epoch"] = epochs
        updated["train"]["lr_decay_epoch"] = epochs
    return updated


def main() -> None:
    args = parse_args()
    release_dir = Path(__file__).resolve().parent
    output_dir = args.output_dir
    if output_dir is not None and not output_dir.is_absolute():
        output_dir = (Path.cwd() / output_dir).resolve()

    summaries = []
    for case_id in args.case or (1, 2):
        config_path = release_dir / f"config{case_id}.yaml"
        config = apply_overrides(utils.load_config(config_path), args.gpu, args.epochs)
        summaries.append(train.train(config, config_path.parent, output_dir))

    summary_dir = output_dir or (release_dir / "outputs")
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
