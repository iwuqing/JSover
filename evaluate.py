from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

import utils


def load_array(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.float32)


def evaluate_case(case_id: int, release_dir: Path, output_dir: Path) -> dict:
    config_path = release_dir / f"config{case_id}.yaml"
    config = utils.load_config(config_path)
    file_config = config["file"]
    spectrum_id = int(file_config["spec_id"])
    num_angles = int(file_config["num_angle"])
    data_dir = utils.resolve_path(config_path.parent, file_config["in_dir"])

    material_gt = load_array(data_dir / f"vol_gt{case_id}.nii")
    material_pred = load_array(output_dir / f"Vonerc_{case_id}_{spectrum_id}_{num_angles}.nii")
    if material_pred.shape != material_gt.shape:
        raise ValueError(f"Material shape mismatch: {material_pred.shape} vs {material_gt.shape}")
    per_material_rmse = np.sqrt(np.mean((material_pred - material_gt) ** 2, axis=(1, 2)))

    spectrum_gt = load_array(data_dir / "spec" / f"spec{spectrum_id}.nii").reshape(-1)
    spectrum_pred = load_array(output_dir / f"spec_{case_id}_{spectrum_id}_{num_angles}.nii").reshape(-1)
    if spectrum_pred.shape != spectrum_gt.shape:
        raise ValueError(f"Spectrum shape mismatch: {spectrum_pred.shape} vs {spectrum_gt.shape}")

    return {
        "case_id": case_id,
        "material_rmse": float(np.mean(per_material_rmse)),
        "material_rmse_per_channel": per_material_rmse.tolist(),
        "spectrum_rmse": float(np.sqrt(np.mean((spectrum_pred - spectrum_gt) ** 2))),
        "spectrum_mae": float(np.mean(np.abs(spectrum_pred - spectrum_gt))),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate JSover material and spectrum recovery.")
    parser.add_argument("--case", type=int, action="append", choices=(1, 2))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    release_dir = Path(__file__).resolve().parent
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = (Path.cwd() / output_dir).resolve()
    results = [evaluate_case(case_id, release_dir, output_dir) for case_id in args.case or (1, 2)]
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
