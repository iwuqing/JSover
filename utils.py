from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import io as scipy_io
import yaml


def load_config(path: Path | str) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve_path(base_dir: Path | str, value: Path | str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = Path(base_dir) / path
    return path.resolve()


def load_lac(
    data_dir: Path,
    energy_start: int,
    energy_end: int,
    material_names: list[str],
    material_densities: list[float],
) -> np.ndarray:
    if len(material_names) != len(material_densities):
        raise ValueError("Material names and densities must have the same length.")

    coefficients = []
    for name, density in zip(material_names, material_densities):
        path = data_dir / "mac" / f"{name}.mat"
        if not path.is_file():
            raise FileNotFoundError(f"Missing attenuation file: {path}")
        table = scipy_io.loadmat(path)[name]
        coefficients.append(table[energy_start - 1 : energy_end, 6] * density)
    return np.asarray(coefficients, dtype=np.float32)


def grid_coordinates(height: int, width: int) -> np.ndarray:
    x = np.linspace(-0.5, 0.5, height, endpoint=True, dtype=np.float32)
    y = np.linspace(-0.5, 0.5, width, endpoint=True, dtype=np.float32)
    x_grid, y_grid = np.meshgrid(x, y, indexing="ij")
    return np.stack((x_grid, y_grid), axis=-1)


def rotate_rays(coordinates: np.ndarray, angle_degrees: float) -> np.ndarray:
    shape = coordinates.shape
    angle = np.deg2rad(angle_degrees)
    rotation = np.asarray(
        ((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle))),
        dtype=np.float32,
    )
    return (coordinates.reshape(-1, 2) @ rotation.T).reshape(shape)
