from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk
from torch.utils.data import Dataset

import utils


class TrainData(Dataset):
    def __init__(self, projection_path: Path | str, num_sample_ray: int) -> None:
        projection = sitk.GetArrayFromImage(sitk.ReadImage(str(projection_path)))
        self.projection = np.asarray(projection, dtype=np.float32)
        self.num_detectors, self.num_angles = self.projection.shape
        self.num_sample_ray = num_sample_ray
        self.angles = np.linspace(0.0, 180.0, self.num_angles, endpoint=False)
        self.rays = utils.grid_coordinates(self.num_detectors, self.num_detectors)

    def __len__(self) -> int:
        return self.num_angles

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        detector_indices = np.random.randint(0, self.num_detectors, size=self.num_sample_ray)
        sampled_rays = self.rays[detector_indices]
        sampled_projection = self.projection[detector_indices, index]
        return utils.rotate_rays(sampled_rays, float(self.angles[index])), sampled_projection


class TestData(Dataset):
    def __init__(self, height: int, width: int) -> None:
        self.coordinates = utils.grid_coordinates(height, width).reshape(-1, 2)

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> np.ndarray:
        del index
        return self.coordinates
