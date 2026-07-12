from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
import SimpleITK as sitk
import torch
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import TestData, TrainData
from model import SpectrumEstimator
import utils


def _load_spectrum_library(data_dir: Path, device: torch.device) -> torch.Tensor:
    paths = sorted((data_dir / "spec_lib").glob("*.nii"), key=lambda path: path.name)
    if not paths:
        raise FileNotFoundError(f"No basis spectra found in {data_dir / 'spec_lib'}")
    spectra = [sitk.GetArrayFromImage(sitk.ReadImage(str(path))).reshape(-1) for path in paths]
    return torch.as_tensor(np.asarray(spectra), dtype=torch.float32, device=device)


def _reconstruct(
    network: torch.nn.Module,
    spectrum_model: SpectrumEstimator,
    test_loader: DataLoader,
    device: torch.device,
    num_detectors: int,
    height: int,
    width: int,
    num_materials: int,
) -> tuple[np.ndarray, np.ndarray]:
    crop_x = int((num_detectors - height) / 2)
    crop_y = int(1 + (num_detectors - width) / 2)
    with torch.no_grad():
        coordinates = next(iter(test_loader)).to(device).float().view(-1, 2)
        fractions = torch.softmax(network(coordinates), dim=-1)
        fractions = fractions.view(num_detectors, num_detectors, num_materials)
        fractions = fractions[crop_x : crop_x + height, crop_y : crop_y + width]
        material_maps = np.rot90(fractions.float().cpu().numpy()).transpose(2, 0, 1).copy()
        spectrum = spectrum_model().float().cpu().numpy().reshape(-1, 1)
    return material_maps, spectrum


def train(
    config: dict[str, Any],
    config_dir: Path,
    output_dir_override: Path | None = None,
) -> dict[str, Any]:
    try:
        import tinycudann as tcnn
    except ImportError as exc:
        raise RuntimeError("tiny-cuda-nn is required to run the hash-encoded INR.") from exc

    file_config = config["file"]
    train_config = config["train"]
    case_id = int(file_config["case_id"])
    spectrum_id = int(file_config["spec_id"])
    data_dir = utils.resolve_path(config_dir, file_config["in_dir"])
    output_dir = output_dir_override or utils.resolve_path(config_dir, file_config["out_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    projection_path = data_dir / f"proj{case_id}_{spectrum_id}.nii"
    if not projection_path.is_file():
        raise FileNotFoundError(f"Missing projection: {projection_path}")
    num_detectors, num_angles = sitk.GetArrayFromImage(sitk.ReadImage(str(projection_path))).shape
    expected_angles = int(file_config["num_angle"])
    if num_angles != expected_angles:
        raise ValueError(f"Expected {expected_angles} views, found {num_angles} in {projection_path}")

    if not torch.cuda.is_available():
        raise RuntimeError("JSover-INR requires a CUDA-capable GPU and tiny-cuda-nn.")
    gpu = int(train_config["gpu"])
    device = torch.device(f"cuda:{gpu}")

    attenuation = utils.load_lac(
        data_dir=data_dir,
        energy_start=int(file_config["e_1"]),
        energy_end=int(file_config["e_n"]),
        material_names=list(file_config["base_name_list"]),
        material_densities=list(file_config["base_density_list"]),
    )
    num_materials = attenuation.shape[0]
    attenuation_tensor = torch.as_tensor(attenuation, device=device).view(1, 1, num_materials, -1)

    num_sample_ray = int(train_config["num_sample_ray"])
    train_loader = DataLoader(
        TrainData(projection_path, num_sample_ray),
        batch_size=int(train_config["batch_size"]),
        shuffle=True,
    )
    test_loader = DataLoader(TestData(num_detectors, num_detectors), batch_size=1, shuffle=False)

    spectrum_model = SpectrumEstimator(_load_spectrum_library(data_dir, device)).to(device)
    network = tcnn.NetworkWithInputEncoding(
        n_input_dims=2,
        n_output_dims=num_materials,
        encoding_config=config["encoding"],
        network_config=config["mlp"],
    ).to(device)

    learning_rate = float(train_config["lr"])
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    spectrum_optimizer = torch.optim.Adam(spectrum_model.parameters(), lr=learning_rate * 10.0)
    scheduler = lr_scheduler.StepLR(
        optimizer,
        step_size=int(train_config["lr_decay_epoch"]),
        gamma=float(train_config["lr_decay_rate"]),
    )
    spectrum_scheduler = lr_scheduler.StepLR(
        spectrum_optimizer,
        step_size=int(train_config["lr_decay_epoch"]),
        gamma=float(train_config["lr_decay_rate"]),
    )
    data_loss = torch.nn.L1Loss().to(device)

    epochs = int(train_config["epoch"])
    save_epoch = int(train_config["save_epoch"])
    voxel_size = float(file_config["vol_size"])
    material_path = output_dir / f"Vonerc_{case_id}_{spectrum_id}_{num_angles}.nii"
    spectrum_path = output_dir / f"spec_{case_id}_{spectrum_id}_{num_angles}.nii"
    start = time.perf_counter()
    final_loss = float("nan")

    progress = tqdm(range(1, epochs + 1), desc=f"Phantom {case_id}")
    for epoch in progress:
        network.train()
        epoch_loss = 0.0
        for rays, measured_projection in train_loader:
            rays = rays.to(device).float().view(-1, 2)
            measured_projection = measured_projection.to(device).float()

            material_fractions = torch.softmax(network(rays).float(), dim=-1)
            line_integrals = torch.sum(
                material_fractions.view(-1, num_sample_ray, num_detectors, num_materials, 1),
                dim=2,
            )
            polychromatic_lac = torch.sum(line_integrals * attenuation_tensor, dim=2)
            transmitted = torch.exp(-voxel_size * polychromatic_lac)
            normalized_intensity = torch.sum(
                transmitted * spectrum_model().view(1, 1, -1),
                dim=-1,
            )
            predicted_projection = -torch.log(torch.clamp(normalized_intensity, min=1e-10))
            loss = data_loss(predicted_projection, measured_projection)

            optimizer.zero_grad()
            spectrum_optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            spectrum_optimizer.step()
            epoch_loss += float(loss.item())

        scheduler.step()
        spectrum_scheduler.step()
        final_loss = epoch_loss / len(train_loader)
        progress.set_postfix(loss=f"{final_loss:.6f}")

        if epoch % save_epoch == 0 or epoch == epochs:
            material_maps, spectrum = _reconstruct(
                network,
                spectrum_model,
                test_loader,
                device,
                num_detectors,
                int(file_config["h"]),
                int(file_config["w"]),
                num_materials,
            )
            sitk.WriteImage(sitk.GetImageFromArray(material_maps), str(material_path))
            sitk.WriteImage(sitk.GetImageFromArray(spectrum), str(spectrum_path))

    return {
        "case_id": case_id,
        "epochs": epochs,
        "final_loss": final_loss,
        "runtime_seconds": time.perf_counter() - start,
        "material_path": str(material_path),
        "spectrum_path": str(spectrum_path),
    }
