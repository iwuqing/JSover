# JSover Minimal Reproduction Code

This directory provides the core 2D implementation of JSover together with the preprocessed data for the simulated XCAT phantoms A and B. The code is reorganized from the original `JSVoner` implementation while preserving the hash-encoded implicit neural representation (INR), SoftMax-based spectrum estimation, polychromatic forward model, and L1 data consistency loss described in the paper.

## Repository Structure

- `main.py`: Command-line entry point for training and reconstruction.
- `evaluate.py`: Evaluation of material RMSE, spectrum RMSE, and spectrum MAE.
- `train.py`: Joint optimization and reconstruction with JSover-INR.
- `dataset.py`: Projection-angle handling and ray sampling.
- `model.py`: SoftMax-based spectrum estimation module.
- `utils.py`: Configuration loading, coordinate operations, and material attenuation loading.
- `config1.yaml` and `config2.yaml`: Formal experiment configurations for phantoms A and B.
- `data/phantom_a` and `data/phantom_b`: Preprocessed projections, ground-truth material maps, reference spectra, ten basis spectra, and material attenuation data.
- `outputs`: Reconstructed material maps, estimated spectra, and run summaries.

## Environment

JSover requires a CUDA-enabled PyTorch installation and the Python bindings of tiny-cuda-nn. On the machine used for the revision experiments, the existing `hash` conda environment can be activated with:

```powershell
conda activate hash
```

Install the remaining Python dependencies with:

```powershell
python -m pip install -r requirements.txt
```

The tiny-cuda-nn Python bindings must be installed separately for the local CUDA toolkit and compiler environment. Verify the environment before running the code:

```powershell
python -c "import torch, tinycudann; print(torch.cuda.is_available())"
```

The command should print `True`.

## Smoke Test

Run one epoch on each phantom to verify the data, CUDA environment, and reconstruction pipeline:

```powershell
python main.py --case 1 --epochs 1
python main.py --case 2 --epochs 1
```

The one-epoch runs are intended only as smoke tests and do not reproduce the quantitative results reported in the paper.

## Formal Reproduction

Run phantom A:

```powershell
python main.py --case 1
```

Run phantom B:

```powershell
python main.py --case 2
```

Run both phantoms sequentially:

```powershell
python main.py
```

The formal configurations use 4,000 epochs, as specified in `config1.yaml` and `config2.yaml`. Use `--gpu` to select a CUDA device and `--output-dir` to specify a different output directory.

After reconstruction, calculate the quantitative metrics with:

```powershell
python evaluate.py
```

Use `--case 1` or `--case 2` to evaluate one phantom separately.

## Outputs

The following files are generated in `outputs`:

- `Vonerc_1_3_360.nii` and `Vonerc_2_3_360.nii`: Reconstructed volume-fraction maps of the four basis materials.
- `spec_1_3_360.nii` and `spec_2_3_360.nii`: Estimated X-ray spectra.
- `run_summary.json`: Case identifier, number of epochs, final loss, runtime, and output paths.
- `metrics.json`: Material RMSE, spectrum RMSE, and spectrum MAE.

## Data Availability

The included XCAT data support direct reproduction of the controlled simulation experiments in the paper. The real-world solution phantom and human-body phantom datasets are subject to data-use and sharing restrictions and are therefore not included in this release.
