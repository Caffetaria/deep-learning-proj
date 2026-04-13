# Monte Carlo Render Denoising (PyTorch, BCR)

End-to-end PyTorch pipeline for denoising low-spp Monte Carlo renders on the BCR dataset from MSSPL:

- BCR source repo: [https://github.com/hqqxyy/msspl](https://github.com/hqqxyy/msspl)
- Target use-case: recover clean RGB from noisy renders using optional auxiliary buffers

This repository supports the full experiment suite requested in the project:

- **A. RGB-only U-Net**
- **B. RGB + albedo + normal U-Net**
- **C. Residual RGB + albedo + normal U-Net**
- **D. Per-spp evaluation on 1, 2, 4, 8 spp**
- **Optional ablation** to compare feature-guided vs RGB-only models

---

## 1) What this project implements

### Core requirements covered

- EXR/HDR image loading with fallback backends
- Scene-level train/val/test split (not patch-level split)
- Patch-based training (default `128x128`)
- Log-space RGB training (`log1p` for input/target, `expm1` during eval)
- Metrics: **PSNR, SSIM, MSE, MAE**
- Baselines: **noisy input, Gaussian, bilateral**, optional **OIDN**
- Tiled full-resolution inference for large images (1080p ready)
- Automatic side-by-side figure export during evaluation
- YAML-driven CLI for reproducible experiments

### Training defaults

- Optimizer: `AdamW`
- Learning rate: `1e-4`
- Weight decay: `1e-4`
- Batch size: `8`
- Patch size: `128`
- Epochs: `80`
- AMP: enabled by default
- Scheduler: warmup + cosine decay
- Best checkpoint criterion: validation PSNR

---

## 2) Repository structure

```text
.
├── configs/
│   ├── manifest_bcr.yaml
│   ├── train_rgb_unet.yaml
│   ├── train_rgb_aux_unet.yaml
│   ├── train_residual_rgb_aux_unet.yaml
│   ├── eval_main.yaml
│   └── eval_aux_ablation.yaml
├── src/denoiser_project/
│   ├── cli/            # CLI entrypoints: build-manifest, train, evaluate
│   ├── data/           # manifest parser, split utilities, datasets
│   ├── engine/         # training + evaluation engines
│   ├── evaluation/     # baseline denoisers (gaussian/bilateral/oidn)
│   ├── io/             # EXR/HDR image IO
│   ├── losses/         # loss factory
│   ├── metrics/        # PSNR/SSIM/MSE/MAE
│   ├── models/         # U-Net and residual U-Net
│   ├── utils/          # config/seed/tiled inference helpers
│   └── viz/            # side-by-side figure generation
├── pyproject.toml
└── README.md
```

---

## 3) Environment setup

### 3.1 Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

### 3.2 Optional dependencies

Install these for best HDR/EXR compatibility and stronger baselines:

```bash
pip install opencv-python OpenEXR
```

- `opencv-python`: better EXR/HDR IO and bilateral filtering
- `OpenEXR`: fallback EXR reader when OpenCV backend is unavailable

### 3.3 Optional OIDN baseline

Install Intel Open Image Denoise CLI separately and make sure `oidnDenoise` is on your `PATH`.
The evaluation code auto-detects it and only runs OIDN baseline when available.

---

## 4) Dataset assumptions and manifest building

The BCR dataset includes many scenes/models and multiple spp levels.  
Because local filename patterns can vary, this project uses a **manifest builder** with regex matchers.

### 4.1 Why manifest-first design

- Training/evaluation code reads from standardized manifest columns:
  - `scene`, `frame`, `spp`, `noisy`, `target`, `albedo`, `normal`
- You can adapt to local file naming by editing regex in one place (`configs/manifest_bcr.yaml`)
- No code changes needed when naming conventions differ

### 4.2 Configure manifest file

Edit:

- `configs/manifest_bcr.yaml`

Set:

- `dataset_root`: absolute path to your local BCR folder
- `matchers`: regex for `noisy`, `target`, `albedo`, `normal`
- `train_spp_values`: spp values included in manifest (and therefore training)

### 4.3 Build manifest + scene split

```bash
python -m denoiser_project.cli.main build-manifest --config configs/manifest_bcr.yaml
```

Outputs:

- `manifests/bcr_manifest.csv`
- `manifests/bcr_scene_split.json`

The split is **scene-based**:

- all frames/patches from one scene stay in exactly one split
- prevents train/val/test leakage

---

## 5) Training experiments (A/B/C)

### 5.1 Update dataset paths in training configs

Edit `dataset_root` in:

- `configs/train_rgb_unet.yaml`
- `configs/train_rgb_aux_unet.yaml`
- `configs/train_residual_rgb_aux_unet.yaml`

Each config also points to:

- `manifests/bcr_manifest.csv`
- `manifests/bcr_scene_split.json`

### 5.2 Run experiment A (RGB-only U-Net)

```bash
python -m denoiser_project.cli.main train --config configs/train_rgb_unet.yaml
```

### 5.3 Run experiment B (RGB + albedo + normal U-Net)

```bash
python -m denoiser_project.cli.main train --config configs/train_rgb_aux_unet.yaml
```

### 5.4 Run experiment C (Residual RGB + albedo + normal U-Net)

```bash
python -m denoiser_project.cli.main train --config configs/train_residual_rgb_aux_unet.yaml
```

### 5.5 Training outputs

Each run creates:

- `runs/<experiment_name>/checkpoints/best.pt`
- `runs/<experiment_name>/checkpoints/last.pt`
- `runs/<experiment_name>/train_history.csv`
- `runs/<experiment_name>/train_summary.json`

`best.pt` is selected by highest **validation PSNR**.

---

## 6) Evaluation and baselines (D + optional ablation)

### 6.1 Main evaluation (A/B/C + baselines + per-spp)

Edit checkpoint paths if needed in:

- `configs/eval_main.yaml`

Then run:

```bash
python -m denoiser_project.cli.main evaluate --config configs/eval_main.yaml
```

Default behavior:

- evaluates held-out test scenes from split JSON
- evaluates spp subset `[1, 2, 4, 8]`
- includes baselines:
  - `noisy`
  - `gaussian`
  - `bilateral`
  - `oidn` (only if installed and enabled)
- runs tiled inference to support large images

### 6.2 Optional feature ablation

```bash
python -m denoiser_project.cli.main evaluate --config configs/eval_aux_ablation.yaml
```

This compares RGB-only vs feature-guided models directly.

### 6.3 Evaluation outputs

In output directory from eval config:

- `metrics_all.csv`:
  - one row per image per method
- `metrics_summary.csv`:
  - mean metrics per method
- `metrics_by_spp.csv`:
  - mean metrics per method and spp
- `eval_summary.json`:
  - quick boolean checks (for example, model beats noisy baseline)
- `figures/*.png`:
  - side-by-side comparisons (`noisy`, baselines, models, `target`)

---

## 7) Config reference (important fields)

### Manifest config (`configs/manifest_bcr.yaml`)

- `dataset_root`: dataset location
- `extensions`: valid image extensions (EXR/HDR)
- `matchers`: regex extraction rules by role
- `train_spp_values`: spp values kept in manifest
- `output_manifest`: output CSV path
- `export_split`: output split JSON path
- `split.train_ratio`, `split.val_ratio`, `split.seed`

### Training configs (`configs/train_*.yaml`)

- `experiment.name`, `experiment.output_dir`
- `data.dataset_root`, `data.manifest_path`, `data.split_path`
- `data.use_aux_features`:
  - `false` for RGB-only
  - `true` for RGB+albedo+normal
- `data.log_space`: log-space RGB training
- `data.patch_size`, `data.samples_per_image`, `data.augment`
- `model.name`: `unet` or `residual_unet`
- `model.base_channels`, `model.depth`
- `train.epochs`, `train.batch_size`
- `train.lr`, `train.weight_decay`
- `train.warmup_epochs`, `train.amp`, `train.loss`
- `eval.tile_size`, `eval.tile_overlap`, `eval.metric_clamp`

### Evaluation config (`configs/eval_*.yaml`)

- `dataset_root`, `manifest_path`, `split_path`, `output_dir`
- `models[]`: model names + checkpoint files + aux/log-space flags
- `spp_values`: spp subset for reporting
- `include_oidn`: include OIDN baseline if installed
- `tile_size`, `tile_overlap`
- `metric_clamp`
- `num_figures`: max number of side-by-side figures to save

---

## 8) Practical runbook (from zero to results)

1. Create environment and install dependencies.
2. Set `dataset_root` in `configs/manifest_bcr.yaml`.
3. Adjust regex matchers in `configs/manifest_bcr.yaml` to local naming.
4. Build manifest + split.
5. Set `dataset_root` in the three training configs.
6. Train A, then B, then C.
7. Set checkpoint paths in `configs/eval_main.yaml`.
8. Run main evaluation.
9. Check:
   - `metrics_summary.csv`
   - `metrics_by_spp.csv`
   - figure outputs
10. Optionally run `configs/eval_aux_ablation.yaml`.

---

## 9) Acceptance-criteria mapping

- **Parser builds manifest**: `build-manifest` command + `manifests/bcr_manifest.csv`
- **Training runs end-to-end**: `train` command with `configs/train_*.yaml`
- **Evaluation runs on held-out scenes**: split-based evaluation in `evaluate`
- **Model beats noisy baseline**: compare PSNR/SSIM in `metrics_summary.csv` and `eval_summary.json`
- **Feature-guided beats RGB-only**: compare A vs B/C in summaries and by-spp tables
- **Outputs CSV + comparison figures**: `metrics_*.csv` + `figures/*.png`

---

## 10) Troubleshooting

### Manifest has zero rows

- Regex likely does not match your file naming.
- Test and simplify matcher patterns in `configs/manifest_bcr.yaml`.
- Verify expected roles: `noisy`, `target`, `albedo`, `normal`.

### Missing albedo/normal errors with aux model

- Ensure manifest has valid `albedo` and `normal` paths.
- For RGB-only experiment, set `data.use_aux_features: false`.

### OIDN baseline missing from results

- Confirm `oidnDenoise` is installed and in `PATH`.
- Ensure `include_oidn: true` in eval config.

### Out-of-memory during eval

- Reduce `tile_size` (for example `256 -> 192` or `128`).
- Keep overlap small but non-zero.

### HDR/EXR read failures

- Install `opencv-python` and/or `OpenEXR`.
- Verify file extension and data validity.

---

## 11) Command quick reference

```bash
# Build manifest + split
python -m denoiser_project.cli.main build-manifest --config configs/manifest_bcr.yaml

# Train A/B/C
python -m denoiser_project.cli.main train --config configs/train_rgb_unet.yaml
python -m denoiser_project.cli.main train --config configs/train_rgb_aux_unet.yaml
python -m denoiser_project.cli.main train --config configs/train_residual_rgb_aux_unet.yaml

# Evaluate (main suite)
python -m denoiser_project.cli.main evaluate --config configs/eval_main.yaml

# Evaluate (aux ablation)
python -m denoiser_project.cli.main evaluate --config configs/eval_aux_ablation.yaml
```

---

## 12) Reproducibility notes

- Seed control is enabled in training configs.
- Scene-level splitting is deterministic with configured split seed.
- Keep manifest/split files versioned for repeatable experiments.
- Record exact package versions (`pip freeze`) for publication-quality reproducibility.
