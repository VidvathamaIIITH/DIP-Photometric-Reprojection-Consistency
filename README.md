# Photometric Reprojection Consistency for Feed-forward 3D Reconstruction under Image Degradation

**Vidvathama R (2024122002), CS7.404 Digital Image Processing, IIIT Hyderabad**

Repository: **https://github.com/VidvathamaIIITH/DIP-Photometric-Reprojection-Consistency**

The project has two parts:
- **Part I (the proposal):** a controlled study of three feed-forward 3D reconstruction models (DUSt3R, MASt3R, VGGT) under five physically modelled image degradations. It asks whether a reference-free photometric reprojection score **P** can detect, explain and correct their geometric failures.
- **Part II (extension):** turns the findings into a classical image-processing front-end for robot navigation: **Sense → Assess → Restore → Reconstruct → Verify → Act**.

## Start here: the demo notebook

[`notebooks/project_demo.ipynb`](notebooks/project_demo.ipynb) shows every deliverable on real TUM RGB-D data. It is already executed, and it runs on a CPU in under a minute.

1. Degradations and their spectra.
2. The P score on ground-truth geometry (harness validation).
3. No-reference degradation detection and blind PSF estimation.
4. The restoration bank, including Wiener deconvolution.
5. All result tables and figures of the full study, computed from `results/`.

## Setup

```bash
git clone https://github.com/VidvathamaIIITH/DIP-Photometric-Reprojection-Consistency.git && cd DIP-Photometric-Reprojection-Consistency
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # install torch for your CUDA version first
source env.sh                              # sets PYTHONPATH; machine-specific settings go in env.local.sh
pip install jupyter && jupyter notebook notebooks/project_demo.ipynb      # or open it in VS Code
```

The notebook and every analysis step (`python run_all.py --from analysis`) need only the shipped `results/` and `sample_data/`. To re-run the models:

```bash
bash setup_third_party.sh --data           # model code at pinned commits, official checkpoints, TUM archives
export CUDA_VISIBLE_DEVICES=0              # one 16 GB GPU is enough
python run_all.py                          # data -> tests -> manifest -> calibrate -> validate -> clean -> degrade -> enhance
                                           # -> analysis -> figures -> visuals -> assess -> frontend -> frontend_analysis -> report
```

- Every step is resumable, and every model run appends one row to `results/raw/` or `results/raw_frontend/`.
- In total there are 47,280 model runs: 39,180 in Part I and 8,100 in Part II, about 7 GPU-hours on an RTX A4000.
- Two model groups can share one GPU with `run_stages.sh` / `run_frontend.sh`, setting `GPU=<id>`.

**Data:** six TUM RGB-D sequences (Sturm et al., IROS 2012, CC BY 4.0), downloaded into `$DIP_DATA/tgz` (default `data/tgz`). `sample_data/` holds one real pair for the notebook.

**Models** (official checkpoints, inference only):
- `facebook/VGGT-1B`, code `facebookresearch/vggt@a288dd0`.
- `naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt` and `naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric`, code `naver/mast3r@f5209af`. That commit pins DUSt3R `3cc8c88` and CroCo `d7de070`.

## Layout

| Path | What it is |
|---|---|
| `prc/config.py` | Every fixed setting (degradation ladders, thresholds, seeds, sequences). |
| `prc/tum.py` | TUM loading: timestamp association, GT pose interpolation (slerp), fr1 undistortion, depth hole filling (haze only). |
| `prc/manifest.py` | The frozen pair manifest `manifest/pairs.json`: 100 clean pairs plus the 60-pair degradation subset. |
| `prc/imaging.py` | sRGB/linear conversion, each model's exact resize and intrinsics, **SSIM** (NumPy and Torch), **bilinear sampling**. |
| `prc/consistency.py` | The symmetric reprojection score P (Eqs. 1–2): projection, bilinear warp, validity + occlusion + confidence mask, SSIM/L1 error. |
| `prc/geometry.py` | Focal fit, PnP-RANSAC, pose errors, pose AUC, depth metrics. |
| `prc/degrade.py` | Exposure, noise, motion blur, low light (Poisson–Gaussian), haze (atmospheric scattering with GT depth). |
| `prc/enhance.py` | CLAHE, non-local means (with a Donoho/Haar noise estimate), dark-channel-prior dehazing + **guided filter** (written here). |
| `prc/spectral.py` | Radial power spectrum, retained high-frequency energy ρ, retained contrast, clipped fraction. |
| `prc/models.py` | Two-view wrappers for the three models (in-memory inputs, identical to the repos' own preprocessing). |
| `prc/calibrate.py` | The per-model confidence threshold (the 20% quantile on clean pairs), fixed before any degraded run. |
| `prc/validate.py` | Harness validation (GT geometry + perturbed pose). |
| `prc/runner.py` | Experiment engine for the clean, degrade and enhance stages. |
| `prc/analysis.py` | Tables, bootstrap CIs, AUROC, Spearman, P-guided selection, advance-prediction verdicts. |
| `prc/diagnostics.py` | Post-hoc failure diagnostics (scene planarity, within-pair AUROC); labelled exploratory. |
| `prc/report_numbers.py` | Writes `report/generated/` (LaTeX macros and tables) from `results/`, so the report never retypes a number. |
| `prc/figures.py`, `prc/visuals.py` | Figures and the qualitative failure cases. |
| `tests/test_classical_ops.py` | SSIM vs scikit-image, bilinear vs scipy/OpenCV, AUROC vs Mann–Whitney, pose-AUC checks. |
| `report/` | Final report, slides and the lecture-to-project map (LaTeX sources; `build.sh` regenerates numbers and compiles). |
| `notebooks/` | Executed demo notebook on real data. |
| `sample_data/` | One TUM RGB-D pair (RGB, depth, intrinsics, ground-truth pose) for the notebook. |
| `results/`, `figures/` | All raw per-run results, tables, verdicts and figures of the study. |

## Decisions and deviations from the proposal

Each was made before the affected results were computed, and the report states it.

1. **Intrinsics for PnP and P: fitted focal, known principal point.**
   - The proposal used the known K for PnP.
   - On the clean pairs, each model's point map implies a focal length that differs from the calibrated one by a median of 4–8% per pair. Forcing the calibrated K made the median translation-direction error 21–27° while rotation stayed near 1°.
   - With a focal fitted in closed form to the model's own view-1 point map (no ground truth used), it is 4–6°.
   - The proposal's known-K PnP is still recorded (`*_knownK` columns) and reported.
2. **Per-model confidence threshold.**
   - VGGT's point confidence sits at its floor (1.0) on low-texture scenes, so one absolute threshold removes all its pixels.
   - Each model's threshold is the 20% quantile of its confidence over the 100 clean pairs: DUSt3R 1.77, MASt3R 1.60, VGGT 1.00002.
3. **Baselines by frame gap, set per sequence.**
   - The sequences move at very different speeds, so one global gap gives 1–3 cm baselines on slow sequences, where translation direction is undefined, and over 40° on fr1.
   - Gaps are chosen per sequence from its median camera speed, targeting about 8, 16 and 32 cm of camera motion.
   - Every pair also needs at least 5 cm translation and at least 50% GT overlap.
4. **Secondary failure definition.**
   - Failures with rotation error > 10° (the proposal's definition) turned out rare, so max(rotation, translation-direction) error > 20° is also reported.
   - It was fixed before the full results.
5. **Exposure direction.** It is drawn per (pair, seed): over-exposure with clipping, or under-exposure with 8-bit quantisation. Both views of a pair share it.
6. **Asymmetric case.** View 2 is the degraded view, and view 1 (the reference frame) stays clean.
7. **Enhancement and selection.**
   - Enhancement is applied to both inputs, because a deployed system cannot know which view is degraded.
   - The P-guided rule compares the raw and enhanced geometries by P computed on the same raw degraded images, which are all a robot has.

## Validation (committed outcome 2)

- **SSIM:** matches `skimage.metrics.structural_similarity` exactly (max abs difference 0).
- **Bilinear sampling:** matches exact bilinear interpolation to 1e-16.
- **Harness:** with ground-truth depth and pose, P is minimal for 98 of 100 pairs. Mean P rises strictly with a rotation perturbation of 0°, 1°, 2°, 5° and 10° (0.093 → 0.114 → 0.123 → 0.134 → 0.171).

See `results/validation_ops.json` and `results/validation_harness.json`.

## Results (final, 39,180 runs)

Outputs: `report/report.pdf` (25 pages, Parts I and II), `report/slides.pdf` (16 slides, Part I), `report/slides_notes.pdf` (with speaker notes). The PDFs are built by `report/build.sh` and are submitted separately, not tracked.

- **Clean, 100 pairs:** pose AUC@10 is DUSt3R 0.434, MASt3R 0.474, VGGT 0.387 (VGGT camera head 0.471). Depth AbsRel is 0.045–0.051.
- **Worst degradation: motion blur at 35 px.** AUC@10 drops from 0.48/0.50/0.42 to 0.16/0.20/0.20. Dense haze is next.
- **VGGT and sensor noise:** VGGT is unaffected by noise and low light when both views are degraded. A noisy or dark view next to a clean one does hurt it.
- **Failure detection:** pooled over scenes, deployable P (AUROC 0.64/0.74/0.60) is no better than confidence (0.87/0.74/0.76).
- **Post-hoc diagnostics:**
  - Rotation failures are concentrated in near-planar scenes, where a wrong PnP pose still warps the plane consistently.
  - Within a pair, oracle P separates failures (AUROC 0.82/0.83/0.97).
- **Enhancement:**
  - Dehazing helps. Non-local means hurts DUSt3R and MASt3R.
  - P-guided selection beats always-enhancing for every model: +0.033 and +0.026 (CIs exclude 0), and +0.002 for VGGT.
  - It does not beat the better fixed policy.

| Advance prediction | Outcome |
|---|---|
| (i) Exposure clipping hurts all models | holds |
| (ii) Confidence stays high under haze and low light | does not hold |
| (ii) Oracle P rises | holds |
| (ii) P has higher AUROC than confidence | does not hold (only MASt3R) |
| (iii) ρ predicts failure only under blur and noise | does not hold |
| (iv) P-guided selection beats always-enhance | holds (significant for DUSt3R and MASt3R) |

Exact numbers: `results/predictions.json`, `results/tables/`, `results/diagnostics.json`.

## Part II: a DIP perception front-end for navigation (extension)

The pipeline has six stages: **Sense → Assess → Restore → Reconstruct → Verify → Act**. The deck and the report contain a table mapping each lecture topic of the course to a stage.

| Stage | Module | What it does |
|---|---|---|
| Assess | `prc/nriqa.py`, `prc/psf_estimate.py` | No-reference degradation type and severity (23 image statistics, numpy random forest); blind motion PSF from the cepstrum |
| Restore | `prc/restore.py` | Wiener deconvolution (known or estimated PSF), unsharp mask, Gaussian FD low-pass, median, bilateral, auto gamma, bilateral+gamma, homomorphic, histogram equalisation, contrast stretch (plus the Part-I CLAHE, NLM and DCP) |
| Reconstruct, Verify, Act | `prc/frontend.py` | All three models on raw and restored inputs (60 pairs, both views, severities 2 and 4); pose, depth, P on the raw images, and a **virtual laser scan** with the unsafe-range rate |
| Analysis | `prc/frontend_analysis.py`, `prc/frontend_numbers.py`, `prc/frontend_figs.py` | Restoration bank, PSNR vs. pose utility, fixed / P-guided / detector-routed / oracle selection, risk–coverage gate |

Run it with `python run_all.py --from assess`, or start one model group with `GPU=0 ./run_frontend.sh mast3r,dust3r`. The study has 8,100 runs (2,700 per model).

**Key results** (`results/frontend.json`, `results/tables/T8–T11`):
- **Detector:** type accuracy 99.9% (pair-disjoint) and 96.6% on held-out sequences. Blind PSF: median angle error 0.2–1.6°, length error under 0.6 px. 45 ms per frame.
- **Restoration bank:** only 10 of 30 model × degradation × severity cells have a restoration with a significant pose gain. Examples:
  - Blind-PSF Wiener at 35 px blur: MASt3R +0.15 AUC@10, while VGGT gets −0.07.
  - Bilateral + gamma in low light: MASt3R +0.12.
  - Histogram equalisation in haze: VGGT +0.09.
- **Image quality vs pose:** PSNR gain does not predict pose gain (Spearman +0.12). 48% of restorations raise PSNR but lower pose accuracy.
- **Gate:** confidence is the best (lowest-AURC) gate. For DUSt3R and VGGT, the 5% of frames with the lowest P are disproportionately failures (29% and 21%, against base rates of 10–11%), because they are textureless walls.

**Outputs:** the final deck is `report/deck.tex` → `deck.pdf` (28 slides), with notes in `deck_notes.pdf`. The report is `report/report.tex` → `report.pdf` (Part I + Part II).
