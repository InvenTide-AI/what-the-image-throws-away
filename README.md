# What the image throws away

Code and results for the article *"What the image throws away: raw scanner data hold diagnostic information that clinical images lose"* by Ayan Chatterjee (Indian Institute of Technology Bhubaneswar) and Amitava Mukherjee (BITS Pilani, Dubai Campus).

Medical-imaging AI is trained on images that were made for human eyes. A scanner measures far more than it shows. MRI, for example, records complex multi-coil k-space, then combines the coils, drops the phase and rounds the result to a fixed number of bits. This repository tests **when an AI model that reads the raw data can diagnose what an image-based model cannot, and why**. A raw-data model can win for only three reasons:

| | Mechanism | Example in this study |
|---|---|---|
| **M1** | The pipeline discards information the task needs | Microbleed vs calcification: identical in magnitude, opposite in phase |
| **M2** | Undersampling forces a reconstruction that loses information | Joint reconstruction + classification from raw k-space beats reconstruct-then-classify at R = 4 |
| **M3** | Representations with the same information are not equally learnable | Naive k-space and multi-coil networks fail to learn; fixed physics front ends fix this |

Disease signal comes from **lesions with known physics inserted into real raw multi-coil k-space**: masses, microbleed-like susceptibility lesions, and microbleed versus calcification. The k-space is from M4Raw (0.3 T) and Calgary–Campinas (3 T). Matched classifiers are trained on every rung of the pipeline from raw k-space to a DICOM-like image, under undersampling, added noise and motion. Model observers measure how much task information each rung holds. Physics simulations of photon-counting CT and ultrasound RF data test whether the same pattern holds in other modalities.

## Repository layout

```
code/kspacebench/   core library
  fft.py masks.py degrade.py coils.py   Fourier transforms, sampling masks, noise/motion, coil sensitivities
  lesions.py                            lesion physics (mass; susceptibility dipole, gamma*B0*TE*dchi; per-coil insertion)
  data.py                               slice stores, deterministic task datasets, input rendering for every arm
  models.py recon.py                    input pipelines ("arms"), ResNet-18 backbone, E2E-VarNet wrappers
  train.py                              train/evaluate one cell -> metrics.json, per-sample predictions
  stats.py observers.py                 paired DeLong, subject-cluster bootstrap, BH; ideal and CH observers
code/scripts/       data preparation, grid definitions, analysis, figures, CT/ultrasound simulations
code/slurm/         SLURM templates (one cell, or an array over a cells file)
code/tests/         physics and observer checks on a numerical phantom
splits/             subject-level train/val/test splits (seed 2026)
results/            calibration, analysis tables, observer and simulation outputs; runs.tar.gz holds every run's
                    config, metrics, training history and per-sample validation/test predictions
```

## Input pipelines (arms)

| Arm | Input |
|---|---|
| `I-dicom` | Fermi-apodised RSS magnitude, 12-bit quantised (DICOM-like) |
| `I-mag` | floating-point RSS magnitude |
| `I-cplx` | coil-combined complex image (sensitivities from the calibration lines) |
| `I-mcpn` | multi-coil complex images, each demodulated by its own low-pass phase |
| `K-hybridpn` | raw k-space → learnable transform (initialised to the inverse DFT) → in-network phase normalisation |
| `K-phys` | raw k-space → fixed physics front end (inverse FFT, coil combination, SWI-style high-pass phase) |
| `R-varnet` / `J-joint` | E2E-VarNet magnitude reconstruction, frozen / fine-tuned on the diagnostic loss |
| `R-phys` / `J-phys` | the same VarNet with phase kept (coil images + VarNet sensitivities) → physics front end |
| `F-dicom` | DICOM-like image → pretrained DINOv2 ViT-B/14 foundation model, fine-tuned (state-of-the-art image control) |
| `F-varnet` | frozen VarNet magnitude reconstruction → the same foundation model |
| `J-fm` | as `F-varnet`, with the VarNet fine-tuned jointly with the foundation model from raw k-space |
| `I-mc`, `K-cnn`, `K-hybrid`, `K-line` | naive variants for the learnability panel |

All arms except `F-*` and `J-fm` end in the same ResNet-18 (no stem max-pool, global max pooling). The `F-*` and `J-fm` arms need the official DINOv2 ViT-B/14 weights (Apache-2.0) at `models/pretrained/dinov2_vitb14_pretrain.pth`, from `https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth`; they are loaded into `timm`'s `vit_base_patch14_dinov2.lvd142m` (set `HF_HUB_OFFLINE=1`). Every random draw (lesion, noise, mask) is keyed to (seed, epoch, slice), so all arms see identical samples and identical test sets.

## Reproducing

**Environment.** `conda env create -f environment.yml && conda activate rawdx`. Run every Python command through `./kpy`, which puts `code/` on the path.

**Data.** Only datasets whose licences allow commercial research are used:
- **M4Raw:** Zenodo [10.5281/zenodo.8056074](https://doi.org/10.5281/zenodo.8056074), CC BY 4.0. Use the T1 and GRE multi-coil HDF5 files.
- **Calgary–Campinas multi-coil raw brain data:** CC BY-ND 4.0, from the [CONP portal](https://portal.conp.ca/dataset?id=projects/calgary-campinas).

Because the CC BY-ND licence forbids redistributing derivatives, no data or derived stores are included. Rebuild them as follows:

```bash
./kpy code/scripts/prep_m4raw.py data/stores/m4raw_T1  T1  <M4Raw T1 dirs>
./kpy code/scripts/prep_m4raw.py data/stores/m4raw_GRE GRE <M4Raw GRE dirs>
./kpy code/scripts/prep_cc359.py data/stores/cc359_gre <Calgary-Campinas 12-channel HDF5 dir>
for s in m4raw_T1 m4raw_GRE cc359_gre; do ./kpy code/scripts/refine_tissue.py data/stores/$s; done
```

**Reconstruction networks** (one per dataset and acceleration):

```bash
./kpy code/scripts/train_varnet.py --store data/stores/cc359_gre --split splits/cc359_gre.json --accel 4 --out models/varnet/cc359_gre_R4.pt
```

**Benchmark grids.** `make_cells.py` writes one line of training arguments per cell; the trainer skips finished cells, so a grid can be resubmitted safely.

```bash
./kpy code/scripts/make_cells.py main_v1  logs/main_v1_cells.txt    # 960 cells: 5 tasks x 10 scenarios x 7 arms x 3 seeds
./kpy code/scripts/make_cells.py phys_v1  logs/phys_v1_cells.txt    # 360 cells: physics-front-end arms
./kpy code/scripts/make_cells.py sota_v1  logs/sota_v1_cells.txt    # 45 cells: foundation-model controls (R = 1, 4)
./kpy code/scripts/make_cells.py sotaj_v1 logs/sotaj_v1_cells.txt  # 15 cells: joint reconstruction + foundation model (R = 4)
./kpy code/scripts/make_cells.py panel_v1 logs/panel_v1_cells.txt   # learnability panel
./kpy code/scripts/make_cells.py frac_v1  logs/frac_v1_cells.txt    # data efficiency
sbatch --array=0-959%24 code/slurm/run_cells_array.sbatch logs/main_v1_cells.txt
# or a single cell without SLURM:
./kpy -m kspacebench.train $(sed -n 1p logs/main_v1_cells.txt)
```

Each cell trained for 6,000 steps, taking 4–70 minutes on one A100 or H100. Data rendering (FFTs and lesion insertion) runs on the CPU workers and is usually the bottleneck.

**Observers, simulations, statistics, figures.**

```bash
./kpy code/scripts/observer_study.py --store data/stores/cc359_gre --split splits/cc359_gre.json --task bleed_vs_calc \
      --task_json '{"dchi_ppm":[0.3,1.0]}' --out results/observer/cc359_bvc.csv
./kpy code/scripts/sim_ct_spectral.py --help        # photon-counting CT (needs NIST XCOM tables, see script header)
./kpy code/scripts/sim_us_rf.py --help              # ultrasound RF -> IQ -> envelope -> B-mode -> display
./kpy code/scripts/analyse.py results/main_v1 --refs I-dicom,I-mag,I-cplx
./kpy code/scripts/figures.py                       # main figures; figS_* for supplementary figures
./kpy code/scripts/si_tables.py                     # supplementary tables (LaTeX)
```

To re-analyse without retraining, extract `results/runs.tar.gz` in the repository root. It restores every run's `metrics.json` and `preds_test.csv`, which `analyse.py`, `figures.py` and `si_tables.py` read. Two outputs need files that are not included: the VarNet SSIM table needs the trained VarNet checkpoints, and the example images need the rebuilt data stores; both are skipped if these are missing.

The article reports 1,492 models (1,320 main grid, 60 foundation-model controls, 112 learnability and data-efficiency runs). The archive holds 1,508 runs: the other 16 are extra `panel_v1` runs of the naive arms on the 0.3 T mass task (added noise at R = 1 and 4, and R = 8 with and without noise), which the article does not report.

**Tests.** `./kpy code/tests/test_physics.py` and `./kpy code/tests/test_observers.py` check the lesion physics on a numerical phantom. For example, the magnitude must be identical for opposite-signed susceptibility, and the channelized Hotelling observer must match the ideal observer.

## Licence

The code is released under the MIT licence. The datasets keep their own licences (CC BY 4.0 for M4Raw, CC BY-ND 4.0 for Calgary–Campinas); cite the original dataset papers when you use them.

## Citation

See `CITATION.cff`. The article reference will be added on publication.
