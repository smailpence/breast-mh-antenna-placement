# Shared data

The files below are shared with the code so that the branch-and-bound verification and the timing benchmark can be re-run without the electric fields. They are released under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license.

They are derived from the MRI-derived breast models of the [breast model repository](https://github.com/acpelicano/breast_models_repository) (version 7bd8a16). Please cite that repository as its authors request.

## Targets

There are 4373 circular targets of 5 mm radius in 753 coronal slices of 104 patients. The paper's development set has 10 patients (505 targets) and its held-out evaluation set has 94 patients (3868 targets). `experiments/e2b_grad.py` (`dev_patients`) defines this split.

| File | Content |
|---|---|
| `pilot0/targets_all.csv` | Target list: `pid` (slice id), `tid` (target id in the slice), `cx`, `cy` (target center in mm, breast center at the origin), `split` (split of an earlier study, not used in the paper), `patient` |
| `results/E1_2026-11-20/e1_targets.csv` | Per-target table of the TBR run (E1): slice, target, patient, center, distance from the breast center (`dist`), and for each layout type (`Y0` fixed uniform, `Y1` rotated, `Y2` proposed, `Y4` full 24-antenna array) the TBR, HTQ, TC25, TC50, selected positions (`_subset`, 0-based) and the eigenvalue (`_lam`) |

## SAR matrices

| File | Content |
|---|---|
| `results/E1_2026-11-20/e1_matrices.npz` | `pid`, `tid` (4373,); `A`, `B` (4373, 24, 24) complex128. `A` is the target SAR matrix and `B` is the healthy-tissue SAR matrix. Each is an average of σ/(2ρ)·E_k*·E_l over the region, with candidate positions 0–23 at 90° + 15°·k. Rows are in the order of `e1_targets.csv` |

The healthy-tissue region excludes the target, a 3 mm margin around it, and skin.

## Per-target results read by the verification scripts

| File | Read by |
|---|---|
| `results/E1_Y3_2026-11-20/e1_targets.csv` | `extra_verification.py` (unconstrained TBR layouts, `Y3_subset`) |
| `results/E4_K3_2026-11-20/e4_rule.csv` | `bnb_unregularized_check.py` (branch-and-bound layouts and TBR, `BB_subset` and `BB_tbr`). The other columns hold the reference methods (`ARC1`, `ARC24`, `GR`, `GRS`, see the notation in the README). The folder was produced by the rerun of E4 after an internal code review (item K3) |
| `results/E10A_2026-11-22/e10a_targets.csv` | `extra_verification.py` (unconstrained layouts selected with the error-aware objective for ±10%/±10° errors, `Y3_r10_subset`) |
| `pilot0/pilot0_subsets.npz` | `e1_main.py`, `e0_ceiling.py`, `tests/test_core.py`. TBR and HTQ of the 255 subsets of an earlier 8-antenna array, used as a consistency check |

## Not included

The electric fields of the 24 candidate positions (`data/dataset_ali24.npz`, 3.2 GB) are available from the corresponding author upon reasonable request.
