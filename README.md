# breast-mh-antenna-placement

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24777453.svg)](https://doi.org/10.5281/zenodo.24777453)

Code and shared data for the paper "Target-specific antenna placement optimization for microwave breast hyperthermia" by Muhammed Ismail Pence (Informatics Institute, Istanbul Technical University). The manuscript has been submitted to *Computer Methods and Programs in Biomedicine*.

## What the code does

A circular applicator has 24 candidate antenna positions (15° spacing, 70 mm ring) around a 2D breast slice at 2.45 GHz. For each target, the code selects 8 of the 24 positions and computes the excitation amplitudes and phases.

- **TBR objective.** The target and healthy-tissue SAR matrices A and B (24 × 24) are built from precomputed electric fields. For a layout S, the maximum TBR is the largest generalized eigenvalue of (A_S, B_S). Layout selection is a sparse generalized eigenvalue problem, solved by branch-and-bound with a greedy and swap initialization. Exhaustive enumeration (19 305 layouts with a 30° minimum spacing, 735 471 without it) is used for verification.
- **TBR/HTQ objective.** All feasible layouts are ranked with their TBR eigenvector excitations. The excitations of the 200 highest-ranked layouts are then refined with L-BFGS-B.
- **Error-aware formulation** (`ma/robust.py`). Expected-value objectives under independent amplitude and phase errors, implemented as diagonal loading of A and B.
- **Reference methods.** Fixed and rotated uniform arrays, target-directed and optimized arcs, greedy and swap selection, random layouts, DSIA and SP-FOCO. PSO (`ma/pso.py`) is kept for the comparison with L-BFGS-B.

## Repository layout

```
ma/            core library: SAR matrices, layout sets, scoring (core.py), L-BFGS-B objective (grad.py),
               PSO (pso.py), error-aware objectives (robust.py), target and healthy-tissue masks (masks.py)
experiments/   analysis scripts, one per experiment (E0-E13) plus verification and timing scripts
figures/       scripts for Figs. 1-7, shared helpers and the figure style module (figure_style.py)
prep/          conversion and verification of the COMSOL field export
tests/         unit tests
results/       shared per-target inputs from the paper's runs (see DATA.md); other result folders are created here
pilot0/        shared target list and pilot values (see DATA.md)
```

### Notation used in the code

- **Layout types.** `Y0` fixed uniform array (8 antennas at 45° spacing), `Y1` rotated uniform array (best rotation of `Y0`), `Y2` target-specific layout with at least 30° spacing (the proposed method), `Y3` target-specific layout without a spacing constraint, `Y4` all 24 candidate antennas. Column names such as `Y2_tbr` or `Y0_htq` follow this scheme.
- **Suffixes.** `L` marks excitations refined with L-BFGS-B for TBR/HTQ (for example `Y2L`). `reward` is the TBR/HTQ objective. `tc25_ns` and `tc50_ns` are target coverages computed without skin. `a5_p5` and `a10_p10` denote random amplitude and phase errors of ±5%/±5° and ±10%/±10°. `r5`, `r10` and `r20` denote layouts and excitations optimized with the error-aware objective for errors of ±5%/±5°, ±10%/±10° and ±20%/±20° (`ma/robust.py`).
- **Experiments.** Scripts and result folders are numbered E0–E13 in the order the analyses were run. The table below maps them to the paper.
- **Reference methods in E4.** `ARC1` target-directed tight arc, `ARC24` best of the 24 tight arcs, `GR` greedy selection, `GRS` greedy selection followed by swap search, `BB` branch-and-bound.

## Installation

Tested with Python 3.11.9 on Windows 10.

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Data

**Included** (about 93 MB, described in [DATA.md](DATA.md)):

- the target and healthy-tissue SAR matrices A and B for all 4373 targets,
- the target list and the per-target results that the verification scripts read.

**Not included:** the electric fields of the 24 candidate positions (`data/dataset_ali24.npz`, 3.2 GB). They were computed in COMSOL Multiphysics 6.2 from the MRI-derived breast models of the [breast model repository](https://github.com/acpelicano/breast_models_repository) (version 7bd8a16). The fields are available from the corresponding author upon reasonable request. Please cite the breast model repository when you use these models or data derived from them.

### What can be re-run with the included data

These scripts need only the included files:

| Script | Paper result |
|---|---|
| `experiments/bnb_unregularized_check.py` | Branch-and-bound and exhaustive enumeration give the same spacing-constrained layouts for all 4373 targets, with and without regularization |
| `experiments/extra_verification.py` | Full-matrix regularization check; unconstrained branch-and-bound against enumeration; error-aware search on 200 targets |
| `experiments/layout_search.py` | Comparison of search methods (vectorized and compiled enumeration, branch-and-bound) |
| `experiments/e13_timing.py` | Single-process timing benchmark of branch-and-bound and enumeration (94 targets) |

All other analyses need the electric fields. HTQ and TC25, for example, use the SAR distribution in healthy tissue, which A and B do not contain.

## Tests

```
python -B -m pytest tests -q -p no:cacheprovider
```

Without the field data, 15 tests pass and 2 are skipped (they need `data/dataset_ali24_S1.npz`).

## Mapping of paper items to scripts

Most scripts write to `results/<NAME>_<date>/`. Later scripts and the figure scripts read the folder names listed below, so pass `--out results/<name>` (where available) or rename the folder when re-running.

| Paper item | Scripts | Result folder |
|---|---|---|
| Table 1 (tissue properties) | None. Dielectric properties at 2.45 GHz come from the single-pole Debye models of the breast model repository and densities from the IT'IS database; they are stored in the field dataset (`eps`, `sigma`, `rho`) | – |
| Table 2 (focusing performance, Panels A and B) | `e1_main.py` (TBR), `e2b_grad.py --patients all` (two-stage TBR/HTQ), `e2c_metrics.py` (HTQ, TC25, excitations), `e10_reviewer_analyses.py --part A` (rotated array), `e13_table2.py`, `e13_report.py` (all cells), `final_statistics.py`, `e10_statistics.py` (confidence intervals, Wilcoxon tests with Holm correction) | `E1_2026-11-20`, `E2b_all_2026-11-20`, `E2c_2026-11-20`, `E10A_2026-11-22`, `E13_TABLE2_2026-12-02` |
| Table 3, 12-position grids | `e8_extra_analyses.py` (A1) | `E8_2026-11-21` |
| Table 3, circular targets without tumor slices | `final_statistics.py` | `FINAL_STATISTICS_2026-11-20` |
| Table 3, tumor regions | `e6_real_tumor.py`, `e6_sensitivity.py` | `E6_2026-11-20`, `E6_threshold0_2026-11-20` |
| Table 3, target radius and margin | `e11_target_sensitivity.py`, `e11_paper_numbers.py` | `E11_2026-11-28` |
| Table 3, skin inclusion | `e12_skin.py`, `e12_report.py` | `E12_SKIN_2026-12-02` |
| Fig. 1 (geometry) | `figures/example_data.py`, then `figures/fig1_applicator_geometry.py` | output `figures/Fig1.pdf` |
| Fig. 2 (workflow) | `figures/example_data.py`, `figures/example_fields.py`, then `figures/fig2_optimization_workflow.py` | output `figures/Fig2.pdf` |
| Fig. 3 (SAR examples) | `figures/example_data.py`, then `figures/fig3_sar_examples.py` | output `figures/Fig3.pdf` |
| Fig. 4 (performance ratios) | `figures/fig4_performance_distribution.py` | output `figures/Fig4.pdf` |
| Fig. 5 (angular distribution) | `figures/fig5_angular_distribution.py` | output `figures/Fig5.pdf` |
| Fig. 6 (selection methods and times) | `figures/fig6_method_comparison.py` | output `figures/Fig6.pdf` |
| Fig. 7 (robustness) | `figures/fig7_robustness.py` | output `figures/Fig7.pdf` |
| Branch-and-bound against enumeration, regularization checks | `e1_main.py`, `e4_rule.py --out results/E4_K3_2026-11-20`, `bnb_unregularized_check.py`, `extra_verification.py` | `E4_K3_2026-11-20`, `BNB_UNREG_2026-12-01`, `VERIFICATION_2026-12-01` |
| Number of layouts kept in the two-stage approach (200) | `e2b_grad.py --patients development --full N`, `prescreening_analysis.py` | `E2b_development_2026-11-20` |
| L-BFGS-B against PSO (10 605 target–layout pairs) | `e2_htq.py`, `grad_vs_pso.py`, `pso_lbfgs_rerun.py` | `E2_development_2026-11-20`, `GRAD_2026-11-20` |
| Reference methods (arcs, greedy and swap, random layouts, DSIA, SP-FOCO) | `e4_rule.py`, `e8_extra_analyses.py` (A4), `e9_sparsity.py` | `E4_K3_2026-11-20`, `E8_2026-11-21`, `E9_2026-11-21` |
| Angular distribution and target-distance groups | `e4_distribution.py`, `e7_subgroups.py` | `E4_2026-11-20`, `E7_2026-11-20` |
| Excitation errors and error-aware optimization | `e10_reviewer_analyses.py --part A` with `ma/robust.py` (`e5_robustness.py` and `e5b_y3.py` are earlier versions) | `E10A_2026-11-22` |
| Antenna position errors | `e8_extra_analyses.py` (A2) | `E8_2026-11-21` |
| Optimization times | `e13_timing.py` (benchmark); per-target times are stored by `e4_rule.py`, `e9_sparsity.py` and `e2b_grad.py` | `E13_TIMING_2026-12-02` |

Each figure script writes `figures/FigN.pdf` and `figures/FigN.png` with the paper's figure number. Most also write `figures/FigN_values.csv` with the plotted values.

Typical order: `prep/` (field conversion), `experiments/e1_main.py`, `e2b_grad.py --patients development`, then `e2b_grad.py --patients all`, `e2c_metrics.py`, the remaining analyses, and finally the figure scripts.

## Hardware

Optimization times were measured on an Intel Core i7-10700. The electric fields were computed in COMSOL Multiphysics 6.2 on a separate workstation; the field solver is not part of this code.

## Citation

If you use this code, please cite the paper (reference to be added after publication) and the archived release of this repository:

Pence, M. I. (2026). breast-mh-antenna-placement: target-specific antenna placement optimization for microwave breast hyperthermia (version 1.0.0) [Software and data]. Zenodo. https://doi.org/10.5281/zenodo.24777453

The DOI [10.5281/zenodo.24777452](https://doi.org/10.5281/zenodo.24777452) always resolves to the latest version. Citation metadata are in `CITATION.cff`.

## License

The code is released under the MIT License (see `LICENSE`). The shared data files listed in `DATA.md` are released under CC BY 4.0.
