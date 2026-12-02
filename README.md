# Smartphone point tracking for Poisson’s ratio: software and data

The four-point tracking program, an example image sequence, and the tracking files, stationary recordings, strain-gauge records and analysis scripts that reproduce every value, table and figure of the article

> N. Giacomitti, F. Y. M. Stein, M. Josefovicz, J. da Rocha e Silva, J. E. P. C. Ribeiro, *Smartphone Point Tracking for Poisson’s Ratio: Common-Mode Failure and Signal-to-Uncertainty Screening*, Sensors (2026), accepted (Manuscript ID sensors-4616089; DOI to be added on publication).
> Instituto Politécnico de Bragança, Escola Superior de Tecnologia e Gestão, 5300-253 Bragança, Portugal. Corresponding author: J. E. P. C. Ribeiro, jribeiro@ipb.pt

A smartphone tracks four points on a tensile specimen and Poisson's ratio is estimated as minus the least-squares slope of the transverse strain on the axial strain. The article establishes where this can be quantified (PDMS, PLA, PLA with flax, steel 1008). This repository contains the tracking program and an example image sequence, the tracking output of every test, the stationary recordings used to measure the random component and the drift, the strain-gauge reference on steel, and the code that turns them into the numbers, tables and figures of the article.

## Contents

```
tracking/track_four_points.py  four-point tracking program (images -> tracking CSV)
examples/PLA2-2/images/        example: the 13 images of test PLA2-2 (see examples/PLA2-2/README.md)
data/                         inputs (read-only)
  FinalAnalisys/
    PDMS/ PVT/ PLT/ PAT/      tracking files, three readings per test (PDMS; PLA; PLA + flax; steel 1008)
    original_R2_selected_readings.csv
  OLD/Output/Acc_Test6-8.csv  stationary recordings, sessions S1-S3
  0_Results_25mm/Acc_Test9.csv  stationary recording, session S4
  0_Aço/P3Data *.txt          strain-gauge records on steel (four tests)
code/                         Python scripts and run_all.py
results/                      everything the scripts write
  pipeline/results.json       per-reading results, stationary sessions, uncertainty budget, strain-gauge reference
  tables/                     numbers.json, CSV files behind the tables, Supplementary Tables S1 and S2, run_log.txt
  figures/                    Figure_1 ... Figure_11 of the article (PDF and PNG; Figure 3 is a photograph)
requirements.txt              all dependencies (tracking and analysis)
LICENSE                       MIT licence (code)
CITATION.cff                  how to cite the software and the article
CHECKSUMS.sha256
```

## Quick start

```
pip install -r requirements.txt           # numpy, scipy, matplotlib, opencv-python, tqdm
python code/run_all.py                    # reproduces the article: about one minute; writes results/
python tracking/track_four_points.py examples/PLA2-2/images   # tracks the example sequence (interactive)
```

The analysis alone needs only `code/requirements.txt` (numpy, scipy, matplotlib).

`run_all.py` runs the scripts in dependency order and writes the console output of all of them to `results/tables/run_log.txt`. The Monte Carlo scripts use fixed seeds, so the CSV and JSON files are reproduced exactly on the same software; between platforms the other values agree to about 1e-11. The PDF files embed their creation date, so a regenerated PDF has a different checksum from the one in `CHECKSUMS.sha256`. The files in `results/` are those obtained with Python 3.13, numpy 2.5, scipy 1.18 and matplotlib 3.11, and are included so that the numbers can be read without running anything. To use the data from another location set `POISSON_CALC_DIR` to a folder with the layout of `data/`.

## Data

**Tracking files** (`data/FinalAnalisys/<material>/<test> R<k>.csv`). Output of the four-point tracking, one row per image: `filename, axial_mm, transverse_mm`, the lengths in millimetres of the axial and of the transverse arm of the four-point pattern. The time of a frame is the time stamp in the image file name (`IMG_YYYYMMDD_HHMMSS.jpg`). The images are not part of this record, except the example sequence of test PLA2-2 in `examples/`. The three readings R1 to R3 of a test are independent manual selections of the points on the same image sequence (pseudo-replicates).

| File prefix | Label in the article | Material |
|---|---|---|
| `PDMS_T3_1` to `_3`, `PDMS_T5_1` to `_3`, `PDMS_T9_1`, `_2` | PDMS1-1 to 1-3, PDMS2-1 to 2-3, PDMS3-1, 3-2 | PDMS |
| `PVT1`; `PVT2_1` to `_4` | PLA1-1; PLA2-1 to 2-4 | PLA |
| `PLT1_1` to `_3`; `PLT2_1` to `_3` | FLX1-1 to 1-3; FLX2-1 to 2-3 | PLA + flax |
| `PAT1_1` to `_3` | ST1-1 to 1-3 | steel 1008 |

Two recordings are not included: `PDMS_T9_3` repeats the image sequence of `PDMS_T9_1`, and `PAT2_1` was not acquired with the smartphone configuration of the article.

**Stationary recordings** (`Acc_Test6.csv` to `Acc_Test9.csv`, sessions S1 to S4). Same format; an 8 mm marker at the working distance and with the camera settings of the tests. They give the static random component and the drift rate of Section 4 of the article.

**Strain-gauge records** (`P3Data <force>N.txt`). Exports of a Vishay Micro-Measurements P3 strain indicator at 1 Hz, tab-separated: date and time, then channels 1 and 2 in microstrain (axial and transverse grids of a 90° tee rosette on steel 1008). The number in the file name is the force reached by the test, in newtons. They give the reference value 0.2667 of Section 3.5.

**`original_R2_selected_readings.csv`.** The readings of the first analysis, in which the window of each test was chosen by the coefficient of determination: category, sample, test, the three readings of ν and their R². Only the materials of the article. It is used for the last column of Table 2.

Not included: the smartphone images (except the example) and the records of the tensile characterisation of the polymers (Section 3.4), which are available from the corresponding author on request. The elastic constants that enter the analysis are entered as constants in `MAT` in `code/poisson_core.py`.

## Processing rules

The rules of Section 2.4 of the article are implemented in `code/poisson_core.py`: three frames discarded at each end of every sequence; frames after a tracking jump discarded; frames recorded before loading started (a leading interval longer than three times the median) discarded; for PLA1-1 (`PVT1`) frames above an axial strain of 0.9 σp/E excluded; polymer files with the two arms interchanged (axial decreasing, transverse increasing) swapped back. The estimate is the negative of the least-squares slope of the engineering transverse strain on the engineering axial strain, both referred to the first frame of the cleaned sequence. The tracking program is described in the next section.

## Tracking program

`tracking/track_four_points.py` turns an image sequence of one test into a tracking file with the format above. On the first image the operator clicks the two ends of the horizontal (transverse) arm of the cross marker, the two ends of the vertical (axial) arm, and two points of known separation for the scale (two ruler graduations, or the two ends of an arm whose length is set by the marker template). The four arm ends are refined to sub-pixel accuracy (OpenCV `cornerSubPix`) on the first image and followed from image to image by pyramidal Lucas-Kanade optical flow (`calcOpticalFlowPyrLK`); the scale is fixed on the first image. The parameters are those of Table 1 of the article. Tracking stops at the first image where a point is lost.

```
python tracking/track_four_points.py IMAGE_FOLDER --output result.csv --calibration-mm 24
python tracking/track_four_points.py IMAGE_FOLDER --review      # confirm every tracked image
```

Keep the original camera file names (`IMG_YYYYMMDD_HHMMSS.jpg`): the analysis takes the time of each image from them. The program is the one used for the article, reorganised with command-line arguments in place of the constants at the top of the original script; with the same clicked points it writes the same file.

## Using the code on your own tests

There is no general-purpose interface: the analysis in `code/` is written for the tests of the article, and adapting it is part of using it. The usual steps are: (1) record the test with all automatic camera functions locked (Section 3.3 of the article) and track it with `tracking/track_four_points.py`, three times with independent clicks; (2) record a stationary cross with the same camera, lens and distance, and track it, to obtain your own random component and drift (Section 4); (3) place your files with the layout of `data/` and edit `SETS`, `FOLDER` and `MAT` (modulus and proportional limit of your material) in `code/poisson_core.py`; (4) read the result against the criterion of Section 5 (Eqs. (9)-(11)) before trusting it. The values of σr and u(d) in this repository belong to one smartphone at 150 mm and do not transfer to another set-up.

## Scripts

| Script | What it does | Writes (in `results/`) |
|---|---|---|
| `poisson_core.py` | shared functions: file reading, cleaning, windows, regression, stationary sessions, per-reading results | |
| `poisson_analysis.py` | per-reading and per-material results, uncertainty budget, strain-gauge reference | `pipeline/results.json` |
| `analysis_0_reproduce_table_A1.py` | recomputes the 22 per-test means of Table A.1 | log |
| `analysis_1_noise_commonmode_window_qscan.py` | residuals about a trend, correlation of the axial and transverse residuals, start × end window sensitivity, q scan | log |
| `analysis_2_time_rule_and_pdms_floor.py` | rule by time instead of frames; PDMS residuals about polynomial trends | log |
| `analysis_3_face_recession.py` | PDMS: shift of ν caused by the recession of the imaged face | log |
| `analysis_4_budget_and_sigma_r.py` | window-rule component of the budget; out-of-plane equivalent of the steel transient | log |
| `analysis_5_drift_vs_base.py` | in-test slopes of steel on the 24 mm bases against the stationary drift | log |
| `analysis_6_window_growth.py` | ν against q as the window grows (Section 5.2, Fig. 7c, Tables B.2 and B.3) | `tables/window_growth_cumulative.csv`, `window_growth_sliding.csv` |
| `analysis_7_monte_carlo.py` | Monte Carlo of the processing chain, q* = c/r* (Section 5.2, Table 7, Fig. 7d) | `tables/monte_carlo_*.csv` |
| `analysis_8_common_mode.py` | common-mode error, closed forms of Eq. (6), tolerance (Section 6.3, Table 9, Fig. 10, Table B.1) | `tables/common_mode_*.csv` |
| `compute_numbers.py` | every other number quoted in the article; Supplementary Tables S1 and S2 | `tables/numbers.json`, `S1_start_end_map.csv`, `S1b_start_end_map_by_test.csv`, `S2_time_rule.csv`, `S2b_discarded_durations.csv` |
| `figures_4_7_10.py` | Figures 4, 7 and 10 | `figures/Figure_N.pdf, .png` |
| `figures.py` | Figures 5, 6, 8, 9 and 11 | `figures/Figure_N.pdf, .png` |
| `fig_pipeline.py`, `fig_geometry.py` | Figures 1 and 2 | `figures/Figure_1.*`, `Figure_2.*` |

Figure 3 is a photograph and is not included. `numbers.json` has one key per group of numbers (for example `table2`, `budget_inf`, `tolerance`, `operating_characteristic_nu035`, `steel_anchor_windows`), and the values are those printed in the article after rounding.

## Citation and licence

Please cite the article and this record (see `CITATION.cff`):

> N. Giacomitti, F. Y. M. Stein, M. Josefovicz, J. da Rocha e Silva, J. E. P. C. Ribeiro, Smartphone Point Tracking for Poisson’s Ratio: Common-Mode Failure and Signal-to-Uncertainty Screening, *Sensors* (2026). DOI to be added on publication.

Data and code: Zenodo, https://doi.org/10.5281/zenodo.23692147 (all versions; version 1.0 is https://doi.org/10.5281/zenodo.23692148). Source code: https://github.com/NickolasGiacomitti/Data-and-code-for-Applicability-limits-of-smartphone-point-tracking-for-Poisson-s-ratio.

The code (`tracking/`, `code/`) is released under the MIT licence (`LICENSE`). The data, results and example images are released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0).
