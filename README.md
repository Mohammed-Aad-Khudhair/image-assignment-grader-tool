# ImgGrader: Automated Grading for Image Processing Tasks

[![DOI](https://zenodo.org/badge/github/1061250794.svg)](https://doi.org/10.5281/zenodo.24904687)

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE.TXT)


## Description

ImgGrader is a Python-based GUI application for automated grading of image-processing assignments. It compares student outputs against instructor-provided reference images (and optional console output) using flexible, rule-based scoring. Instructors can configure grading rules through the graphical interface, no scripting required, making it easy to create objective, reproducible, and scalable grading workflows for large classes.

## Key Features

- **GUI-based rule configuration** – Define grading rules interactively (metrics, tolerances, scoring mode, aggregation, notes) without writing code.
- **Multiple image similarity metrics** – Support for EXACT, MSE/MAE/RMSE, PSNR, SSIM, NCC, IoU (Jaccard index), ∆E (CIEDE2000) in CIELAB, pixel-difference counts, object/hole miscounts and Euler-number difference (topology), contour and contour-hierarchy checks, and size checks.
- **Region of Interest (ROI) masking** – Load binary masks or draw ROIs to focus grading on clinically or pedagogically relevant regions. Each rule can have its own mask; with a mask, a metric uses only the masked pixels.
- **Console output evaluation** – Check text-based results (e.g., numeric outputs, messages) using exact, substring (“contains”), or regular expression matching.
- **Batch processing and CSV reports** – Evaluate all student submissions in a directory, with detailed CSV output including metrics, per-rule scores, and totals. For auditing, each rule also records the resolved expected and student file paths, the mask used, and whether the student image was resized (`resized`, area interpolation). Missing, ambiguous or failed evaluations are reported in the CSV and receive 0 points.
- **JSON-based rule import/export** – Save and reuse grading rules as JSON files; share rubrics across cohorts and semesters or version-control them.
- **Cross-platform & extensible** – Implemented in Python with PySide6, OpenCV, NumPy, and scikit-image; tested on Windows and Linux (the dependencies are also available for macOS, but it has not been tested there).

## Code information

| File or folder | Content |
| --- | --- |
| `GraderApplicationCode.py` | The whole application: user interface, image measures, scoring, file matching and batch reports (one Python module) |
| `requirements.txt` | Python packages needed to run the application |
| `tests/` | Automated tests (pytest) |
| `test_kit/` | Synthetic class with known correct answers, the scripts that built it and the independent reference implementation (`generator/oracle.py`) |
| `case_studies/` | The two case studies of the paper: images, masks, submissions, rules, results and `reproduce.py` |
| `analysis/` | Scripts and results of the sensitivity, resizing, aggregation, course-exercise and runtime analyses |
| `App-Guide`, `ImgGrader__User_Guide.pdf` | User documentation |

## Requirements

- Python 3.8 or newer
- Application: PySide6, OpenCV (`opencv-python`), NumPy and scikit-image; versions in `requirements.txt`
- Tests: additionally `pytest`
- Analyses and test-kit generator: additionally SciPy, Pillow and `colour-science` (see `analysis/README.md` and `test_kit/README.md`)

## Usage

Start the application with `python GraderApplicationCode.py` (see Installation). In short: define or import the rules, select the folder of reference images and the folder of student submissions, and click **Batch Evaluate** to write a CSV report for the whole class; **Run Single Eval** grades one submission on screen. Ready-made examples are in `case_studies/` and `test_kit/`.


- [App-Guide](App-Guide) – detailed reference: every button, metric, tolerance syntax, scoring mode and note keyword
- [ImgGrader__User_Guide.pdf](ImgGrader__User_Guide.pdf) – illustrated overview with screenshots

## Installation

### Prerequisites

- Python **3.8 or newer** (the tests pass on Python 3.8, 3.9, 3.12 and 3.13)
- Git (for cloning the repository)
- A virtual environment is recommended (e.g., `venv` or `conda`).

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/Mohammed-Aad-Khudhair/image-assignment-grader-tool.git

# 2. Change into the project directory
cd image-assignment-grader-tool

# 3. (Optional but recommended) Create and activate a virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Start the application
python GraderApplicationCode.py
```

## Case studies

The `case_studies/` folder contains the two case studies of the paper, ready to grade: lesion segmentation (ISIC 2017, Task 1) and retinal vessel segmentation (HRF), with reference images, masks, synthetic student submissions, rule files and the exact results. See [case_studies/README.md](case_studies/README.md).

Relative mask paths in a rule file (e.g. `mask=./expected/H01_fov.png`) are resolved from the folder of the rule file.

## Analyses

The `analysis/` folder contains scripts and results on how scores depend on tolerances, scoring mode, resizing and aggregation, and on batch runtime and memory. See [analysis/README.md](analysis/README.md).

## Running the tests

```bash
pip install pytest
python -m pytest tests
```

## Test kit

The `test_kit/` folder contains a synthetic class (9 grading tasks, 69 students, 459 results with known correct answers) for checking that ImgGrader grades correctly. See [test_kit/README.md](test_kit/README.md) for how to run it and compare your results.

## Dataset information

No real student work is included; all submissions are synthetic.

| Data | Content | Source and licence |
| --- | --- | --- |
| `case_studies/isic/` | Lesion image `ISIC_0000000` with its ground-truth segmentation, and 4 synthetic student masks | ISIC 2017 Challenge, Task 1 training data (Codella et al., 2018); CC0 |
| `case_studies/hrf/` | Manual vessel segmentations and field-of-view masks of HRF images `01_h`, `12_g`, `07_dr`, and 4 synthetic submissions per image | High-Resolution Fundus (HRF) Image Database (Budai et al., 2013); CC BY 4.0 |
| `test_kit/` | 9 tasks, 69 synthetic students, 459 results with correct values and scores | Built from scikit-image test images (public domain or CC0); see `test_kit/generator/sources/SOURCES.md` |
| `*/results/*.csv` | Grading reports and analysis results | Produced by the scripts in this repository |

All CSV files are UTF-8 with a header row; in yes/no columns (`resized`, `correct`), `1` means yes and `0` means no.

## Methodology

- **Verification.** The answers of the test kit were computed by an independent reference implementation (`test_kit/generator/oracle.py`), written from ImgGrader's documentation without importing or copying its code. `test_kit/generator/run_suite.py` runs the kit through the real ImgGrader window and compares 1856 checks with these answers.
- **Case studies.** The student submissions were made from the ground truths by fixed morphological operations (for example erosion, dilation, opening and shifting), with the scripts in `case_studies/`; `reproduce.py` grades them again.
- **Analyses.** Each script in `analysis/` changes one setting (tolerances, scoring mode, image size, interpolation, aggregation, rubric calibration) or the class size and grades again with ImgGrader's own code. Details are in `analysis/README.md`.

## Citation

If you use ImgGrader, please cite it using the metadata in [CITATION.cff](CITATION.cff) (GitHub shows it under "Cite this repository").

If you use the case-study data, please also cite the original datasets:

- Codella, N. C. F., et al. (2018). Skin lesion analysis toward melanoma detection: A challenge at the 2017 International Symposium on Biomedical Imaging (ISBI). *Proc. IEEE ISBI 2018*, 168–172.
- Budai, A., Bock, R., Maier, A., Hornegger, J., & Michelson, G. (2013). Robust vessel segmentation in fundus images. *International Journal of Biomedical Imaging*, 2013, 154860.

## Contributing

Bug reports and suggestions are welcome as GitHub issues. Pull requests should keep the existing behaviour unless a change is intended, and `python -m pytest tests` should pass.

## License

Copyright (c) 2025 Mohammed A. Khudhair

ImgGrader is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. See [LICENSE.TXT](LICENSE.TXT).
