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

## User Guide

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

## Citation

If you use ImgGrader, please cite it using the metadata in [CITATION.cff](CITATION.cff) (GitHub shows it under "Cite this repository").

## License

Copyright (c) 2025 Mohammed A. Khudhair

ImgGrader is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. See [LICENSE.TXT](LICENSE.TXT).
