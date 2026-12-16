# Ionoacoustic Range Verification: Detector Placement and Speed-of-Sound Uncertainty

Code for the graduation project on CT-based ionoacoustic (protoacoustic) range
verification in proton therapy. The pipeline simulates the acoustic signal produced
at the Bragg peak in real lung CT anatomy and asks where a single detector (or a
pair) should be placed on the skin so that the range estimate stays accurate when
the tissue speed of sound is uncertain.

Pipeline:

1. CT (HU) -> tissue segmentation -> speed of sound, density and attenuation maps
2. Proton dose (analytical Bragg curve or TOPAS Monte Carlo) -> initial pressure p0
3. Acoustic forward model (k-Wave / jwave, 2D) to every candidate skin position
4. Range estimation by template matching against a library of simulated ranges
5. Detector ranking by the noise-only Cramer-Rao bound (CRB) and by the error under
   speed-of-sound mismatch scenarios (R1, S1-S3), plus a learned detector selector

## Layout

```
src/          pipeline packages: data (RIDER loader), maps, dose, source, forward,
              recon, metric, optimize, surrogate, pipeline
experiments/  driver scripts for each study (sos_*, selector_*, final7_*, rider_*)
config/       YAML configs (physical constants, grids, scenarios)
tests/        pytest suite
docs/         results write-ups (Markdown + JSON summaries + figures without CT)
colab/        Colab notebook for the multi-patient runs
topas/        TOPAS beam parameter file
```

Main results are summarised in `docs/sos_beamangle/FINAL_7_PATIENTS.md`,
`docs/sos_beamangle/SELECTOR_*.md` and `docs/thesis/results_draft.md`.

## Setup

Python 3.10-3.12 (developed on 3.12).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

The k-Wave binary needs FFTW on macOS (`brew install fftw`). TOPAS is only needed
to regenerate Monte Carlo doses.

## Running

Each study is a script under `experiments/`, configured from `config/`, e.g.

```bash
python experiments/sos_gridsearch_v3.py        # detector grid search per patient
python experiments/sos_multidet_v1.py          # one vs two detectors
python experiments/selector_v1.py              # learned detector selector
python experiments/final7_slides.py            # final 7-patient figures
```

Intermediate arrays (k-Wave traces, `.npz` caches) are written to `scratchpad/`,
which is not in the repository; the full k-Wave runs take hours per patient.

## Data

CT data come from the public **RIDER Lung CT** collection on The Cancer Imaging
Archive (TCIA): https://doi.org/10.7937/K9/TCIA.2015.U1X8A5NR

Download the collection with the NBIA Data Retriever and point the loader in
`src/data/rider_loader.py` to the local DICOM folder (default `Dataset/`). No
patient images, DICOM files or derived volumes are stored in this repository, and
figures that show CT slices are kept out of version control.

When using the data, cite the TCIA collection and:
Zhao B, et al. Evaluating variability in tumor measurements from same-day repeat
CT scans of patients with non-small cell lung cancer. Radiology 2009;252(1):263-272.
