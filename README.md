# Handwritten Digit Recognition System Using Machine Learning

**PAF-IAST, School of Computing Sciences | COMP-212L: Programming for AI Lab | Semester Project**
Track: AI Agent / Search, and Data Analytics & ML | BS AI, Section Yellow

A supervised machine-learning system, trained on the MNIST dataset, that classifies an image of a
single handwritten digit as one of the numbers 0 to 9. A user uploads (or draws) a digit in a
Streamlit web app and sees each preprocessing step, the predicted digit and the confidence for
every digit.

## Results

| Item | Value |
|---|---|
| Selected model | Support Vector Machine (RBF kernel, C = 10) with PCA (50 components) |
| Test accuracy (10,000 unseen MNIST images) | **98.59%** |
| Macro precision / recall / F1 | 98.58% / 98.58% / 98.58% |
| Validation accuracy (5,000 images) | 98.28% |
| Errors on test set | 141 of 10,000 |
| Full training time (2-core laptop CPU) | about 2 minutes |

Model search (3-fold cross-validation on a 10,000-image stratified subset):

| Model | Best setting | Mean CV accuracy |
|---|---|---|
| Support Vector Machine | C = 10, PCA(50) | 0.9677 |
| K-Nearest Neighbors | k = 3, distance weights, PCA(50) | 0.9540 |
| Random Forest | 200 trees | 0.9433 |
| Logistic Regression | C = 0.1 | 0.9033 |

The full table of every candidate is in `reports/model_search_results.csv`. Figures (confusion
matrix, per-digit accuracy, misclassified examples, model comparison) are in `reports/`.

## Features

1. **Dataset handling and preprocessing:** loads MNIST once and caches it; inspects shape, pixel
   range and label distribution with Pandas; checks for missing values, duplicates and invalid
   labels; scales pixels to 0-1 with NumPy; makes the standard 60,000 / 10,000 split plus a
   5,000-image validation set.
2. **Object-oriented design:** separate classes for dataset loading, image preprocessing, model
   search, digit recognition and evaluation.
3. **Intelligent search:** cross-validated grid search over four algorithms and their
   hyperparameters (including whether to apply PCA); the best model is chosen automatically.
4. **Digit recognition:** the selected model is retrained on 55,000 images and saved with joblib.
5. **Model evaluation:** accuracy, precision, recall, F1, confusion matrix, per-digit accuracy and
   misclassified examples.
6. **Web interface (Streamlit):** Home, Dataset Explorer, Predict Digit (upload or draw), Model
   Performance and About pages.

## Folder structure

```
digit_recognition/
  data/                  MNIST cache (created on first run, not committed)
  models/                trained model + metadata (JSON)
  reports/               evaluation figures and CSV tables
  src/
    config.py            paths, random seed, constants
    dataset_loader.py    class DatasetLoader
    preprocessor.py      class ImagePreprocessor (+ custom exceptions)
    model_search.py      class ModelSearch
    digit_recognizer.py  class DigitRecognizer
    evaluator.py         class ModelEvaluator
  app.py                 Streamlit interface
  train.py               command-line training pipeline
  tests/                 pytest tests (23 tests)
  scripts/               photo_robustness_test.py (500 simulated photos)
  sample_images/         ten example digits to try in the app
  docs/screenshots/      application screenshots
  notebooks/eda.ipynb    exploratory data analysis
  requirements.txt
```

## Setup

Requires Python 3.10 or newer.

```bash
cd digit_recognition
python -m venv .venv
# Windows:            .venv\Scripts\activate
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

A trained model is already included in `models/`, so you can open the app straight away:

```bash
streamlit run app.py
```

To train again from scratch (downloads MNIST, about 11 MB, if `data/mnist_cache.npz` is not present):

```bash
python train.py            # full run, about 2 to 5 minutes
python train.py --quick    # fast test run on small subsets, under 30 seconds
```

To run the tests:

```bash
pytest
```

MNIST is downloaded from OpenML with scikit-learn. If OpenML cannot be reached, the loader
falls back to the original MNIST files from a GitHub mirror. If you have no internet at all, place
the four files `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`,
`t10k-images-idx3-ubyte.gz` and `t10k-labels-idx1-ubyte.gz` in `data/`.

## How an uploaded image is prepared

MNIST digits are white on black, fitted into a 20x20 box and centred on a 28x28 canvas by their
centre of mass. An uploaded photo is converted to match:

1. Grayscale conversion
2. Inversion if the background is light (paper)
3. Noise reduction (light Gaussian blur)
4. Background removal (Otsu threshold)
5. Cropping to the largest ink region (ignores specks and marks)
6. Resizing so the longer side is 20 px, keeping the aspect ratio
7. Padding to 28x28 and centring by centre of mass
8. Scaling to 0-1 and flattening to 784 values

On 500 MNIST test digits rendered as noisy, rotated, unevenly lit JPEG "photos" on grey paper,
the full pipeline identified 97.0% correctly. To repeat this test:
`python scripts/photo_robustness_test.py`.

## Team roles

| Member | Registration # | Role | Owns |
|---|---|---|---|
| Said Mansoor Sadat (Lead) | B25F0596AI288 | Algorithm, logic and project coordination | `model_search.py`, `digit_recognizer.py`, `train.py` |
| Ubaidullah | B25F2029AI1363 | Data pipeline and preprocessing | `dataset_loader.py`, `preprocessor.py`, `notebooks/eda.ipynb` |
| Sudais Ahmad | B25F2685AI127 | Backend, interface and testing | `app.py`, `evaluator.py`, `tests/` |

## Timeline

- **By Week 12:** core system complete (data pipeline, trained model, evaluation, basic interface).
- **Weeks 13 to 14:** integration, refinement, interface polish, testing, demonstration and final viva.

## Screenshots

| Home | Predict Digit (upload) |
|---|---|
| ![Home](docs/screenshots/home.png) | ![Upload](docs/screenshots/predict_upload.png) |

| Predict Digit (draw) | Dataset Explorer |
|---|---|
| ![Draw](docs/screenshots/predict_draw.png) | ![Dataset](docs/screenshots/dataset.png) |

The Model Performance page is in `docs/screenshots/performance.png`.

## Limitations

- One digit per image only; several digits in one image are not separated.
- Blurry photos, very faint or thin strokes, heavy shadows and busy backgrounds lower accuracy.
- MNIST is mostly Western-style handwriting, so unusual styles (and printed fonts) can be misread.

## Future work

- A convolutional neural network (CNN) for higher accuracy.
- Multi-digit recognition using segmentation.
- Data augmentation (small rotations, shifts and thickness changes) to handle real photos better.
