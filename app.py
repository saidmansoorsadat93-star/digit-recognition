"""Streamlit interface for the Handwritten Digit Recognition System.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.dataset_loader import DatasetLoader
from src.digit_recognizer import DigitRecognizer, ModelNotTrainedError
from src.preprocessor import ImagePreprocessor, PreprocessingError

st.set_page_config(page_title="Handwritten Digit Recognition", layout="wide")

TEAM = pd.DataFrame([
    ["Said Mansoor Sadat (Lead)", "B25F0596AI288", "Algorithm, logic and project coordination"],
    ["Ubaidullah", "B25F2029AI1363", "Data pipeline and preprocessing"],
    ["Sudais Ahmad", "B25F2685AI127", "Backend, interface and testing"],
], columns=["Student", "Registration #", "Core role"])


# --------------------------------------------------------------------- cached loaders
@st.cache_resource(show_spinner="Loading the trained model ...")
def load_recognizer() -> DigitRecognizer:
    return DigitRecognizer.load()


@st.cache_resource(show_spinner="Loading MNIST ...")
def load_dataset() -> DatasetLoader:
    loader = DatasetLoader()
    loader.load()
    return loader


@st.cache_data
def dataset_summary() -> tuple[dict, pd.DataFrame, dict]:
    loader = load_dataset()
    return loader.inspect(), loader.label_distribution(), loader.check_data()


def get_recognizer() -> DigitRecognizer | None:
    try:
        return load_recognizer()
    except ModelNotTrainedError:
        st.error("No trained model found. Open a terminal in the project folder and run "
                 "`python train.py`, then refresh this page.")
        return None


# ------------------------------------------------------------------------------ pages
def page_home() -> None:
    st.title("Handwritten Digit Recognition System Using Machine Learning")
    st.caption("PAF-IAST, School of Computing Sciences | COMP-212L: Programming for AI Lab | "
               "Semester Project")
    st.markdown(
        "This system recognises a **single handwritten digit (0 to 9)** in an image. "
        "A machine-learning classifier was trained on the **MNIST** dataset of 70,000 "
        "handwritten digits. The best model was chosen automatically by a cross-validated "
        "search over several algorithms and their settings."
    )
    st.subheader("How to use")
    st.markdown(
        "1. Open **Predict Digit** in the sidebar.\n"
        "2. Upload a PNG or JPG photo or scan of **one** handwritten digit, or draw one.\n"
        "3. See each preprocessing step, the predicted digit and the confidence for every digit.\n\n"
        "**Tips:** write the digit large and dark on plain paper, fill most of the frame, "
        "and avoid shadows."
    )
    st.subheader("Group members")
    st.dataframe(TEAM, hide_index=True, width="stretch")


def page_dataset() -> None:
    st.title("Dataset Explorer: MNIST")
    try:
        info, dist, checks = dataset_summary()
    except Exception as exc:  # e.g. no internet on first run
        st.error(f"Could not load MNIST: {exc}")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Images", f"{info['n_samples']:,}")
    c2.metric("Features (pixels)", info["n_features"])
    c3.metric("Image size", "28 x 28")
    c4.metric("Pixel range", f"{info['pixel_min']} to {info['pixel_max']}")

    left, right = st.columns(2)
    with left:
        st.subheader("Label distribution")
        st.bar_chart(dist.set_index("digit")["count"])
        st.dataframe(dist, hide_index=True, width="stretch")
    with right:
        st.subheader("Data quality checks")
        st.dataframe(pd.DataFrame({
            "Check": ["Missing values", "Duplicate rows", "Invalid labels", "Pixels out of range"],
            "Result": [checks["missing_values"], checks["duplicate_rows"],
                       checks["invalid_labels"], checks["pixels_out_of_range"]],
        }), hide_index=True, width="stretch")
        (st.success if checks["passed"] else st.error)(
            "All checks passed." if checks["passed"] else "Some checks failed.")
        st.markdown("**Split used:** 55,000 train, 5,000 validation, 10,000 test "
                    "(standard MNIST test set). Pixels are scaled from 0-255 to 0-1.")

    st.subheader("Sample digits")
    st.pyplot(load_dataset().plot_samples(n=30))


def _show_steps(steps: dict[str, np.ndarray]) -> None:
    cols = st.columns(len(steps))
    for col, (name, img) in zip(cols, steps.items()):
        with col:
            st.image(img, caption=name, width="stretch", clamp=True)


def _probability_chart(proba: np.ndarray, predicted: int) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 3))
    colors = ["#2E7D32" if d == predicted else "#90A4AE" for d in range(10)]
    ax.bar([str(d) for d in range(10)], proba, color=colors)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Digit")
    ax.set_ylabel("Probability")
    for d, p in enumerate(proba):
        if p >= 0.01:
            ax.text(d, p + 0.02, f"{p:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    return fig


def _predict_and_show(source, recognizer: DigitRecognizer) -> None:
    try:
        result = ImagePreprocessor().process(source)
    except PreprocessingError as exc:
        st.error(str(exc))
        return

    st.subheader("Preprocessing steps")
    _show_steps(result.steps)

    proba = recognizer.predict_proba(result.features)[0]
    predicted = int(np.argmax(proba))
    confidence = float(proba[predicted])

    st.subheader("Prediction")
    left, right = st.columns([1, 2])
    with left:
        st.markdown(f"<div style='font-size:120px;font-weight:700;line-height:1;'>{predicted}</div>",
                    unsafe_allow_html=True)
        st.metric("Confidence", f"{confidence:.1%}")
        if confidence < config.LOW_CONFIDENCE_THRESHOLD:
            st.warning("Low confidence. The image may be unclear, contain more than one digit, "
                       "or the digit may be written unusually. Try a clearer image.")
        top3 = np.argsort(proba)[::-1][:3]
        st.caption("Top 3: " + ", ".join(f"{d} ({proba[d]:.1%})" for d in top3))
    with right:
        st.pyplot(_probability_chart(proba, predicted))


def page_predict() -> None:
    st.title("Predict Digit")
    recognizer = get_recognizer()
    if recognizer is None:
        return

    tabs = ["Upload an image"]
    try:
        from streamlit_drawable_canvas import st_canvas  # optional dependency
        tabs.append("Draw a digit")
    except ImportError:
        st_canvas = None

    tab_objs = st.tabs(tabs)
    with tab_objs[0]:
        upload = st.file_uploader("Upload one handwritten digit (PNG, JPG or JPEG)",
                                  type=list(config.ALLOWED_IMAGE_TYPES))
        if upload is not None:
            try:
                image = ImagePreprocessor().load_image(upload)
            except PreprocessingError as exc:      # damaged file or not really an image
                st.error(str(exc))
            else:
                st.image(upload, caption="Uploaded image", width=220)
                _predict_and_show(image, recognizer)

    if st_canvas is not None:
        with tab_objs[1]:
            st.caption("Draw one digit in the box, as large as possible.")
            canvas = st_canvas(stroke_width=18, stroke_color="#FFFFFF", background_color="#000000",
                               width=280, height=280, drawing_mode="freedraw",
                               return_image_data=True, key="canvas")
            if st.button("Predict drawing") and canvas.image_data is not None:
                from PIL import Image
                drawn = Image.fromarray(canvas.image_data.astype("uint8")).convert("RGB")
                _predict_and_show(drawn, recognizer)


def page_performance() -> None:
    st.title("Model Performance")
    if not config.TEST_METRICS_FILE.exists():
        st.error("No evaluation results yet. Run `python train.py` first.")
        return

    metrics = json.loads(config.TEST_METRICS_FILE.read_text())
    meta = json.loads(config.METADATA_FILE.read_text()) if config.METADATA_FILE.exists() else {}

    st.markdown(f"**Selected model:** {meta.get('model_name', 'unknown')}  \n"
                f"**Parameters:** {meta.get('best_parameters_readable', '-')}  \n"
                f"**Trained on:** {meta.get('training_samples', 0):,} images, "
                f"{meta.get('trained_on', '')}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test accuracy", f"{metrics['accuracy']:.2%}")
    c2.metric("Macro precision", f"{metrics['precision_macro']:.2%}")
    c3.metric("Macro recall", f"{metrics['recall_macro']:.2%}")
    c4.metric("Errors", f"{metrics['n_errors']} / {metrics['n_test_samples']:,}")

    if config.SEARCH_RESULTS_FILE.exists():
        st.subheader("Model search results")
        st.caption("Every candidate model and setting tried, ranked by cross-validation accuracy.")
        st.dataframe(pd.read_csv(config.SEARCH_RESULTS_FILE), hide_index=True,
                     width="stretch")

    figures = [("Model comparison", "model_comparison.png"),
               ("Confusion matrix", "confusion_matrix.png"),
               ("Accuracy per digit", "per_class_accuracy.png"),
               ("Misclassified examples", "misclassified_examples.png")]
    for title, filename in figures:
        path = config.REPORTS_DIR / filename
        if path.exists():
            st.subheader(title)
            st.image(str(path))

    if config.CLASS_REPORT_FILE.exists():
        st.subheader("Classification report")
        st.dataframe(pd.read_csv(config.CLASS_REPORT_FILE), hide_index=True,
                     width="stretch")


def page_about() -> None:
    st.title("About the methodology")
    st.markdown("""
**Pipeline**

1. **Dataset handling:** MNIST is loaded once and cached. It is inspected (shape, pixel range,
   label distribution), checked (missing values, duplicates, invalid labels), scaled to 0-1 with
   NumPy and organised with Pandas.
2. **Model search:** K-Nearest Neighbors, Logistic Regression, Support Vector Machine and Random
   Forest are compared with 3-fold cross-validated grid search. PCA (50 components) is part of
   the search for the distance-based models. The best model is selected automatically.
3. **Training:** the selected model is retrained on 55,000 images and checked on 5,000
   validation images.
4. **Evaluation:** accuracy, precision, recall, F1, confusion matrix and per-digit accuracy on the
   10,000 untouched test images.
5. **Prediction:** an uploaded image goes through grayscale conversion, background inversion,
   noise reduction, background removal, cropping, resizing to a 20x20 box and centring on a
   28x28 canvas, so that it matches the MNIST format.

**Object-oriented design:** `DatasetLoader`, `ImagePreprocessor`, `ModelSearch`,
`DigitRecognizer` and `ModelEvaluator`, each in its own module under `src/`.

**Limitations**
- One digit per image only; images with several digits are not segmented.
- Accuracy drops for blurry photos, very thin or faint strokes, strong shadows or busy backgrounds.
- MNIST contains mostly Western-style handwriting, so unusual writing styles may be misread.

**Future work:** a convolutional neural network, multi-digit recognition with segmentation,
and data augmentation with rotated or shifted digits.
""")


PAGES = {
    "Home": page_home,
    "Dataset Explorer": page_dataset,
    "Predict Digit": page_predict,
    "Model Performance": page_performance,
    "About": page_about,
}

choice = st.sidebar.radio("Navigate", list(PAGES))
st.sidebar.markdown("---")
st.sidebar.caption("COMP-212L Semester Project\nBS AI, Section Yellow")
PAGES[choice]()
