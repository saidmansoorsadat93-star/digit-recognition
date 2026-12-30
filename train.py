"""Full training pipeline: load -> inspect -> check -> scale -> model search -> train -> evaluate -> save.

Usage:
    python train.py            # full run (search on 10,000 samples, final model on 55,000)
    python train.py --quick    # fast run on small subsets, for testing the pipeline
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np

from src import config
from src.dataset_loader import DatasetLoader
from src.digit_recognizer import DigitRecognizer
from src.evaluator import ModelEvaluator
from src.model_search import ModelSearch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the handwritten digit recognition model.")
    parser.add_argument("--quick", action="store_true", help="use small subsets for a fast test run")
    parser.add_argument("--n-jobs", type=int, default=-1, help="CPU cores to use (-1 = all)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    log = logging.getLogger("train")
    np.random.seed(config.RANDOM_SEED)
    t0 = time.perf_counter()

    # 1. Load
    log.info("STEP 1/7  Loading MNIST")
    loader = DatasetLoader()
    loader.load()

    # 2. Inspect
    log.info("STEP 2/7  Inspecting the data")
    info = loader.inspect()
    log.info("Pixel range %d-%d, %d samples", info["pixel_min"], info["pixel_max"], info["n_samples"])
    log.info("Label distribution:\n%s", loader.label_distribution().to_string(index=False))
    loader.plot_samples(save_path=config.REPORTS_DIR / "sample_digits.png")

    # 3. Check
    log.info("STEP 3/7  Checking data quality")
    checks = loader.check_data()
    if not checks["passed"]:
        raise SystemExit(f"Data checks failed: {checks}")

    # 4. Scale and split
    log.info("STEP 4/7  Scaling pixels to 0-1 and splitting")
    data = loader.split()
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    log.info("Train %s | Validation %s | Test %s", X_train.shape, X_val.shape, X_test.shape)

    search_size = config.QUICK_SUBSET_SIZE if args.quick else config.SEARCH_SUBSET_SIZE
    X_search, y_search = loader.stratified_subset(X_train, y_train, search_size)
    if args.quick:
        X_train, y_train = loader.stratified_subset(X_train, y_train, config.QUICK_SUBSET_SIZE * 2)
        X_test, y_test = X_test[:2000], y_test[:2000]

    # 5. Model search
    log.info("STEP 5/7  Model search on %d samples (%d-fold CV)", len(y_search), config.CV_FOLDS)
    searcher = ModelSearch(n_jobs=args.n_jobs, quick=args.quick)
    outcome = searcher.run(X_search, y_search)
    searcher.save_results(outcome)
    log.info("Model search results:\n%s", outcome.results.to_string(index=False))

    # 6. Train the best model on the full training set
    log.info("STEP 6/7  Training best model (%s) on %d samples", outcome.best_name, len(y_train))
    recognizer = DigitRecognizer(outcome.best_pipeline, outcome.best_name, outcome.best_params)
    recognizer.fit(X_train, y_train)
    val_acc = float((recognizer.predict(X_val) == y_val).mean())
    log.info("Validation accuracy: %.4f", val_acc)

    # 7. Evaluate on the untouched test set and save
    log.info("STEP 7/7  Evaluating on the test set")
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate(recognizer, X_test, y_test, outcome.results)
    recognizer.save(extra={
        "best_parameters_readable": searcher.describe_params(outcome.best_params),
        "cv_accuracy": round(outcome.best_cv_accuracy, 4),
        "validation_accuracy": round(val_acc, 4),
        "test_accuracy": metrics["accuracy"],
        "training_samples": int(len(y_train)),
        "quick_run": args.quick,
    })

    log.info("=" * 60)
    log.info("Best model      : %s", outcome.best_name)
    log.info("Parameters      : %s", searcher.describe_params(outcome.best_params))
    log.info("Test accuracy   : %.4f", metrics["accuracy"])
    log.info("Macro F1        : %.4f", metrics["f1_macro"])
    log.info("Total time      : %.1f s", time.perf_counter() - t0)
    log.info("Run the app with: streamlit run app.py")


if __name__ == "__main__":
    main()
