"""GUI-facing wrapper around the shared TFLite evaluation utilities.

The implementation lives in the project-root ``model_test.py`` module so
that CLI and GUI evaluation always share the same behaviour.
"""

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from model_test import (  # noqa: E402,F401
    BATCH_SIZE,
    MODEL_PATH,
    TEST_DIR,
    compute_accuracies,
    evaluate_dataset,
    load_interpreter,
    main,
    plot_class_accuracies,
    predict_batch,
    preprocess_image,
)

__all__ = [
    "BATCH_SIZE",
    "MODEL_PATH",
    "TEST_DIR",
    "compute_accuracies",
    "evaluate_dataset",
    "load_interpreter",
    "main",
    "plot_class_accuracies",
    "predict_batch",
    "preprocess_image",
]
