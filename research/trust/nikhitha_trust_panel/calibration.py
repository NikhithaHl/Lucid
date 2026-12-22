
"""Temperature scaling for Lucid Trust Signals."""

import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
TEMPERATURE_PATH = (
    ROOT / "trust_artifacts" / "calibration" / "temperature.json"
)

EXPECTED_CHECKPOINT_SHA256 = (
    "040dca03ae91682de538f824339264162afbc741423265b6452a66081997a510"
)


def load_temperature():
    """Load temperature and verify its approved checkpoint hash."""

    if not TEMPERATURE_PATH.is_file():
        raise FileNotFoundError("Temperature calibration artifact is missing")

    metadata = json.loads(
        TEMPERATURE_PATH.read_text(encoding="utf-8")
    )

    temperature = metadata.get("T")

    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("Invalid calibration temperature")

    if metadata.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Calibration checkpoint hash mismatch")

    if metadata.get("fit_on") != "kermany_val":
        raise ValueError("Temperature must be fitted on validation data")

    return float(temperature), {
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "fit_on": metadata["fit_on"],
        "split_hash_verified": False,
        "preprocessing_version_verified": False,
    }


def calibrate_logits(logits, temperature):
    """Apply temperature scaling to raw model logits."""

    values = np.asarray(logits, dtype=np.float64)

    if values.ndim == 1:
        values = values[None, :]

    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("Expected logits with shape (N, 2)")

    if not np.isfinite(values).all():
        raise ValueError("Logits contain invalid values")

    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("Temperature must be positive and finite")

    scaled = values / temperature
    scaled -= np.max(scaled, axis=1, keepdims=True)

    exponentials = np.exp(scaled)
    probabilities = exponentials / np.sum(
        exponentials, axis=1, keepdims=True
    )

    return probabilities
