"""Train and save the scikit-learn spectral classifier."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from segregator.data.collector import SampleRecord


def train_spectral_model(
    train_records: list[SampleRecord],
    output_path: str | Path = "models/spectral_classifier.joblib",
    random_state: int = 42,
) -> Pipeline:
    """Train a StandardScaler + RandomForestClassifier on 18-channel spectra."""
    X = np.array([r.spectrum for r in train_records], dtype=np.float32)
    y = np.array([r.label for r in train_records])

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=random_state)),
    ])
    pipe.fit(X, y)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out)
    return pipe
