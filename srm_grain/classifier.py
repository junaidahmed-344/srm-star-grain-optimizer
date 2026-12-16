"""SVM classifier that screens designs before the GA spends effort on them."""
from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def train_classifier(X, y, C: float = 10.0, gamma="scale", cv: int = 5):
    """Fit a scaled RBF-SVM. Returns (model, mean CV accuracy)."""
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=C, gamma=gamma,
                                                class_weight="balanced"))
    acc = cross_val_score(model, X, y, cv=cv).mean()
    model.fit(X, y)
    return model, float(acc)


def save_classifier(model, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_classifier(path):
    return joblib.load(path)
