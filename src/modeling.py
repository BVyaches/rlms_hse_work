"""CPU classifiers and aggregate evaluation for the 2016 cohort."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.cohort import FEATURES

SEED = 42
CATEGORICAL = ["h5", "diplom"]
NUMERIC = [name for name in FEATURES if name not in CATEGORICAL]


class GaussianRBF(TransformerMixin, BaseEstimator):
    """A Gaussian hidden layer with centers estimated from standardized train X."""

    def fit(self, X, y=None):
        centers = KMeans(n_clusters=32, n_init=1, max_iter=100, random_state=SEED).fit(X)
        # Keep centers supported by at least five training observations.
        supported = np.bincount(centers.labels_, minlength=32) >= 5
        self.centers_ = centers.cluster_centers_[supported]
        spacing = euclidean_distances(self.centers_)
        np.fill_diagonal(spacing, np.inf)
        self.width_ = float(np.median(spacing.min(axis=1)))
        return self

    def transform(self, X):
        check_is_fitted(self, ["centers_", "width_"])
        distance_squared = euclidean_distances(X, self.centers_, squared=True)
        return np.exp(-distance_squared / (2 * self.width_ ** 2))


def make_classifier(name):
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                     OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CATEGORICAL),
    ])
    classifiers = {
        "constant": [DummyClassifier(strategy="prior")],
        "logistic": [LogisticRegression(max_iter=150)],
        "mlp": [MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", early_stopping=True,
                              validation_fraction=0.15, n_iter_no_change=10, max_iter=120,
                              random_state=SEED)],
        "rbf": [GaussianRBF(), LogisticRegression(max_iter=150)],
    }
    return make_pipeline(preprocess, *classifiers[name])


def validation_threshold(y, probability):
    """Maximize balanced accuracy, resolving ties by proximity to 0.5."""
    fpr, tpr, thresholds = roc_curve(y, probability, drop_intermediate=False)
    thresholds[0] = np.nextafter(probability.max(), np.inf)
    balanced = (1 + tpr - fpr) / 2
    if np.isclose(balanced_accuracy_score(y, probability >= 0.5), balanced.max()):
        return 0.5
    best = thresholds[np.isclose(balanced, balanced.max())]
    return float(best[np.argmin(abs(best - 0.5))])


def evaluate(y, probability, threshold):
    prediction = probability >= threshold
    cells = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    # Suppress the full matrix if the margins could reveal a small nonempty cell.
    visible = [None] * 4 if ((cells > 0) & (cells < 5)).any() else cells.tolist()
    return {
        "n": len(y), "prevalence": float(y.mean()), "threshold": threshold,
        "pr_auc_ap": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "brier": float(brier_score_loss(y, probability)),
        **dict(zip(("tn", "fp", "fn", "tp"), visible)),
    }


def calibration_points(y, probability):
    """Ten fixed probability bins, with small nonempty cells suppressed."""
    groups = np.searchsorted(np.linspace(0, 1, 11)[1:-1], probability, side="right")
    points = []
    for group in range(10):
        inside = groups == group
        n = int(inside.sum())
        positives = int(y[inside].sum())
        if n >= 5 and all(count == 0 or count >= 5 for count in (positives, n - positives)):
            points.append([float(probability[inside].mean()), positives / n])
    return points
