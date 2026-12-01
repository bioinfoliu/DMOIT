"""Training-only preprocessing and bootstrap variance selection."""

from collections.abc import Mapping
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .imputation import GAINImputer


def _array(value, name):
    x = value.to_numpy(dtype=float) if isinstance(value, pd.DataFrame) else np.asarray(value, dtype=float)
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError(f"{name} must be a nonempty 2-D matrix")
    if np.isinf(x).any():
        raise ValueError(f"{name} contains infinity")
    return x


class RobustFeatureSelector:
    """Rank features by bootstrap top-variance frequency, then mean variance."""

    def __init__(self, n_features: int, n_bootstraps: int = 10, candidate_fraction: float = 0.2,
                 random_state: int = 42):
        if n_features < 1 or n_bootstraps < 1 or not 0 < candidate_fraction <= 1:
            raise ValueError("invalid feature selection parameters")
        self.n_features = n_features
        self.n_bootstraps = n_bootstraps
        self.candidate_fraction = candidate_fraction
        self.random_state = random_state

    def fit(self, x):
        x = _array(x, "x")
        if np.isnan(x).any():
            raise ValueError("impute missing values before feature selection")
        n, p = x.shape
        k = min(self.n_features, p)
        candidate_count = min(p, max(k, int(np.ceil(p * self.candidate_fraction))))
        rng = np.random.default_rng(self.random_state)
        counts = np.zeros(p, dtype=int)
        variance_sum = np.zeros(p, dtype=float)
        for _ in range(self.n_bootstraps):
            sample = x[rng.integers(0, n, size=n)]
            variance = np.var(sample, axis=0)
            variance_sum += variance
            # Stable tie-breaking by original feature position.
            ranked = np.lexsort((np.arange(p), -variance))
            counts[ranked[:candidate_count]] += 1
        ranking = np.lexsort((np.arange(p), -variance_sum, -counts))
        self.indices_ = np.sort(ranking[:k])
        self.selection_frequency_ = counts / self.n_bootstraps
        self.n_features_in_ = p
        return self

    def transform(self, x):
        if not hasattr(self, "indices_"):
            raise RuntimeError("fit the selector first")
        x = _array(x, "x")
        if x.shape[1] != self.n_features_in_:
            raise ValueError("feature count differs from training data")
        return x[:, self.indices_]

    def fit_transform(self, x):
        return self.fit(x).transform(x)


class MultiOmicsPreprocessor:
    """Fit scaling, optional GAIN, and RFS separately for each omics matrix.

    Pass explicit ``missing_zeros`` names only when zero is known to encode a
    missing value. Structural zeros are preserved by default.
    """

    def __init__(self, n_features: int | Mapping[str, int] = 100,
                 n_bootstraps: int = 10, imputation: str = "gain",
                 missing_zeros: tuple[str, ...] = (), random_state: int = 42,
                 gain_epochs: int = 100):
        if imputation not in {"gain", "median"}:
            raise ValueError("imputation must be 'gain' or 'median'")
        self.n_features = n_features
        self.n_bootstraps = n_bootstraps
        self.imputation = imputation
        self.missing_zeros = tuple(missing_zeros)
        self.random_state = random_state
        self.gain_epochs = gain_epochs

    def fit(self, omics: Mapping[str, object]):
        if len(omics) < 2:
            raise ValueError("at least two omics matrices are required")
        self.names_ = tuple(omics)
        self.steps_ = {}
        self.columns_ = {}
        n_samples = None
        for name, value in omics.items():
            self.columns_[name] = tuple(value.columns) if isinstance(value, pd.DataFrame) else None
            x = _array(value, name).copy()
            if n_samples is None:
                n_samples = len(x)
            elif len(x) != n_samples:
                raise ValueError("omics matrices must have equal sample counts")
            if name in self.missing_zeros:
                x[x == 0] = np.nan
            keep = ~np.isnan(x).all(axis=0)
            if not keep.any():
                raise ValueError(f"{name} has no observed features")
            x = x[:, keep]
            medians = np.nanmedian(x, axis=0)
            filled = np.where(np.isnan(x), medians, x)
            scaler = MinMaxScaler().fit(filled)
            scaled = scaler.transform(filled)
            scaled[np.isnan(x)] = np.nan
            if self.imputation == "gain" and np.isnan(scaled).any():
                imputer = GAINImputer(epochs=self.gain_epochs, random_state=self.random_state)
                complete = imputer.fit_transform(scaled)
            else:
                imputer = None
                complete = np.where(np.isnan(scaled), np.nanmedian(scaled, axis=0), scaled)
            count = self.n_features[name] if isinstance(self.n_features, Mapping) else self.n_features
            selector = RobustFeatureSelector(count, self.n_bootstraps,
                                             random_state=self.random_state).fit(complete)
            self.steps_[name] = (keep, medians, scaler, imputer, selector)
        return self

    def transform(self, omics: Mapping[str, object]) -> dict[str, np.ndarray]:
        if not hasattr(self, "steps_"):
            raise RuntimeError("fit the preprocessor first")
        if set(omics) != set(self.names_):
            raise ValueError("omics names differ from training data")
        result = {}
        n_samples = None
        for name in self.names_:
            if self.columns_[name] is not None and isinstance(omics[name], pd.DataFrame):
                if tuple(omics[name].columns) != self.columns_[name]:
                    raise ValueError(f"{name} feature names or order differ from training data")
            x = _array(omics[name], name).copy()
            if n_samples is None:
                n_samples = len(x)
            elif len(x) != n_samples:
                raise ValueError("omics matrices must have equal sample counts")
            keep, medians, scaler, imputer, selector = self.steps_[name]
            if x.shape[1] != len(keep):
                raise ValueError(f"{name} feature count differs from training data")
            if name in self.missing_zeros:
                x[x == 0] = np.nan
            x = x[:, keep]
            missing = np.isnan(x)
            scaled = scaler.transform(np.where(missing, medians, x))
            scaled[missing] = np.nan
            complete = imputer.transform(scaled) if imputer else np.where(
                missing, scaler.transform(medians[None, :])[0], scaled)
            result[name] = selector.transform(complete).astype(np.float32)
        return result

    def fit_transform(self, omics):
        return self.fit(omics).transform(omics)
