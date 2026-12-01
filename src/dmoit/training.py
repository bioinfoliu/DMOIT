"""Leakage-safe training and cross-validation helpers."""

from collections.abc import Mapping
from dataclasses import dataclass
import random
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .model import DMOITClassifier, ModelConfig
from .preprocessing import MultiOmicsPreprocessor, _array


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _validate(omics, labels):
    if len(omics) < 2:
        raise ValueError("provide at least two omics matrices")
    if isinstance(labels, pd.Series) and all(isinstance(v, pd.DataFrame) for v in omics.values()):
        if any(not v.index.equals(labels.index) for v in omics.values()):
            raise ValueError("omics sample IDs and order must match labels")
    matrices = {name: _array(value, name) for name, value in omics.items()}
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) != len(next(iter(matrices.values()))):
        raise ValueError("labels must be a 1-D array aligned to omics rows")
    if any(len(x) != len(y) for x in matrices.values()):
        raise ValueError("omics rows are not aligned")
    if len(np.unique(y)) < 2:
        raise ValueError("at least two classes are required")
    return matrices, y


def _tensors(matrices, names, device):
    return tuple(torch.as_tensor(matrices[name], dtype=torch.float32, device=device) for name in names)


@dataclass
class FittedDMOIT:
    model: DMOITClassifier
    preprocessor: MultiOmicsPreprocessor
    classes: np.ndarray
    names: tuple[str, ...]
    device: str

    def predict_proba(self, omics: Mapping[str, object], batch_size: int = 256):
        prepared = self.preprocessor.transform(omics)
        n = len(next(iter(prepared.values())))
        self.model.eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, n, batch_size):
                batch = _tensors({name: prepared[name][start:start + batch_size]
                                  for name in self.names}, self.names, self.device)
                outputs.append(self.model(batch).softmax(dim=1).cpu().numpy())
        return np.concatenate(outputs, axis=0)

    def predict(self, omics):
        return self.classes[self.predict_proba(omics).argmax(axis=1)]


def fit_model(omics: Mapping[str, object], labels, *,
              model_config: ModelConfig | None = None,
              preprocessor: MultiOmicsPreprocessor | None = None,
              epochs: int = 50, batch_size: int = 64, learning_rate: float = 1e-3,
              seed: int = 42, device: str | None = None) -> FittedDMOIT:
    matrices, y = _validate(omics, labels)
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("invalid training parameters")
    classes, targets = np.unique(y, return_inverse=True)
    seed_everything(seed)
    preprocessor = preprocessor or MultiOmicsPreprocessor(random_state=seed)
    # Retain DataFrame feature names so inference can reject reordered columns.
    fit_input = {name: value if isinstance(value, pd.DataFrame) else matrices[name]
                 for name, value in omics.items()}
    prepared = preprocessor.fit_transform(fit_input)
    names = tuple(prepared)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = DMOITClassifier([prepared[name].shape[1] for name in names],
                            len(classes), model_config).to(device)
    x = _tensors(prepared, names, device)
    target = torch.as_tensor(targets, dtype=torch.long, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        model.train()
        for ids in np.array_split(rng.permutation(len(y)), max(1, int(np.ceil(len(y) / batch_size)))):
            optimizer.zero_grad()
            logits = model(tuple(part[ids] for part in x))
            loss = torch.nn.functional.cross_entropy(logits, target[ids])
            loss.backward()
            optimizer.step()
    return FittedDMOIT(model, preprocessor, classes, names, device)


def predict_proba(fitted: FittedDMOIT, omics):
    return fitted.predict_proba(omics)


def cross_validate(omics: Mapping[str, object], labels, *, n_splits: int = 5,
                   model_config: ModelConfig | None = None,
                   preprocessor_options: dict | None = None,
                   epochs: int = 50, batch_size: int = 64,
                   learning_rate: float = 1e-3, seed: int = 42,
                   device: str | None = None):
    """Return per-fold metrics. All preprocessing is fitted within each fold."""
    matrices, y = _validate(omics, labels)
    if n_splits < 2 or np.min(np.unique(y, return_counts=True)[1]) < n_splits:
        raise ValueError("each class must have at least n_splits samples")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    results = []
    for fold, (train, valid) in enumerate(splitter.split(np.zeros(len(y)), y), 1):
        train_data = {name: x[train] for name, x in matrices.items()}
        valid_data = {name: x[valid] for name, x in matrices.items()}
        fitted = fit_model(train_data, y[train], model_config=model_config,
                           preprocessor=MultiOmicsPreprocessor(**(preprocessor_options or {})),
                           epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
                           seed=seed + fold, device=device)
        probability = fitted.predict_proba(valid_data)
        predicted = fitted.classes[probability.argmax(axis=1)]
        row = {"fold": fold, "n_train": len(train), "n_valid": len(valid),
               "accuracy": float(accuracy_score(y[valid], predicted)),
               "weighted_f1": float(f1_score(y[valid], predicted, average="weighted", zero_division=0))}
        try:
            if len(fitted.classes) == 2:
                row["roc_auc"] = float(roc_auc_score(y[valid] == fitted.classes[1], probability[:, 1]))
            else:
                row["roc_auc"] = float(roc_auc_score(y[valid], probability, labels=fitted.classes,
                                                      multi_class="ovr", average="weighted"))
        except ValueError:
            row["roc_auc"] = None
        results.append(row)
    return results
