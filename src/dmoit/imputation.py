"""GAIN-style adversarial imputation for bounded continuous features."""

import numpy as np
import torch
from torch import nn


def _mlp(width):
    hidden = max(32, min(256, width * 2))
    return nn.Sequential(nn.Linear(width, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, width // 2), nn.Sigmoid())


class GAINImputer:
    """Fit a GAIN generator and replace only missing values.

    Input should be scaled into [0, 1]. The hint rate and reconstruction term
    follow the GAIN objective; observed entries remain untouched.
    """

    def __init__(self, epochs=100, batch_size=128, hint_rate=0.9,
                 alpha=10.0, learning_rate=1e-3, random_state=42, device="cpu"):
        if epochs < 1 or batch_size < 1 or not 0 < hint_rate < 1 or alpha < 0:
            raise ValueError("invalid GAIN parameters")
        self.epochs, self.batch_size = epochs, batch_size
        self.hint_rate, self.alpha = hint_rate, alpha
        self.learning_rate, self.random_state, self.device = learning_rate, random_state, device

    def fit(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or np.isinf(x).any() or np.isnan(x).all(axis=0).any():
            raise ValueError("GAIN requires a 2-D matrix with observations in every column")
        if np.nanmin(x) < -1e-6 or np.nanmax(x) > 1 + 1e-6:
            raise ValueError("scale GAIN input to [0, 1]")
        self.n_features_in_ = x.shape[1]
        self.medians_ = np.nanmedian(x, axis=0)
        if not np.isnan(x).any():
            self.generator_ = None
            return self
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        d = x.shape[1]
        self.generator_ = _mlp(2 * d).to(self.device)
        discriminator = _mlp(2 * d).to(self.device)
        g_opt = torch.optim.Adam(self.generator_.parameters(), lr=self.learning_rate)
        d_opt = torch.optim.Adam(discriminator.parameters(), lr=self.learning_rate)
        values = torch.tensor(np.nan_to_num(x, nan=0), device=self.device)
        mask = torch.tensor(~np.isnan(x), device=self.device, dtype=torch.float32)
        eps = 1e-8
        for _ in range(self.epochs):
            permutation = rng.permutation(len(x))
            for start in range(0, len(x), self.batch_size):
                idx = permutation[start:start + self.batch_size]
                observed, m = values[idx], mask[idx]
                noise = torch.rand_like(observed)
                corrupted = m * observed + (1 - m) * noise
                hint = m * torch.bernoulli(torch.full_like(m, self.hint_rate))
                generated = self.generator_(torch.cat((corrupted, m), dim=1))
                completed = m * observed + (1 - m) * generated

                d_opt.zero_grad()
                d_pred = discriminator(torch.cat((completed.detach(), hint), dim=1))
                d_loss = -(m * torch.log(d_pred + eps) + (1 - m) * torch.log(1 - d_pred + eps)).mean()
                d_loss.backward()
                d_opt.step()

                g_opt.zero_grad()
                generated = self.generator_(torch.cat((corrupted, m), dim=1))
                completed = m * observed + (1 - m) * generated
                d_pred = discriminator(torch.cat((completed, hint), dim=1))
                missing_count = (1 - m).sum().clamp_min(1)
                observed_count = m.sum().clamp_min(1)
                adversarial = -((1 - m) * torch.log(d_pred + eps)).sum() / missing_count
                reconstruction = (((observed - generated) ** 2) * m).sum() / observed_count
                (adversarial + self.alpha * reconstruction).backward()
                g_opt.step()
        self.generator_.eval()
        return self

    def transform(self, x):
        if not hasattr(self, "n_features_in_"):
            raise RuntimeError("fit GAIN first")
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_ or np.isinf(x).any():
            raise ValueError("input shape or values differ from training data")
        missing = np.isnan(x)
        if not missing.any():
            return x.copy()
        if self.generator_ is None:
            return np.where(missing, self.medians_, x)
        m = torch.tensor(~missing, device=self.device, dtype=torch.float32)
        values = torch.tensor(np.nan_to_num(x, nan=0), device=self.device)
        # Fixed median fill gives repeatable inference; training uses random noise.
        fill = torch.tensor(self.medians_, device=self.device).expand_as(values)
        with torch.no_grad():
            generated = self.generator_(torch.cat((m * values + (1 - m) * fill, m), dim=1))
        return np.where(missing, generated.cpu().numpy(), x)

    def fit_transform(self, x):
        return self.fit(x).transform(x)
