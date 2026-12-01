import numpy as np
import pandas as pd
import pytest
import torch

from dmoit import DMOITClassifier, ModelConfig, MultiOmicsPreprocessor, RobustFeatureSelector
from dmoit.cli import load_csvs
from dmoit.imputation import GAINImputer
from dmoit.training import cross_validate


def test_attention_does_not_mix_samples():
    torch.manual_seed(3)
    model = DMOITClassifier((4, 3), config=ModelConfig(embed_dim=8, num_heads=2,
                              num_blocks=1, num_tokens=3, dense_dim=16, dropout=0)).eval()
    a, b = torch.randn(4, 4), torch.randn(4, 3)
    with torch.no_grad():
        batch = model((a, b))
        alone = model((a[:1], b[:1]))
    torch.testing.assert_close(batch[:1], alone, atol=1e-6, rtol=1e-6)


def test_selector_is_deterministic_and_retains_shape():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(20, 5))
    x[:, 4] *= 20
    a = RobustFeatureSelector(2, n_bootstraps=10, random_state=7).fit(x)
    b = RobustFeatureSelector(2, n_bootstraps=10, random_state=7).fit(x)
    np.testing.assert_array_equal(a.indices_, b.indices_)
    assert 4 in a.indices_
    assert a.transform(x).shape == (20, 2)


def test_preprocessor_preserves_real_zeros_and_uses_training_statistics():
    train = {"mRNA": np.array([[0., 1., np.nan], [2., 2., 3.], [4., 3., 5.]]),
             "CNV": np.array([[0., 1.], [1., 0.], [-1., 1.]])}
    prep = MultiOmicsPreprocessor(n_features=3, imputation="median").fit(train)
    result = prep.transform(train)
    assert result["CNV"].shape == (3, 2)
    assert np.isfinite(result["mRNA"]).all()
    assert result["mRNA"][0, 0] == 0
    assert result["CNV"][0, 0] == 0.5  # neutral CNV remains observed before scaling
    with pytest.raises(ValueError):
        prep.transform({"mRNA": np.zeros((3, 4)), "CNV": train["CNV"]})


def test_preprocessor_rejects_reordered_dataframe_columns():
    a = pd.DataFrame({"A": [1., 2., 3.], "B": [4., 5., 6.]})
    b = pd.DataFrame({"C": [0., 1., -1.]})
    prep = MultiOmicsPreprocessor(n_features=2, imputation="median").fit({"a": a, "b": b})
    with pytest.raises(ValueError, match="feature names or order"):
        prep.transform({"a": a[["B", "A"]], "b": b})


def test_gain_changes_only_missing_values():
    x = np.array([[0.1, np.nan], [0.3, 0.4], [0.5, 0.8]], dtype=np.float32)
    filled = GAINImputer(epochs=2, batch_size=3).fit_transform(x)
    np.testing.assert_array_equal(filled[~np.isnan(x)], x[~np.isnan(x)])
    assert np.isfinite(filled).all()


def test_csv_loader_rejects_misaligned_samples(tmp_path):
    labels = tmp_path / "labels.csv"
    omics = tmp_path / "omics.csv"
    pd.DataFrame({"sample_id": ["A", "B"], "label": [0, 1]}).to_csv(labels, index=False)
    pd.DataFrame({"sample_id": ["B", "A"], "x": [1, 2]}).to_csv(omics, index=False)
    with pytest.raises(ValueError, match="sample IDs"):
        load_csvs(str(labels), [f"mRNA={omics}"], "label")


def test_cross_validation_runs_with_fold_local_preprocessing():
    rng = np.random.default_rng(10)
    y = np.array([0, 1] * 6)
    x = rng.random((12, 4))
    x[0, 1] = np.nan
    rows = cross_validate({"mRNA": x, "MET": rng.random((12, 3))}, y,
                          n_splits=2, epochs=1, batch_size=6,
                          model_config=ModelConfig(8, 2, 1, 2, 16, 0),
                          preprocessor_options={"n_features": 3, "imputation": "median"})
    assert len(rows) == 2
    assert all(0 <= row["accuracy"] <= 1 for row in rows)
    assert sum(row["n_valid"] for row in rows) == 12
