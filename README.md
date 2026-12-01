# DMOIT

An installable PyTorch implementation of **D**enoised **M**ulti-**O**mics **I**ntegration with **T**ransformer attention, based on [Liu and Park (2024), *Frontiers in Genetics*](https://doi.org/10.3389/fgene.2024.1488683).

## What is included

- GAIN-style imputation of missing values, preserving observed entries.
- Bootstrap variance feature selection, fitted separately per omics.
- One attention branch per omics plus a branch over their raw concatenation.
- Training and stratified cross-validation with all preprocessing fitted inside each training fold.
- A CSV command-line interface and Python API.

The uploaded 2024 `main` script only contains part of the model training loop. This package reimplements the paper's three modules; it is **not** the exact experiment code or a claim to reproduce published scores. The original script used 2-D tensors with `nn.MultiheadAttention`'s default sequence-first layout, so its attention mixed patients in a batch. This implementation uses batch-first attention over learned tokens, avoiding that error. Learned tokens bound memory usage for high-dimensional omics, but they are an architectural choice that may change results. No TCGA data or pretrained weights are bundled.

## Install

Python 3.10+ is required. From this directory:

```bash
python -m pip install -e .
```

For tests, install `.[test]`. PyTorch's installation may need a platform-specific command from its official documentation for GPU support.

## Input data

Provide one CSV per omics and one labels CSV. The first column is a unique sample ID. **IDs and row order must match exactly across files**; the CLI fails on mismatch. All other omics columns must be numeric. Missing values may be blank or `NaN`. Zeros are treated as real measurements unless you explicitly mark an omics layer with `--missing-zeros`. Use that flag only when zero is known to encode missingness. For CNV, zero usually means neutral copy number and should remain observed.

```text
labels.csv: sample_id,label
mrna.csv:   sample_id,G1,G2,...
met.csv:    sample_id,CpG1,CpG2,...
cnv.csv:    sample_id,C1,C2,...
```

## Cross-validation

```bash
dmoit --labels labels.csv \
  --omics mRNA=mrna.csv --omics MET=met.csv --omics CNV=cnv.csv \
  --features 100 --folds 5 --epochs 50 --output results.json
```

For a small sanity check, add `--imputation median --epochs 2 --folds 2`. With GAIN, `--gain-epochs` controls imputation training. The command prints per-fold accuracy, weighted F1 and probability-based ROC AUC, plus means. For more than two classes, AUC uses one-vs-rest. The CLI does not download or process TCGA data automatically.

## Python API

```python
import pandas as pd
from dmoit import MultiOmicsPreprocessor, fit_model, cross_validate

mrna = pd.read_csv("mrna.csv", index_col=0)
met = pd.read_csv("met.csv", index_col=0)
cnv = pd.read_csv("cnv.csv", index_col=0)
labels = pd.read_csv("labels.csv", index_col=0)["label"]
assert mrna.index.equals(met.index) and mrna.index.equals(cnv.index)
assert mrna.index.equals(labels.index)
omics = {"mRNA": mrna, "MET": met, "CNV": cnv}

folds = cross_validate(omics, labels, epochs=50,
    preprocessor_options={"n_features": 100, "imputation": "gain"})
fitted = fit_model(omics, labels,
    preprocessor=MultiOmicsPreprocessor(n_features=100))
probabilities = fitted.predict_proba(omics)
```

`fit_model` fits on all supplied data and should be used only after model selection. For unbiased performance estimates, use `cross_validate`. Preprocessing retains feature order; supply the same columns in the same order for prediction.

## Method and citation

The paper describes GAIN, ten bootstrap samples for robust feature selection, and separate plus shared multi-head self-attention branches. The package defaults to ten bootstrap samples. The selector's candidate fraction (20%), GAIN network and learned-token projection are implementation choices because the supplied script does not specify them. Model dimensions and training settings are configurable. Published grid search and data preparation are not fully reconstructible from the supplied script. If you use this package in research, cite:

> Liu Z, Park T (2024). DMOIT: denoised multi-omics integration approach based on transformer multi-head self-attention mechanism. *Frontiers in Genetics* 15:1488683. DOI: 10.3389/fgene.2024.1488683.

## License

MIT. Confirm this is the license you want before making the repository public.
