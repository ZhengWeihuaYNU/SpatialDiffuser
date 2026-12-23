# SpatialDiffuser

Source code of **SpatialDiffuser**: reconstructing spatial information of dissociated single-cell transcriptomes with Laplacian positional embeddings and conditional diffusion models.

## Overview

SpatialDiffuser reconstructs the spatial coordinates of dissociated single-cell transcriptomes using a spatial transcriptomics (ST) section as reference. Instead of regressing 2D coordinates directly, it learns the **Laplacian positional encodings** of the spot adjacency graph and generates them with a **conditional diffusion model** conditioned on shared expression embeddings.

## Requirements

- python --- 3.11
- torch --- 2.1.0
- numpy --- 1.24.4
- pandas --- 2.2.3
- scikit-learn --- 1.9.0
- scanpy --- 1.11.5
- scipy --- 1.13.1
- tqdm --- 4.66.1
- einops --- 0.8.0
- timm --- 1.0.11
- matplotlib --- 3.x

Install with:

```bash
pip install -r requirements.txt
```

> `ray` is only required by `cdiff_train.py` (an unused helper); it is not needed to run `main.py`.

## Data

Datasets and trained model weights are **not included in this repository** due to file size.

### Mouse embryo SeqFISH dataset

The example in `main.py` uses the mouse-embryo SeqFISH dataset from Lohoff et al., *Nature Biotechnology* (2022), available from the original publication. Prepare two CSV files in the repository root (or pass custom paths via `--counts` and `--metadata`):

- `counts.csv` --- cell-by-gene count matrix, with cell barcodes as rows and gene symbols as columns (first row = gene names, first column = cell IDs).
- `metadata.csv` --- per-cell metadata indexed by the same cell IDs, containing `embryo`, `z` (section index), `x_global` / `y_global` (coordinates), and `celltype_mapped_refined` (cell-type annotation).

Other datasets used in the paper (DLPFC Visium, MTG MERFISH/SMART-seq, scDLPFC) are publicly available from their original publications; the same `scd()` interface applies after converting them into `AnnData` objects with `.obsm["spatial"]` for the reference section.

### Pretrained weights

`main.py` trains the encoder and decoder from scratch and saves `best_encoder.pkl` and `best_decoder.pkl` in the working directory.

`infer_only.py` performs inference from pretrained checkpoints and expects:

- `best_encoder_embryo2_260524.pkl`
- `best_decoder_embryo2_260524.pkl`

Place these files alongside `infer_only.py` (contact the authors if you need a copy), or run `main.py` to train your own.

## Usage

Train and evaluate on the mouse-embryo example (embryo1 z=2 as spatial reference, embryo1 z=5 as query):

```bash
python main.py
```

If your data files are stored elsewhere:

```bash
python main.py --counts /path/to/counts.csv --metadata /path/to/metadata.csv
```

Other examples:

```bash
# Cross-embryo reconstruction (embryo1 z2 reference -> embryo2 z5 query)
python main.py --query-embryo embryo2

# Quick smoke test (few epochs and sampling steps)
python main.py --enc-epoch 5 --dec-epoch 5 --finetune-epochs 2 --sample-steps 50
```

The device is selected automatically: `cuda` if a GPU is available, otherwise `cpu`. Run `python main.py --help` for the full list of options.

Inference only (requires pretrained checkpoints and the data files):

```bash
python infer_only.py
```

## Package layout

| File | Role |
| --- | --- |
| `main.py` | command-line entry point for training and evaluation |
| `infer_only.py` | inference from pretrained checkpoints |
| `spatialdiffuser.py` | main `scd()` training + inference pipeline |
| `dual_head_transformer.py` | shared encoder (dual-head Transformer) |
| `cdiff_model.py` | conditional diffusion decoder (`DiT_cdiff`) |
| `cdiff_scheduler.py` | diffusion noise scheduler |
| `cdiff_train.py` | diffusion training helper (`ray`-dependent, unused by `main.py`) |
| `decoder.py` / `block.py` | decoder building blocks |
| `sampler.py` | reverse-process sampling |
| `mmd.py` | Maximum Mean Discrepancy loss |
| `utils.py` | utility functions (graph Laplacian PE, loaders, etc.) |
| `__init__.py` | package exports (`scd`) |

## Citation

If you use this code, please cite the SpatialDiffuser manuscript (in preparation).

## License

Released under the MIT License. See [LICENSE](LICENSE).
