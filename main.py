"""SpatialDiffuser: reconstruct spatial coordinates of scRNA-seq data.

Trains SpatialDiffuser on a spatial reference section and reconstructs the
spatial positions of a query (single-cell) section, then prints the mean
Euclidean distance between the reconstructed and true positions.

All key settings are configurable from the command line, e.g.:

    # 同胚胎 embryo1（z2 参考 -> z5 测试），1000 步采样
    python main.py --ref-embryo embryo1 --ref-z 2 --query-embryo embryo1 --query-z 5

    # 跨胚胎（embryo1 z2 参考 -> embryo2 z5 测试）
    python main.py --query-embryo embryo2

    # 快速冒烟（少量 epoch + 少量采样步数）
    python main.py --enc-epoch 5 --dec-epoch 5 --finetune-epochs 2 --sample-steps 50
"""

import argparse
import os

os.environ["OMP_NUM_THREADS"] = "1"

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scanpy as sc
import torch

from spatialdiffuser import scd


def preprocess_embryo(
    counts_path,
    metadata_path,
    ref_embryo,
    ref_z,
    query_embryo,
    query_z,
):
    """Load and preprocess the mouse-embryo SeqFISH dataset.

    The reference (spatial) set is one section of one embryo; the query
    (dissociated single-cell) set is a section whose coordinates are held out
    for evaluation.
    """
    counts = pd.read_csv(counts_path, index_col=0)
    metadata = pd.read_csv(metadata_path, index_col=0)

    ref_mask = (
        (metadata["embryo"] == ref_embryo)
        & (metadata["z"] == ref_z)
        & (metadata["celltype_mapped_refined"] != "Low quality")
    )
    query_mask = (
        (metadata["embryo"] == query_embryo)
        & (metadata["z"] == query_z)
        & (metadata["celltype_mapped_refined"] != "Low quality")
    )

    st_counts = counts.loc[metadata[ref_mask].index, :].values
    st_metadata = metadata.loc[ref_mask, :]
    sp_coor = metadata.loc[ref_mask, ["x_global", "y_global"]].values

    sc_counts = counts.loc[metadata[query_mask].index, :].values
    sc_metadata = metadata.loc[query_mask, :]

    adata = sc.AnnData(sc_counts, obs=sc_metadata)
    # This dataset has very few genes, so HVG selection is omitted.
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)

    st_adata = sc.AnnData(st_counts)
    sc.pp.normalize_total(st_adata)
    sc.pp.log1p(st_adata)

    adata.var_names = counts.columns
    st_adata.var_names = counts.columns

    adata.obsm["spatial"] = sc_metadata[["x_global", "y_global"]].values
    st_adata.obsm["spatial"] = sp_coor
    st_adata.obs = st_metadata

    return adata, st_adata


def build_param_dict(scdata, args, device):
    """Build the parameter dictionary for :func:`scd`."""
    net_params = {
        "in_dim": scdata.shape[1],
        "hidden_dim": 128,
        "out_dim": 64,
        "num_heads": 16,
        "attn_drop": 0.0,
        "add_drop": 0.0,
        "dropout": 0.0,
        "num_layers": 4,
        # final_embed must match the decoder's cond_size
        "num_clusters": len(scdata.obs["celltype_mapped_refined"].unique()),
    }

    return {
        "device": device,
        "adj_quantile": args.adj_quantile,
        "pos_enc_num": args.pos_enc_num,
        "n_components": args.n_components,
        "sc_batch_size": args.sc_batch_size,
        "st_batch_size": args.st_batch_size,
        "best_enc_path": args.enc_path,
        "best_dec_path": args.dec_path,
        "enc_epoch": args.enc_epoch,
        "weight_dict": {
            "recon_weight": args.recon_weight,
            "kl_weight": args.kl_weight,
            "mmd_weight": args.mmd_weight,
            "diff_weight": 1.0,
        },
        "net_params": net_params,
        "dec_depth": args.dec_depth,
        "dec_epoch": args.dec_epoch,
        "dec_batch_size": args.dec_batch_size,
        "pretrain_epochs": args.pretrain_epochs,
        "finetune_epochs": args.finetune_epochs,
        "sample_steps": args.sample_steps,   # 传给 scd 的推理采样步数
        "output_path": args.output_path,
        "le_path": args.le_path,
    }


def parse_args():
    p = argparse.ArgumentParser(description="SpatialDiffuser 空间重建")

    # 数据
    p.add_argument("--counts", default="counts.csv")
    p.add_argument("--metadata", default="metadata.csv")

    # 参考 / 查询切片
    p.add_argument("--ref-embryo", default="embryo1")
    p.add_argument("--ref-z", type=int, default=2)
    p.add_argument("--query-embryo", default="embryo1")
    p.add_argument("--query-z", type=int, default=5)

    # 设备
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])

    # 超参
    p.add_argument("--adj-quantile", type=float, default=0.25)
    p.add_argument("--pos-enc-num", type=int, default=20)
    p.add_argument("--n-components", type=int, default=128)
    p.add_argument("--sc-batch-size", type=int, default=512)
    p.add_argument("--st-batch-size", type=int, default=512)

    # 训练 epoch
    p.add_argument("--enc-epoch", type=int, default=500)
    p.add_argument("--dec-epoch", type=int, default=1000)
    p.add_argument("--pretrain-epochs", type=int, default=250)
    p.add_argument("--finetune-epochs", type=int, default=100)
    p.add_argument("--dec-depth", type=int, default=4)
    p.add_argument("--dec-batch-size", type=int, default=256)

    # 损失权重
    p.add_argument("--recon-weight", type=float, default=1.0)
    p.add_argument("--kl-weight", type=float, default=0.1)
    p.add_argument("--mmd-weight", type=float, default=0.1)

    # 采样步数（推理）
    p.add_argument("--sample-steps", type=int, default=1000)

    # 输出路径
    p.add_argument("--enc-path", default="best_encoder.pkl")
    p.add_argument("--dec-path", default="best_decoder.pkl")
    p.add_argument("--output-path", default="spdtest_result.csv")
    p.add_argument("--le-path", default="le_result.csv")

    return p.parse_args()


def evaluate(args):
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    scdata, stdata = preprocess_embryo(
        counts_path=args.counts,
        metadata_path=args.metadata,
        ref_embryo=args.ref_embryo,
        ref_z=args.ref_z,
        query_embryo=args.query_embryo,
        query_z=args.query_z,
    )
    print(f"Reference ({args.ref_embryo} z{args.ref_z}): {stdata.n_obs} cells")
    print(f"Query ({args.query_embryo} z{args.query_z}): {scdata.n_obs} cells")

    param_dict = build_param_dict(scdata, args, device)
    scd(scdata, stdata, param_dict)

    pred_coor = pd.read_csv(param_dict["output_path"], sep=",").values
    real_coor = scdata.obs[["x_global", "y_global"]].values

    res = real_coor - pred_coor
    mean_dist = np.mean(np.sqrt(res[:, 0] ** 2 + res[:, 1] ** 2))
    print("=" * 60)
    print(f"平均欧氏距离 = {mean_dist:.6f}")
    print("=" * 60)
    return mean_dist


if __name__ == "__main__":
    evaluate(parse_args())
