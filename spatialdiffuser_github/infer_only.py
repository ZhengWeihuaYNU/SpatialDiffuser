"""SpatialDiffuser 纯推理脚本（1000 步采样）。

加载已训练好的 encoder / decoder 权重，对同胚胎测试集（embryo1 z5）
做空间重建，1000 步扩散采样，输出平均欧氏距离。

用法：
    python infer_only.py
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from scipy.spatial.distance import pdist, squareform
from sklearn.preprocessing import MinMaxScaler

from utils import (
    laplacian_positional_encoding,
    sim,
    get_st_loader,
    get_data_loader,
)
from dual_head_transformer import DualHeadTransformerNet
from decoder import Decoder
from cdiff_scheduler import NoiseScheduler
from sampler import sample_cdiff1

# ---------- 配置 ----------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # 有 GPU 用 cuda，否则 cpu
ENC_PATH = "best_encoder_embryo2_260524.pkl"
DEC_PATH = "best_decoder_embryo2_260524.pkl"

REF_EMBRYO = "embryo1"
REF_Z = 2                            # 参考切片（有坐标）
QRY_EMBRYO = "embryo1"
QRY_Z = 5                            # 测试切片（坐标被"抹掉"，用来评估）

ADJ_QUANTILE = 0.25
POS_ENC_NUM = 20
NUM_CLUSTERS = 23                    # embryo1 的细胞类型数

# 模型结构参数（必须与训练时一致）
HIDDEN_DIM = 128
NUM_HEADS = 16
NUM_LAYERS = 4
COND_HIDDEN = 128                   # encoder embedding 维度 = hidden_dim
DEC_HIDDEN = 512
DEC_DEPTH = 4
DEC_HEADS = 8

# 采样配置（1000 步）
DIFFUSION_STEP = 1000
SAMPLE_INTERMEDIATE = 1000          # 1000 步全采样

OUTPUT_CSV = "infer_pred_embryo1.csv"


def main():
    device = DEVICE
    print(f"device = {device}", flush=True)

    # ---------- 加载数据 ----------
    counts = pd.read_csv("counts.csv", index_col=0)
    metadata = pd.read_csv("metadata.csv", index_col=0)

    ref_mask = (
        (metadata["embryo"] == REF_EMBRYO)
        & (metadata["z"] == REF_Z)
        & (metadata["celltype_mapped_refined"] != "Low quality")
    )
    qry_mask = (
        (metadata["embryo"] == QRY_EMBRYO)
        & (metadata["z"] == QRY_Z)
        & (metadata["celltype_mapped_refined"] != "Low quality")
    )

    st_counts = counts.loc[metadata[ref_mask].index, :].values
    st_meta = metadata.loc[ref_mask, :]
    spcoor = metadata.loc[ref_mask, ["x_global", "y_global"]].values

    sc_counts = counts.loc[metadata[qry_mask].index, :].values
    sc_meta = metadata.loc[qry_mask, :]

    adata = sc.AnnData(sc_counts, obs=sc_meta)
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    scdata = pd.DataFrame(adata.X, index=adata.obs_names, columns=adata.var_names)

    stadata = sc.AnnData(st_counts)
    sc.pp.normalize_total(stadata)
    sc.pp.log1p(stadata)
    stadata.var_names = counts.columns
    adata.var_names = counts.columns
    stdata = pd.DataFrame(stadata.X, index=stadata.obs_names, columns=stadata.var_names)

    adata.obsm["spatial"] = sc_meta[["x_global", "y_global"]].values

    X_train = stdata.values
    X_test = scdata.values
    sc_id = np.arange(X_test.shape[0])
    st_id = np.arange(X_train.shape[0])
    print(f"ref cells = {X_train.shape[0]}, query cells = {X_test.shape[0]}", flush=True)

    # ---------- 拉普拉斯位置编码（与训练一致） ----------
    coor_dist = squareform(pdist(spcoor))
    adj_thres = np.quantile(coor_dist, ADJ_QUANTILE)
    adj = np.zeros_like(coor_dist)
    adj[(coor_dist < adj_thres) & (coor_dist > 0)] = 1

    le = laplacian_positional_encoding(adj, POS_ENC_NUM)[1]
    bb = MinMaxScaler()
    le_std = torch.tensor(bb.fit_transform(le) * 2 - 1).to(device)
    coor = le_std.cpu().numpy()
    print(f"lap PE shape = {tuple(le.shape)}", flush=True)

    # ---------- 重建模型并加载权重 ----------
    net_params = {
        "in_dim": X_test.shape[1],
        "hidden_dim": HIDDEN_DIM,
        "out_dim": 64,
        "num_heads": NUM_HEADS,
        "attn_drop": 0.0,
        "add_drop": 0.0,
        "dropout": 0.0,
        "num_layers": NUM_LAYERS,
        "num_clusters": NUM_CLUSTERS,
    }
    shared_enc = DualHeadTransformerNet(net_params).to(device)
    shared_enc.load_state_dict(torch.load(ENC_PATH, map_location=device))
    shared_enc.eval()
    print("encoder loaded", flush=True)

    cond_size = COND_HIDDEN + NUM_CLUSTERS  # 128 + 23 = 151
    model = Decoder(
        input_size=coor.shape[1],
        hidden_size=DEC_HIDDEN,
        cond_size=cond_size,
        depth=DEC_DEPTH,
        num_heads=DEC_HEADS,
        classes=6,
        mlp_ratio=4.0,
        dit_type="dit",
    )
    model.load_state_dict(torch.load(DEC_PATH, map_location=device))
    model.to(device)
    model.eval()
    print(f"decoder loaded, cond_size = {cond_size}", flush=True)

    # ---------- 生成条件（测试集 embedding） ----------
    sc_infer_loader = get_st_loader(X_test, sc_id, batch_size=512, is_shuffle=False)
    cond_pred = []
    cls_pred = []
    with torch.no_grad():
        for aa, _ in sc_infer_loader:
            aa = aa.to(device)
            sc_cond, sc_cls = shared_enc(aa)
            cond_pred.append(sc_cond.detach())
            cls_pred.append(sc_cls.detach())
    sc_cond_pred = torch.cat(cond_pred, dim=0)
    sc_cls_pred = torch.cat(cls_pred, dim=0)
    sc_cond_pred = torch.cat((sc_cond_pred, sc_cls_pred), dim=1).cpu().numpy()
    print(f"condition shape = {sc_cond_pred.shape}", flush=True)

    # ---------- 1000 步扩散采样 ----------
    noise_scheduler = NoiseScheduler(
        num_timesteps=DIFFUSION_STEP, beta_schedule="cosine", device=device
    )
    sampleloader = get_data_loader(
        np.zeros((sc_cond_pred.shape[0], le.shape[1])),
        sc_cond_pred,
        batch_size=256,
        is_shuffle=False,
    )
    imputation = sample_cdiff1(
        model,
        device=device,
        dataloader=sampleloader,
        noise_scheduler=noise_scheduler,
        gt=sc_cond_pred,
        num_step=DIFFUSION_STEP,
        sample_shape=(sc_cond_pred.shape[0], coor.shape[1]),
        sample_intermediate=SAMPLE_INTERMEDIATE,
        model_pred_type="noise",
        is_classifier_guidance=False,
        omega=0.2,
    )
    print(f"sampling done, shape = {imputation.shape}", flush=True)

    # ---------- 恢复坐标 + 计算距离 ----------
    impu = (imputation + 1) / 2
    pred_le = bb.inverse_transform(impu)
    sim_mat = sim(torch.from_numpy(pred_le).float(), le.float())
    indicate = sim_mat > 0
    pos_spot = sim_mat * indicate
    weight_index = torch.topk(pos_spot, 5)[1]
    dd = torch.zeros(pos_spot.shape)
    for i in range(dd.shape[0]):
        dd[i, weight_index[i, :]] = pos_spot[i, weight_index[i, :]]
    spot_weight = dd / dd.sum(1, keepdim=True)
    pred_coor = torch.mm(spot_weight, torch.from_numpy(spcoor).float()).cpu().numpy()

    real_coor = adata.obsm["spatial"]
    res = real_coor - pred_coor
    mean_dist = np.mean(np.sqrt(res[:, 0] ** 2 + res[:, 1] ** 2))

    print("=" * 60, flush=True)
    print(
        f"同胚胎 ({REF_EMBRYO} z{REF_Z} -> {QRY_EMBRYO} z{QRY_Z}) "
        f"平均欧氏距离 = {mean_dist:.6f}",
        flush=True,
    )
    print("=" * 60, flush=True)

    pd.DataFrame(pred_coor, columns=["x", "y"]).to_csv(OUTPUT_CSV, index=False)
    print(f"预测坐标已保存到 {OUTPUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
