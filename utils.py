import torch
import numpy as np
import random
import torch.nn.functional as F
import scipy.sparse as sp
from sklearn.preprocessing import MaxAbsScaler
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn

def sim(z1: torch.Tensor, z2: torch.Tensor, hidden_norm: bool = True):
    if hidden_norm:
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
    return torch.mm(z1, z2.t())

def laplacian_positional_encoding(g, pos_enc_dim, eps= 1e-10): #两参数分别是邻接矩阵(需要np.array)和需要保留的特征值个数
    """
        Graph positional encoding v/ Laplacian eigenvectors
    """
#    np.fill_diagonal(g, 0) #注意np.fill_diagonal函数对矩阵对角线的填充是就地进行的
    row, col = np.nonzero(g)
    values = g[row, col]
#    A = sp.coo_matrix((values, (row, col)), shape=g.shape)
    # Laplacian
    A = sp.coo_matrix(g)
    N = sp.diags(np.apply_along_axis(np.sum, 1, g).clip(1)**-0.5, dtype= float) #np.clip(1)的作用是将小于1的值指定为1，避免出现0元素影响逆矩阵运算
    L = sp.eye(g.shape[0]) - N * A * N

    # Eigenvectors with scipy
    #EigVal, EigVec = sp.linalg.eigs(L, k=pos_enc_dim+1, which='SR')
    EigVal, EigVec = sp.linalg.eigs(L, k=pos_enc_dim+1, which='SR', tol=1e-2) # for 40 PEs
    EigVec = EigVec[:, EigVal.argsort()] # increasing order
    EigVal = np.where(np.abs(EigVal) < eps, 0, EigVal) #filter out eigen values with extremely small values

    # 排除零特征值对应的特征向量
    non_zero_indices = np.where(EigVal > eps)[0]
    selected_EigVec = EigVec[:, non_zero_indices][:, :pos_enc_dim]  
    selected_EigVal= EigVal[non_zero_indices][:pos_enc_dim]
    lp_matrix = torch.from_numpy(selected_EigVec[:,:pos_enc_dim]).float() 
    return L, lp_matrix, selected_EigVal

def scale(adata):
    scaler = MaxAbsScaler()
    normalized_data = scaler.fit_transform(adata.X.T).T
    adata.X = normalized_data
    return adata



def five_fold_split_dataset(
    RNA_data, 
    ATAC_data, 
    seed = 19193
):
    
    if not seed is None:
        setup_seed(seed)
    
    temp = [i for i in range(len(RNA_data.obs_names))] #id
    random.shuffle(temp) #打乱id
    
    id_list = []

    #20%作为测试集，剩余的80%中再取20%（即16%）作为验证集
    test_count = int(0.2 * len(temp))
    validation_count = int(0.16 * len(temp))
    
    for i in range(5):
        test_id = temp[: test_count]
        validation_id = temp[test_count: test_count + validation_count]
        train_id = temp[test_count + validation_count:]
        temp.extend(test_id)
        temp = temp[test_count: ]

        id_list.append([train_id, validation_id, test_id])
        #因为是5折交叉验证，所以id_list中包含了5次的训练、验证和测试id
    return id_list

def setup_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)


def get_data_loader(data_ary:np.ndarray, 
                    cell_type:np.ndarray, 
                    batch_size:int=512,
                    is_shuffle:bool=True,
                    ):
    
        data_tensor = torch.from_numpy(data_ary.astype(np.float32))
        cell_type_tensor = torch.from_numpy(cell_type.astype(np.float32))
        dataset = TensorDataset(data_tensor,cell_type_tensor)
        generator = torch.Generator(device='cpu') 
        return DataLoader(
                dataset, batch_size=batch_size, shuffle=is_shuffle, drop_last=False , generator=generator) #, 

    
    
def get_st_loader(data_ary:np.ndarray, 
                    id_list:np.ndarray, 
                    batch_size:int=512,
                    is_shuffle:bool=True,
                    ):
    
        data_tensor = torch.from_numpy(data_ary.astype(np.float32))
        cell_type_tensor = torch.from_numpy(id_list)
        dataset = TensorDataset(data_tensor,cell_type_tensor)
        generator = torch.Generator(device='cpu') 
        return DataLoader(
                dataset, batch_size=batch_size, shuffle=is_shuffle, drop_last=False , generator=generator) #
    
def target_distribution(batch: torch.Tensor) -> torch.Tensor:
    """
    Compute the target distribution p_ij, given the batch (q_ij), as in 3.1.3 Equation 3 of
    Xie/Girshick/Farhadi; this is used the KL-divergence loss function.

    :param batch: [batch size, number of clusters] Tensor of dtype float
    :return: [batch size, number of clusters] Tensor of dtype float
    """
    weight = (batch ** 2) / torch.sum(batch, 0)
    return (weight.t() / torch.sum(weight, 1)).t()

def init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)

class LearnableMultiLoss(nn.Module):
    def __init__(self, num_losses=3, min_log_var=-3.0, max_log_var=3.0):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_losses))
        self.min_log_var = min_log_var
        self.max_log_var = max_log_var

    def forward(self, recon_loss, transfer_loss, kl_loss=None, use_kl=True):
        log_vars = torch.clamp(self.log_vars, self.min_log_var, self.max_log_var)

        s_recon = log_vars[0]
        s_mmd = log_vars[1]
        s_kl = log_vars[2]

        w_recon = torch.exp(-s_recon)
        w_mmd = torch.exp(-s_mmd)
        w_kl = torch.exp(-s_kl)

        if use_kl and kl_loss is not None:
            total_loss = (
                w_recon * recon_loss + s_recon +
                w_mmd * transfer_loss + s_mmd +
                w_kl * kl_loss + s_kl
            )
        else:
            total_loss = (
                w_recon * recon_loss + s_recon +
                w_mmd * transfer_loss + s_mmd
            )

        return total_loss, {
            "w_recon": w_recon.detach().item(),
            "w_mmd": w_mmd.detach().item(),
            "w_kl": w_kl.detach().item(),
        }