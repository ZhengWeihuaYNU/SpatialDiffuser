import os
import warnings
import random
import time
import gc
import tqdm
import numpy as np
import pandas as pd
import scanpy as sc
import scipy
from scipy.spatial import distance_matrix
from scipy.spatial.distance import cdist, pdist, squareform
import scipy.sparse as sp
from sklearn.cluster import KMeans
import sklearn.neighbors
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.decomposition import PCA, TruncatedSVD
import torch
import torch.nn.functional as F
import torch.nn as nn
from cdiff_model import DiT_cdiff
from cdiff_scheduler import NoiseScheduler
from cdiff_train import normal_train_cdiff
from sampler import sample_cdiff1 #这个是自编sample
from decoder import Decoder
from dual_head_transformer import DualHeadTransformerNet
from utils import *
from mmd import *

#要求输入两个anndata类型数据，一个参数字典
def scd(scdata, stdata, param_dict):
    device= param_dict['device']
    adj_quantile= param_dict['adj_quantile']
    pos_enc_num= param_dict['pos_enc_num']
    n_components= param_dict['n_components']
    spcoor= stdata.obsm['spatial']
    sc_batch_size= param_dict['sc_batch_size']
    st_batch_size= param_dict['st_batch_size']  
    enc_path= param_dict['best_enc_path']
    dec_path= param_dict['best_dec_path']
    finetune_epochs= param_dict['finetune_epochs']
    coor_dist= squareform(pdist(spcoor))
    adj_thres= np.quantile(coor_dist, adj_quantile)
    adj= np.zeros_like(coor_dist)
    adj[(coor_dist< adj_thres)&(coor_dist>0)]=1
    X_train= stdata.X #这里需要注意可能需要进一步转化成to_array
    X_test= scdata.X
    le= laplacian_positional_encoding(adj, pos_enc_num)[1] #各个spot位置的拉普拉斯编码（注意只包含了训练集）
    bb= MinMaxScaler()
    le_std= torch.tensor(bb.fit_transform(le)*2-1).to(device)
    le_train= le_std #将取值变为[-1,1]
    st_id= np.arange(X_train.shape[0])
    sc_id= np.arange(X_test.shape[0])
    X_test_svd= TruncatedSVD(n_components, random_state= 42).fit_transform(X_test)
    X_train_svd= TruncatedSVD(n_components, random_state= 42).fit_transform(X_train)
    sc_sim= sim(torch.tensor(X_test_svd), torch.tensor(X_test_svd)).to(device)
    st_sim= sim(torch.tensor(X_train_svd), torch.tensor(X_train_svd)).to(device)
    net_params= param_dict['net_params']
    shared_enc= DualHeadTransformerNet(net_params).to(device)
    stloader= get_st_loader(X_train, st_id, batch_size= sc_batch_size, is_shuffle= True)
    scloader= get_st_loader(X_test, sc_id, batch_size= st_batch_size, is_shuffle= True)
    print('Stage1: encoder training')
    mse= nn.MSELoss()
    mmd= MMDLoss()
    kl = nn.KLDivLoss(reduction= 'batchmean')
    num_epochs= param_dict['enc_epoch']
    adj_tensor= torch.from_numpy(adj).float().to(device)
    shared_enc.apply(init_weights)
    start_time= time.time()
    counter = 0
    min_train_loss = float('inf')
    early_stop_counter = 50
    pretrain_epochs= param_dict['pretrain_epochs']
    best_t = -1
    optimizer= torch.optim.Adam(shared_enc.parameters(), lr= 1e-4, weight_decay= 1e-4)
    for epoch in range(num_epochs):
        current_loss= []
        current_sc= []
        current_st= []
        current_mmd= []
        current_kl= []
        shared_enc.train()
        iter_st= iter(stloader)
        if epoch==pretrain_epochs:
            embeddings= []
            with torch.no_grad():
                for sc_batch, sc_batch_id in scloader:
                    sc_batch= sc_batch.to(device)
                    try:
                        st_batch, st_batch_id= next(iter_st)
                    except StopIteration:
                        iter_st= iter(stloader)
                        st_batch, st_batch_id= next(iter_st)
                    st_batch= st_batch.to(device)
                    st_embed, _= shared_enc(st_batch)
                    sc_embed, _= shared_enc(sc_batch)
                    embeddings.append(torch.cat((sc_embed, st_embed)))
                embeddings = torch.cat(embeddings, dim=0).detach().cpu().numpy()
                kmeans = KMeans(n_clusters= net_params['num_clusters']).fit(embeddings)
                cluster_centers = torch.tensor(
                    kmeans.cluster_centers_, dtype=torch.float).to(device)
                shared_enc.cluster_head.linear.weight.copy_(cluster_centers)

        if epoch==pretrain_epochs+5:
            counter = 0
            min_train_loss = float('inf')
            early_stop_counter = 50

        for sc_batch, sc_batch_id in scloader:
            sc_batch= sc_batch.to(device)
            try:
                st_batch, st_batch_id= next(iter_st)
            except StopIteration:
                iter_st= iter(stloader)
                st_batch, st_batch_id= next(iter_st)
            st_batch= st_batch.to(device)
            sc_embed, sc_cls= shared_enc(sc_batch)
            st_embed, st_cls= shared_enc(st_batch)
            output= torch.cat((sc_cls, st_cls))
            target = target_distribution(output).detach()
            kl_loss = kl(output.log(), target) 
            sc_sim_batch= sim(sc_embed, sc_embed).float()
            st_sim_batch= sim(st_embed, st_embed).float()
            sc_loss= mse(sc_sim_batch, sc_sim[sc_batch_id, :][:, sc_batch_id])
            st_loss= mse(st_sim_batch, st_sim[st_batch_id,:][:, st_batch_id].float())
            transfer_loss= mmd(st_embed, sc_embed)
            #recon_weight= 1
            recon_loss= sc_loss+ st_loss
            with torch.no_grad():
                if epoch<= pretrain_epochs:
                    mean_loss= (recon_loss+ transfer_loss).mean()
                    a= mean_loss/recon_loss + mean_loss/transfer_loss
                    w_recon, w_mmd, w_kl = mean_loss/recon_loss/a, mean_loss/transfer_loss/a, 0
                    if param_dict['weight_dict'] is not None:
                        w_recon, w_mmd, w_kl = param_dict['weight_dict']['recon_weight'], param_dict['weight_dict']['mmd_weight'], 0
                else:
                    mean_loss= (recon_loss+ transfer_loss+ kl_loss).mean()
                    a= mean_loss/recon_loss + mean_loss/transfer_loss + mean_loss/kl_loss
                    w_recon, w_mmd, w_kl = mean_loss/recon_loss/a, mean_loss/transfer_loss/a, mean_loss/kl_loss/a
                    if param_dict['weight_dict'] is not None:
                        w_recon, w_mmd, w_kl = param_dict['weight_dict']['recon_weight'], param_dict['weight_dict']['mmd_weight'], param_dict['weight_dict']['kl_weight']
            loss= w_recon*(recon_loss)+ w_mmd*transfer_loss+ w_kl*kl_loss
            loss.backward()
            nn.utils.clip_grad_norm_(shared_enc.parameters(), 1.0)  # type: ignore
            optimizer.step()
            optimizer.zero_grad()
            current_sc.append(sc_loss.item())
            current_st.append(st_loss.item())
            current_mmd.append(transfer_loss.item())
            current_kl.append(kl_loss.item())
            current_loss.append(loss.item())
        shared_enc.eval()
        loss= np.mean(current_loss)
        print(f'epoch: {epoch+1}, loss: {loss}, \n sc loss: {np.mean(current_sc)}, \n st loss: {np.mean(current_st)}, \n mmd loss: {np.mean(current_mmd)}, \
              \n kl loss: {np.mean(current_kl)}')
        if loss< min_train_loss:
            counter= 0
            min_train_loss= loss
            best_t= epoch
            torch.save(shared_enc.state_dict(), enc_path)
        else:
            counter+= 1
        if counter== early_stop_counter:
            print('early_stop')
            break
    end_time= time.time()
    shared_enc.load_state_dict(torch.load(enc_path))

    print('Stage2: decoder training')
    coor_mms= MinMaxScaler()
    coor_std= torch.tensor(coor_mms.fit_transform(spcoor)*2-1).to(device)
    
    
    st_sampleloader= get_st_loader(X_train, st_id, batch_size= 256, is_shuffle= False)

    shared_enc.eval()
    embed_pred = []
    st_cls_list= []
    for aa, aa_id in st_sampleloader:
        torch.cuda.empty_cache()
        aa= aa.to(device)
        st_embed, st_cls= shared_enc(aa)
        embed_pred.append(st_embed)
        st_cls_list.append(st_cls)
    st_cls= torch.cat(st_cls_list, dim= 0)
    st_embed= torch.cat(embed_pred, dim= 0)
    sc_sampleloader= get_st_loader(X_test, sc_id, batch_size= 256, is_shuffle= False)
    shared_enc.eval()
    embed_pred = []
    sc_cls_list= []
    for aa, aa_id in sc_sampleloader:
        torch.cuda.empty_cache()
        aa= aa.to(device)
        sc_embed, sc_cls= shared_enc(aa)
        embed_pred.append(sc_embed)
        sc_cls_list.append(sc_cls)
    sc_embed= torch.cat(embed_pred, dim= 0)
    sc_cls= torch.cat(sc_cls_list, dim= 0)
    st_latent= torch.cat((st_embed, st_cls), dim= 1)
    coor= le_std.cpu().numpy() #拉普拉斯嵌入
    st_latent= st_latent.detach().cpu().numpy()
    cond_size= st_latent.shape[1]
    torch.cuda.empty_cache()
    setup_seed(42)
    depth = param_dict['dec_depth']
    num_epochs = param_dict['dec_epoch']
    diffusion_step = 1000 
    hidden_size = 512 
    batch_size = param_dict['dec_batch_size']
    head = 8
    model= Decoder(
        input_size=coor.shape[1],  
        hidden_size=hidden_size, 
        cond_size= cond_size,
        depth=depth,
        num_heads=head,
        classes=6,  #这个参数在本模型中没用
        mlp_ratio=4.0,
        dit_type='dit'
    )
    model.to(device)
    optimizer= torch.optim.AdamW(model.parameters(), lr= 1e-4, weight_decay= 1e-4)
    dataloader = get_data_loader( #将数据划分为批次
        coor, #坐标的拉普拉斯编码
        st_latent, #表达水平嵌入
        batch_size=batch_size, 
        is_shuffle=True)
    noise_scheduler = NoiseScheduler(
    num_timesteps=diffusion_step,
    beta_schedule='cosine',
    device=device
    )
    model.apply(init_weights)
    diff_loss= nn.MSELoss()    
    counter = 0
    min_train_loss = float('inf')
    early_stop_counter = 50
    for epoch in range(num_epochs):
        current_loss= []
        model.train()
        for x, cond in dataloader:
            x= x.to(device)
            cond= cond.to(device)
            noise = torch.randn(x.shape).to(device) #随机生成噪声
            timesteps = torch.randint(1, diffusion_step, (x.shape[0],)).long() #随机抽取时间步
            x_t = noise_scheduler.add_noise(x, #按照噪声和时间步生成加噪后数据
                                    noise,
                                    timesteps=timesteps)
            x_noisy= x_t
            noise_pred = model(x_noisy, t=timesteps.to(device), y= cond) #预测噪声
            recon_loss= diff_loss(noise_pred, noise) 
            optimizer.zero_grad()
            recon_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            current_loss.append(recon_loss.item())
        loss= np.mean(current_loss)
        print(f'epoch: {epoch+1}, loss: {loss}')
        torch.cuda.empty_cache()
        gc.collect()
        if loss< min_train_loss:
            counter= 0
            min_train_loss= loss
            best_t= epoch
            torch.save(model.state_dict(), dec_path)
        else:
            counter+= 1
        if counter== early_stop_counter:
            print('early_stop')
            break
    
    print('Stage 3: joint fine-tuning:')
    model.load_state_dict(torch.load(dec_path))
    shared_enc.load_state_dict(torch.load(enc_path))
    num_layers = len(shared_enc.encoder)
    # 最后一层的索引是 num_layers - 1
    last_layer_name = f'encoder.{num_layers - 1}'
    for name, param in shared_enc.named_parameters(): #只解冻最后一层
        if last_layer_name in name or 'cluster_head' in name:
            param.requires_grad= True
        else:
            param.requires_grad= False
    stloader= get_st_loader(X_train, st_id, batch_size= batch_size, is_shuffle= True)
    scloader= get_st_loader(X_test, sc_id, batch_size= batch_size, is_shuffle= True)
    counter = 0
    min_train_loss = float('inf')
    early_stop_counter = 50

    
    optim = torch.optim.Adam([{'params': shared_enc.parameters(), 'lr': 1e-5, 'weight_decay':1e-4},
                              {'params': model.parameters(), 'lr': 1e-5, 'weight_decay':1e-4}])
    for epoch in range(finetune_epochs):
        current_loss= []
        recon_list= []
        model.train()
        shared_enc.train()
        iter_st= iter(stloader)
        for sc_batch, sc_batch_id in scloader:
            sc_batch= sc_batch.to(device)
            try:
                st_batch, st_batch_id= next(iter_st) 
            except StopIteration:
                iter_st= iter(stloader)
                st_batch, st_batch_id= next(iter_st)
            st_batch= st_batch.to(device)
            sc_embed, sc_cls= shared_enc(sc_batch)
            st_embed, st_cls= shared_enc(st_batch)
            output= torch.cat((sc_cls, st_cls))
            #将st_embed输入扩散模型        
            x= le_std[st_batch_id,:].to(device) #st_batch对应的坐标拉普拉斯嵌入
            cond= torch.cat((st_embed, st_cls), dim= 1)
            noise = torch.randn(x.shape).to(device) #随机生成噪声
            timesteps = torch.randint(1, diffusion_step, (x.shape[0],)).long() #随机抽取时间步
            x_t = noise_scheduler.add_noise(x, #按照噪声和时间步生成加噪后数据
                                    noise,
                                    timesteps=timesteps)
            x_noisy= x_t
            noise_pred = model(x_noisy, t=timesteps.to(device), y= cond) #预测噪声
            recon_loss= diff_loss(noise_pred, noise) 
            total_loss=  recon_loss
            total_loss.backward()
            all_params = list(shared_enc.parameters()) + list(model.parameters())
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
            optim.step()
            optim.zero_grad()
            recon_list.append(recon_loss.item())
        recon_loss= np.mean(recon_list)
        print(f'epoch: {epoch+1}, loss: {recon_loss}')
        if recon_loss< min_train_loss:
            counter= 0
            min_train_loss= recon_loss
            torch.save(shared_enc.state_dict(), enc_path)
            torch.save(model.state_dict(), dec_path)
        else:
            counter+= 1
        if counter== early_stop_counter:
            print('early_stop')
            break
    
    print('Traning process finished. Inference starts')
    shared_enc.load_state_dict(torch.load(enc_path))
    model.load_state_dict(torch.load(dec_path))
    #生成扩散模型的条件：
    sc_infer_loader= get_st_loader(X_test, sc_id, batch_size= sc_batch_size, is_shuffle= False)
    shared_enc.eval()
    cond_pred = []
    cls_pred= []
    for aa, aa_id in sc_infer_loader:
        torch.cuda.empty_cache()
        aa= aa.to(device)
        sc_cond= shared_enc(aa)[0].detach()
        sc_cls= shared_enc(aa)[1].detach()
        cond_pred.append(sc_cond)
        cls_pred.append(sc_cls)
    sc_cond_pred= torch.cat(cond_pred, dim= 0)
    sc_cls_pred= torch.cat(cls_pred, dim= 0)
    sc_cond_pred= torch.cat((sc_cond_pred, sc_cls_pred), dim= 1).cpu().numpy()
    #用于生成随机噪声：
    sampleloader = get_data_loader(
        np.zeros((sc_cond_pred.shape[0], le.shape[1])), 
        sc_cond_pred, # test gene = 0，这个作为条件
        batch_size=256, 
        is_shuffle=False)
    model.eval()
    sample_steps = param_dict.get('sample_steps', diffusion_step)  # 推理采样步数，默认 1000
    imputation= sample_cdiff1(model, device= device, dataloader= sampleloader, noise_scheduler= noise_scheduler, 
                             gt= sc_cond_pred, num_step= sample_steps, sample_shape= (sc_cond_pred.shape[0], coor.shape[1]), 
                             sample_intermediate= sample_steps, model_pred_type= 'noise', is_classifier_guidance=False,
                                        omega=0.2)
    impu= (imputation+1)/2
    pred_le= bb.inverse_transform(impu)
    sim_mat= sim(torch.from_numpy(pred_le).float(), le.float()) #各个spot拉普拉斯映射的余弦相似度矩阵
    indicate= sim_mat>0
    pos_spot= sim_mat*indicate
    weight_index= torch.topk(pos_spot, 5)[1]
    dd= torch.zeros(pos_spot.shape)
    for i in range(dd.shape[0]):
        dd[i, weight_index[i,:]]= pos_spot[i, weight_index[i,:]]
    spot_weight= dd/dd.sum(1, keepdim=True)
    spot_weight.shape
    pred_coor= torch.mm(spot_weight, torch.from_numpy(spcoor).float())
    aa= pd.DataFrame()
    aa[['x', 'y']]= pred_coor
    col_names= [f"le{i+1}" for i in range(pred_le.shape[1])]
    le= pd.DataFrame(pred_le, columns=col_names)
    aa.to_csv(param_dict['output_path'], index= False)
    le.to_csv(param_dict['le_path'], index= False)


