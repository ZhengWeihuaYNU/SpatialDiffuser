import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.autograd import Function
from torch.nn import Parameter
from typing import Optional




class discriminator(nn.Module):
    def __init__(self, dim_input, dim_hidden, dim_output):
        super().__init__()
        self.dense1 = nn.Linear(dim_input, dim_hidden)
        self.relu = torch.nn.ReLU()
        self.dense2 = nn.Linear(dim_hidden, dim_output)
    def forward(self, X):
        return self.dense2(self.relu(self.dense1(X)))

class FFN(nn.Module): 
    def __init__(self, dim_input, dim_hidden, dim_output, alpha):
        super().__init__()
        self.dense1 = nn.Linear(dim_input, dim_hidden)
        self.act1 = torch.nn.ELU(alpha)
        self.dense2 = nn.Linear(dim_hidden, dim_output)

    def forward(self, X):
        return self.dense2(self.act1(self.dense1(X)))

class FFN_dec(nn.Module): #used as the classifier of scdata:
    def __init__(self, dim_input, dim_output):
        super().__init__()
        self.dense1 = nn.Linear(dim_input, dim_input//2)
        self.act1 = torch.nn.LeakyReLU()
        self.dense2 = nn.Linear(dim_input//2, dim_output)
        self.act2 = torch.nn.Softmax()

    def forward(self, X):
        return self.act2(self.dense2(self.act1(self.dense1(X))))
    

    
'''
class FFN_cluster(nn.Module): #used as the clustering head of st data
    def __init__(self, dim_input, dim_hidden, dim_output):
        super().__init__()
        self.dense1 = nn.Linear(dim_input, dim_hidden)
        self.act1 = torch.nn.LeakyReLU()
        self.dense2 = nn.Linear(dim_hidden, dim_output)
        self.act2 = torch.nn.Softmax()

    def forward(self, X):
        return self.act2(self.dense2(self.act1(self.dense1(X))))
'''

class AddNorm(nn.Module):
    def __init__(self, dropout, layer_dim):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(layer_dim)
    def forward(self, X, Y):
        return self.ln(self.dropout(Y) + X)

class MultiHeadAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, num_heads, dropout= 0.4, use_bias=True):
        super().__init__()
        
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.dropout= nn.Dropout(dropout)
        
        if use_bias:
            self.Q = nn.Linear(in_dim, out_dim * num_heads, bias=True)
            self.K = nn.Linear(in_dim, out_dim * num_heads, bias=True)
            self.V = nn.Linear(in_dim, out_dim * num_heads, bias=True)
        else:
            self.Q = nn.Linear(in_dim, out_dim * num_heads, bias=False)
            self.K = nn.Linear(in_dim, out_dim * num_heads, bias=False)
            self.V = nn.Linear(in_dim, out_dim * num_heads, bias=False)
        
        
    def forward(self, h):
        
        Q_h = self.Q(h)
        K_h = self.K(h)
        V_h = self.V(h)
        

        Q_reshape = Q_h.view(self.num_heads, -1, self.out_dim) #[num_heads, batch_size, out_dim] 
        K_reshape = K_h.view(self.num_heads, -1, self.out_dim)
        V_reshape = V_h.view(self.num_heads, -1, self.out_dim)
        sim_mat= F.softmax(torch.matmul(Q_reshape, K_reshape.permute(0, 2, 1)), -1) #[num_heads, batch_size, batch_size]
        sim_mat= self.dropout(sim_mat)
        head_out= torch.matmul(sim_mat, V_reshape).view(-1, self.num_heads*self.out_dim) #[batch_size, num_heads*out_dim]
#        print(f'head_out: {head_out.shape}')
        return head_out
    

class GraphTransformerLayer(nn.Module):
    """
        Param: 
    """
    def __init__(self, in_dim, out_dim, num_heads, dropout= 0.2, attn_drop=0.6, add_drop=0.2, alpha=1.0):
        super().__init__()
        self.addnorm1 = AddNorm(add_drop, in_dim)
        self.addnorm2 = AddNorm(add_drop, in_dim)
        self.ffn = FFN(in_dim, in_dim * 2, in_dim, alpha)
        self.attention = MultiHeadAttentionLayer(in_dim, out_dim, num_heads, dropout=attn_drop)  # 输出维度为out_dim*num_heads
        self.activate = torch.nn.ELU()
        self.O = nn.Linear(out_dim * num_heads, in_dim)  # 将维度重新变为in_dim以便叠加多个层
#        if self.layer_norm:
#            self.layer_norm1 = nn.LayerNorm(in_dim)
            
#        if self.batch_norm:
#            self.batch_norm1 = nn.BatchNorm1d(in_dim)
    def forward(self, h):
        h_in1 = h # for first residual connection
        # multi-head attention out
        attn_out = self.attention(h)
        a_trans = self.O(attn_out)
        h = self.addnorm1(h_in1, a_trans)
        h_in2 = h
        h = self.addnorm2(h_in2, self.ffn(h))
        return h



#clustering head：
class ClusterAssignment(nn.Module):
    def __init__(
        self,
        cluster_number: int,
        embedding_dimension: int,
    ) -> None:
        """
        Module to handle the soft assignment, for a description see in 3.1.1. in Xie/Girshick/Farhadi,
        where the Student's t-distribution is used measure similarity between feature vector and each
        cluster centroid.

        :param cluster_number: number of clusters
        :param embedding_dimension: embedding dimension of feature vectors
        """
        super(ClusterAssignment, self).__init__()
        self.linear= nn.Linear(embedding_dimension, cluster_number)
        self.act= nn.Softmax(dim= 1)

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """
        Compute the soft assignment for a batch of feature vectors, returning a batch of assignments
        for each cluster.

        :param batch: FloatTensor of [batch size, embedding dimension]
        :return: FloatTensor [batch size, number of clusters]
        """
#        norm_squared = torch.sum((batch.unsqueeze(1) - self.cluster_centers) ** 2, 2)
#        numerator = 1.0 / (1.0 + (norm_squared / self.alpha))
#        power = float(self.alpha + 1) / 2
#        numerator = numerator ** power
#        return numerator / torch.sum(numerator, dim=1, keepdim=True)   
        return self.act(self.linear(batch))

class DualHeadTransformerNet(nn.Module):
    def __init__(self, net_params):
        super().__init__()
#        in_dim_sc = net_params['in_dim_sc']
#        in_dim_st = net_params['in_dim_st']
        in_dim= net_params['in_dim']
        hidden_dim = net_params['hidden_dim']
        out_dim = net_params['out_dim']
        num_heads = net_params['num_heads']
        dropout = net_params['dropout']
        attn_drop = net_params['attn_drop']
        num_layers = net_params['num_layers']
        add_drop = net_params['add_drop']
        num_clusters= net_params['num_clusters']
#        alpha= net_params['alpha']
#        num_celltypes= net_params['num_celltypes']
#        sc_dim = net_params['sc_dim']
#        embed_dim= net_params['embed_dim']
#        cond_dim= net_params['cond_dim']
#        final_embed = net_params['final_embed']
#        self.embedding_h1 = nn.Sequential(nn.Linear(in_dim, in_dim//4),nn.Linear(in_dim//4, hidden_dim))
#        self.embedding_h2 = nn.Sequential(nn.Linear(in_dim, in_dim//4),nn.Linear(in_dim//4, hidden_dim))
#        self.dropout= nn.Dropout(dropout)
#        self.embedding_sc = nn.Linear(in_dim_sc, hidden_dim)
#        self.embedding_st = nn.Linear(in_dim_st, hidden_dim)
        self.embedding= nn.Linear(in_dim, hidden_dim)
        self.encoder = nn.ModuleList([GraphTransformerLayer(hidden_dim, out_dim, num_heads, dropout, attn_drop, add_drop)
                                     for _ in range(num_layers)])
        self.cluster_head= ClusterAssignment(
            num_clusters, hidden_dim
        )
#        self.encoder_sc = nn.ModuleList([GraphTransformerLayer(hidden_dim, out_dim, num_heads, dropout, attn_drop, add_drop)
#                                        for _ in range(num_layers)])
#        self.sc_decoder = FFN_dec(hidden_dim, num_celltypes)

#        self.clusterhead= FFN_cluster(hidden_dim, hidden_dim//4, num_clusters)
#        self.decoder = nn.ModuleList([GraphTransformerLayer(hidden_dim, out_dim, num_heads, attn_drop, add_drop)
#                                        for _ in range(num_layers//2)])
#        self.embed_projector = nn.Linear(hidden_dim, sc_dim)
#        self.cond_projector= nn.Linear(hidden_dim, cond_dim)
#        self.final_activation= nn.LeakyReLU()
#        self.sc_decoder = FFN_dec(hidden_dim, sc_dim//4, sc_dim)
#        self.final_activation = nn.ReLU() 
#        self.discriminator= discriminator(hidden_dim, hidden_dim//4, 2)
    def forward(self, h1):
#        h1= self.embedding_st(h1)
        h1= self.embedding(h1)
#        if forward_type== 'sc':
#            h1 = self.dropout(h1)
#            h1 = self.embedding_sc(h1)
#        elif forward_type== 'st':
#            h1 = self.embedding_st(h1)
        for conv in self.encoder:
            h1 = conv(h1)
#        else:
#            raise ValueError('forward_type must be either \'sc\' or \'st\'')
#        if classifier:
#            class_output= self.sc_decoder(h1)
#            return h1, class_output
#        else:
#            cluster_output= self.clusterhead(h1)
#        sc_output= self.final_activation(self.sc_decoder(h1))
#        embed_output= self.embed_projector(h1)
#        cond_output= self.final_activation(self.cond_projector(h1))
#        return cond_output 
        cluster_output= self.cluster_head(h1)
        return h1, cluster_output
#        return h1, cluster_output
#        rep= h1
#        pred= self.discriminator(rep)
        
#        if forward_type== 'sc':
#            sc_recon= self.sc_decoder(rep)
#            return rep, sc_recon
#        else:
#            return rep
#        return rep, pred


class domain_discriminator(nn.Module):
    def __init__(self, domain_params):
        super().__init__()
        in_dim= domain_params['in_dim']
#        out_dim= domain_params['out_dim']
        self.ffn= nn.Linear(in_dim, 1)
        self.act= nn.Sigmoid()
    def forward(self, h):
        return self.act(self.ffn(h))

'''
class task_classifier(nn.Module):
    def __init__(self, task_params):
        super().__init__()
        in_dim= task_params['in_dim']
        out_dim= task_params['out_dim']
        self.ffn= nn.Linear(in_dim, out_dim)
        self.act= nn.Softmax(-1)
    def forward(self, h):
        return self.act(self.ffn(h))
'''        


class ReverseLayerF(Function):

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha

        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha

        return output, None
