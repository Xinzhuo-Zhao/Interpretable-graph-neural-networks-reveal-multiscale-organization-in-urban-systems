import torch.nn as nn
import torch.nn.functional as F
import torch
import math

from torch_geometric.nn import GCNConv

def edge_index_to_adj(edge_index, arg, num_nodes=None):
    if not torch.is_tensor(edge_index):
        edge_index = torch.tensor(edge_index, device=arg.device)

    if edge_index.size(0) != 2:
        raise ValueError(f"edge_index must be a 2-row tensor, got shape: {edge_index.size()}")

    if num_nodes is None:
        num_nodes = int(edge_index.max()) + 1

    if edge_index.min() < 0 or edge_index.max() >= num_nodes:
        raise ValueError(f"edge_index values must be in range [0, {num_nodes})")

    adj = torch.zeros((num_nodes, num_nodes), device=arg.device)

    adj[edge_index[0], edge_index[1]] = 1

    return adj

def adj_to_edge_index(adj, arg):
    if not torch.is_tensor(adj):
        adj = torch.tensor(adj, device=arg.device)

    if adj.size(0) != adj.size(1):
        raise ValueError(f"Adjacency matrix must be square, got shape {adj.size()}")

    edge_index = torch.nonzero(adj).t()

    if edge_index.numel() > 0:
        max_idx = edge_index.max()
        if max_idx >= adj.size(0):
            raise ValueError(f"Invalid edge index: {max_idx} >= {adj.size(0)}")

    return edge_index

class MRFGCN(nn.Module):
    def __init__(self, nfeat, nhid, out, arg):
        super(MRFGCN, self).__init__()
        self.nfeat = nfeat
        self.nhid = nhid
        self.out = out
        self.atten_range = nn.Parameter(torch.tensor(1.5))

        self.seg_gene_module = Seg_Differentiation_Graphpooling(nfeat, nhid, arg)
        self.atten = AttentionMechanism(nfeat, nhid, arg.device, arg)
        self.bn = nn.BatchNorm1d(1, affine=False, device=arg.device)
        self.reset_parameters()

    def reset_parameters(self):
        self.seg_gene_module.reset_parameters()
        self.atten.reset_parameters()

    def forward(self, input, segs, select_node, arg):
        all_attention_scores = []
        all_gene_tensors = []

        for idx, nd_id in enumerate(select_node):
            node_searching_seg = segs[nd_id]
            gene_tensor, mean_dist_tensor = self.seg_gene_module(input, node_searching_seg, arg)
            all_gene_tensors.append(gene_tensor)
            attention_scores = self.atten(
                gene_tensor, mean_dist_tensor
            )
            all_attention_scores.append(attention_scores)

        all_gene_tensors = torch.stack(all_gene_tensors, dim=0)
        all_attention_scores = torch.stack(all_attention_scores, dim=0).squeeze(-1)
        batch_size = all_attention_scores.size(0)
        scores_flat = all_attention_scores.view(-1, 1)
        normalized_flat = self.bn(scores_flat)
        normalized_scores = normalized_flat.view(batch_size, 3)
        normalized_scores = normalized_scores * self.atten_range.abs()
        weights = torch.sigmoid(normalized_scores)

        out = torch.einsum('nd,ndf->nf', weights, all_gene_tensors)

        dist_atten_list = None
        if arg.mode != 'train':
            dist_atten_list = weights

        return out, dist_atten_list

class Hierarchical_MLP(nn.Module):
    def __init__(self, nfeat, nhid, out, arg):
        super(Hierarchical_MLP, self).__init__()
        self.nfeat = nfeat
        self.nhid = nhid
        self.out = out
        self.atten_range = nn.Parameter(torch.tensor(1.5))

        self.seg_gene_module = Seg_Differentiation_pooling(nfeat, nhid, arg)
        self.atten = AttentionMechanism(nfeat, nhid, arg.device, arg)
        self.bn = nn.BatchNorm1d(1, affine=False, device=arg.device)
        self.reset_parameters()

    def reset_parameters(self):
        self.seg_gene_module.reset_parameters()
        self.atten.reset_parameters()

    def forward(self, input, segs, select_node, arg):
        batch_size = len(select_node)

        all_attention_scores = []
        all_gene_tensors = []

        for idx, nd_id in enumerate(select_node):
            node_searching_seg = segs[nd_id]
            gene_tensor, mean_dist_tensor = self.seg_gene_module(input, node_searching_seg, arg)
            all_gene_tensors.append(gene_tensor)
            attention_scores = self.atten(gene_tensor, mean_dist_tensor)
            all_attention_scores.append(attention_scores)

        all_gene_tensors = torch.stack(all_gene_tensors, dim=0)
        all_attention_scores = torch.stack(all_attention_scores, dim=0).squeeze(-1)

        scores_flat = all_attention_scores.view(-1, 1)
        normalized_flat = self.bn(scores_flat)
        normalized_scores = normalized_flat.view(batch_size, 3)
        normalized_scores = normalized_scores * self.atten_range.abs()

        weights = torch.sigmoid(normalized_scores)
        out = torch.einsum('nd,ndf->nf', weights, all_gene_tensors)

        dist_atten_list = None
        if arg.mode != 'train':
            dist_atten_list = [weights[i] for i in range(batch_size)]

        return out, dist_atten_list

class Seg_Differentiation_pooling(nn.Module):

    def __init__(self, nfeat, nhid, arg):
        super(Seg_Differentiation_pooling, self).__init__()
        self.W = nn.Linear(nfeat, nfeat, device =arg.device )
        self.activate = nn.ReLU()
        self.get_gene = dict()

    def reset_parameters(self):
        self.W.reset_parameters()

    def forward(self, input, segs, arg):
        gene_tensor = []
        mean_dist_tensor = []

        for dist_key in segs.keys():
            dist_info = segs[dist_key]

            mean_dist = dist_info['mean_dist']

            related_nodes = dist_info['mapID']
            if len(related_nodes) < 2 or math.isnan(mean_dist):
                mean_dist_tensor.append(dist_key)
                sub_adj_feature = torch.zeros(arg.nfeat, device=input.device)
            else:
                mean_dist_tensor.append(mean_dist)
                sub_adj_feature = rearrange_features(input, related_nodes, arg)
                sub_adj_feature = self.activate(self.W(sub_adj_feature))

                sub_adj_feature = F.dropout(sub_adj_feature, arg.dropout, training=self.training)
                sub_adj_feature = torch.mean(sub_adj_feature, dim=0)

            gene_tensor.append(sub_adj_feature)

        if not gene_tensor:
            raise ValueError("No valid genes generated")

        gene_tensor = torch.stack(gene_tensor)
        mean_dist_tensor = torch.tensor(mean_dist_tensor, device=input.device)

        return gene_tensor, mean_dist_tensor

class Seg_Differentiation_Graphpooling(nn.Module):

    def __init__(self, nfeat, nhid, arg):
        super(Seg_Differentiation_Graphpooling, self).__init__()
        self.W = nn.Linear(nfeat, nfeat)
        self.gnn = nn.Sequential(
            GCNConv(nfeat, nhid),
            nn.ReLU(),
            GCNConv(nhid, nfeat),
            nn.ReLU()
        )

        self.reset_parameters()

    def reset_parameters(self):
        self.W.reset_parameters()
        self.gnn[0].reset_parameters()
        self.gnn[2].reset_parameters()

    def forward(self, input, segs, arg):
        gene_tensor = []
        mean_dist_tensor = []

        for dist_key in segs.keys():

            dist_info = segs[dist_key]
            mean_dist = dist_info['mean_dist']

            related_nodes = dist_info['mapID']
            if len(related_nodes) < 2 or math.isnan(mean_dist) or dist_info['graph'].shape[0] < 2:
                mean_dist_tensor.append(dist_key)
                sub_adj_feature = torch.zeros(arg.nfeat, device=input.device)
            else:
                mean_dist_tensor.append(mean_dist)
                sub_edge_index = dist_info['graph']

                sub_adj_feature = rearrange_features(input, related_nodes, arg)

                sub_adj_feature = self.gnn[1](self.gnn[0](sub_adj_feature, sub_edge_index))
                sub_adj_feature = F.dropout(sub_adj_feature, arg.dropout, training=self.training)
                sub_adj_feature = self.gnn[2](sub_adj_feature, sub_edge_index)
                sub_adj_feature = self.gnn[3](sub_adj_feature)

                sub_adj_feature = F.dropout(sub_adj_feature, arg.dropout, training=self.training)
                sub_adj_feature = torch.mean(sub_adj_feature, dim=0)

            gene_tensor.append(sub_adj_feature)

        if not gene_tensor:
            raise ValueError("No valid genes generated")

        gene_tensor = torch.stack(gene_tensor)
        mean_dist_tensor = torch.tensor(mean_dist_tensor, device=input.device)

        return gene_tensor, mean_dist_tensor

class AttentionMechanism(nn.Module):
    def __init__(self, input_dim, hidden_dim, device, arg=None):
        super(AttentionMechanism, self).__init__()
        self.device = device

        self.dist_temperature = nn.Parameter(torch.tensor(1000.0))
        self.dropout1 = nn.Dropout(arg.dropout)

        self.fc1 = nn.Linear(input_dim, hidden_dim, device=self.device)
        self.fc2 = nn.Linear(hidden_dim, 1, device=self.device)

        self.norm = nn.LayerNorm(hidden_dim, device=self.device)
        self.activation = nn.GELU()

        nn.init.xavier_uniform_(self.fc1.weight, gain=1.0)
        nn.init.xavier_uniform_(self.fc2.weight, gain=0.5)

        self.target_range = 4.0
        self.reset_parameters()

    def reset_parameters(self):
        self.fc1.reset_parameters()
        self.fc2.reset_parameters()
        nn.init.xavier_uniform_(self.fc1.weight, gain=1.0)
        nn.init.xavier_uniform_(self.fc2.weight, gain=0.5)

    def distance_decay(self, distances):
        neg_distances = -distances / (self.dist_temperature.abs() + 1e-6)
        weights = F.softmax(neg_distances, dim=0)
        return weights

    def forward(self, matrices, dist_decay):
        flattened_matrices = matrices.view(matrices.size(0), -1)

        if dist_decay is not None:
            dist_weight = self.distance_decay(dist_decay)
            dist_weight = dist_weight.reshape(-1, 1)
            flattened_matrices = flattened_matrices * dist_weight

        x = self.fc1(flattened_matrices)
        x = self.norm(x)
        x = self.activation(x)
        x = self.dropout1(x)
        attention_scores = self.fc2(x)

        return attention_scores

def rearrange_features(feature_tensor, mapid, arg):
    target_columns = [mapid[i] for i in sorted(mapid.keys())]
    node_indices = torch.tensor(target_columns, device=arg.device)
    new_features = feature_tensor[node_indices, :]
    return new_features
def get_l_hops(A, l, arg):
    if l == 1:
        return A
    A_l = A
    previous = A
    for i in range(1, l):
        now = torch.matmul(previous, A)
        A_l = A_l + now
        previous = now
    A_l[range(A.size()[0]), range(A.size()[0])] = 0

    A_l[A_l > 0] = 1
    return A_l
