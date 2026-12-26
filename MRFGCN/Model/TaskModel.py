from layers import MRFGCN, Hierarchical_MLP
import torch.nn.functional as F
import torch.nn as nn
import torch
from torch_geometric.nn import GCNConv, GAT
from EdgeTool import filter_and_remap_edges

class MRFGCN_Model(nn.Module):
    def __init__(self, nfeat, nhid, out, arg):
        super(MRFGCN_Model, self).__init__()
        self.MRFGCN = MRFGCN(nfeat, nhid, nfeat, arg)

        self.atten = None

        self.classifier = nn.Sequential(
            nn.Linear(nfeat, nhid),
            nn.ReLU(),
            nn.Dropout(arg.dropout),
            nn.Linear(nhid, out),
            nn.Softmax(dim=0)
        )
        self.reset_parameter()

    def reset_parameter(self):
        self.MRFGCN.reset_parameters()
        for layer in self.classifier:
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()

    def forward(self, data, arg):
        x, segs, edge_index, select_node = data.x, data.segs, data.edge_index, data.nid
        edge_index, _, _ = filter_and_remap_edges(edge_index, select_node)
        new_x = x[select_node].clone()
        if edge_index.dtype != torch.long:
            edge_index = edge_index.long()

        updated_feature, atten = self.MRFGCN(x, segs, select_node, arg)
        if arg.mode != 'train':
            self.atten = atten

        x = torch.mean(updated_feature, dim=0)
        out = self.classifier(x)
        return out

class Hierarchical_MLP_Model(nn.Module):
    def __init__(self, nfeat, nhid, out, arg):
        super(Hierarchical_MLP_Model, self).__init__()
        self.Hierarchical_MLP = Hierarchical_MLP(nfeat, nhid, nfeat, arg)

        self.atten = None

        self.classifier = nn.Sequential(
            nn.Linear(nfeat, nhid),
            nn.ReLU(),
            nn.Dropout(arg.dropout),
            nn.Linear(nhid, out),
            nn.Softmax(dim=0)
        )
        self.reset_parameter()

    def reset_parameter(self):
        self.Hierarchical_MLP.reset_parameters()
        for layer in self.classifier:
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()

    def forward(self, data, arg):
        x, segs, edge_index, select_node = data.x, data.segs, data.edge_index, data.nid
        edge_index, _, _ = filter_and_remap_edges(edge_index, select_node)
        new_x = x[select_node].clone()
        if edge_index.dtype != torch.long:
            edge_index = edge_index.long()

        updated_feature, atten = self.Hierarchical_MLP(x, segs, select_node, arg)
        if arg.mode != 'train':
            self.atten = atten

        x = torch.mean(updated_feature, dim=0)
        out = self.classifier(x)
        return out

class GAT_Model(nn.Module):
    def __init__(self, nfeat, hidden_channels, nclass, arg):
        super(GAT_Model, self).__init__()
        self.conv1 = GAT(nfeat, hidden_channels, 1)
        self.conv2 = GCNConv(hidden_channels, nfeat, 1)
        self.classifier = nn.Sequential(
            nn.Linear(nfeat, hidden_channels),
            nn.ReLU(),
            nn.Dropout(arg.dropout),
            nn.Linear(hidden_channels, nclass),
            nn.Softmax(dim=0)
        )

    def forward(self, data, arg):
        x, segs, edge_index, select_node = data.x, data.segs, data.edge_index, data.nid
        edge_index, _, _ = filter_and_remap_edges(edge_index, select_node)
        x = x[select_node].clone()

        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=arg.dropout, training=self.training)

        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=arg.dropout, training=self.training)

        x = torch.mean(x, dim=0)

        out = self.classifier(x)

        return out

class GCN_Model(nn.Module):
    def __init__(self, nfeat, hidden_channels, nclass, arg):
        super(GCN_Model, self).__init__()
        self.conv1 = GCNConv(nfeat, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, nfeat)
        self.classifier = nn.Sequential(
            nn.Linear(nfeat, hidden_channels),
            nn.ReLU(),
            nn.Dropout(arg.dropout),
            nn.Linear(hidden_channels, nclass),
            nn.Softmax(dim=0)
        )

    def forward(self, data, arg):
        x, segs, edge_index, select_node = data.x, data.segs, data.edge_index, data.nid
        edge_index, _, _ = filter_and_remap_edges(edge_index, select_node)
        x = x[select_node].clone()

        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=arg.dropout, training=self.training)

        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=arg.dropout, training=self.training)

        x = torch.mean(x, dim=0)

        out = self.classifier(x)

        return out

class MLP_Model(nn.Module):
    def __init__(self, nfeat, nhid, out, arg):
        super(MLP_Model, self).__init__()
        self.W1 = nn.Sequential(
            nn.Linear(nfeat, nhid),
            nn.ReLU(),
            nn.Dropout(arg.dropout),
            nn.Linear(nhid, nhid // 2),
            nn.ReLU(),
            nn.Dropout(arg.dropout),
        )

        self.classifier = nn.Linear(nhid // 2, out)

    def forward(self, data, arg):
        x, segs, edge_index, select_node = data.x, data.segs, data.edge_index, data.nid
        x = x[select_node].clone()
        x = self.W1(x)
        x = torch.mean(x, dim=0)
        out = F.softmax(self.classifier(x), dim=0)
        return out
