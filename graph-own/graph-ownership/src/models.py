# src/models.py
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv

class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden=128, out_channels=...):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden)
        self.conv2 = GCNConv(hidden, out_channels)
    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x  # logits

class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden=128, out_channels=...):
        super().__init__()
        self.s1 = SAGEConv(in_channels, hidden)
        self.s2 = SAGEConv(hidden, out_channels)
    def forward(self, x, edge_index):
        x = self.s1(x, edge_index); x = F.relu(x)
        x = self.s2(x, edge_index)
        return x

class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden=128, out_channels=... , heads=4):
        super().__init__()
        self.g1 = GATConv(in_channels, hidden, heads=heads)
        self.g2 = GATConv(hidden*heads, out_channels, heads=1)
    def forward(self, x, edge_index):
        x = self.g1(x, edge_index); x = F.elu(x)
        x = self.g2(x, edge_index)
        return x
