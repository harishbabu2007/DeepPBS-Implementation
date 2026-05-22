import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import CGConv
from torch_cluster import radius_graph



class ProteinEncoder(nn.Module):
    def __init__(self, prot_in_channels: int, prot_out_channels: int, dropout_rate: float):
        super(ProteinEncoder, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(in_features=prot_in_channels, out_features=prot_out_channels),
            nn.BatchNorm1d(num_features=prot_out_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),

            nn.Linear(in_features=prot_out_channels, out_features=prot_out_channels),
            nn.BatchNorm1d(num_features=prot_out_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
        )

        self.gconv_1 = CGConv(prot_out_channels, aggr='mean')
        self.gconv_2 = CGConv(prot_out_channels, aggr='mean')

        self.gconv_rad_1 = CGConv(prot_out_channels, aggr='mean')
        self.gconv_rad_2 = CGConv(prot_out_channels, aggr='mean')


    def forward(self, x_prot, v_prot, edge_index):
        x_prot = self.fc(x_prot)

        x_prot_gc = self.gconv_1(x_prot, edge_index)
        x_prot_gc = F.relu(x_prot_gc)

        x_prot_gc = self.gconv_2(x_prot_gc, edge_index)
        x_prot_gc = F.relu(x_prot_gc)

        edge_index_radius = radius_graph(v_prot, r=4) 

        x_prot_gc = self.gconv_rad_1(x_prot_gc, edge_index_radius)
        x_prot_gc = F.relu(x_prot_gc)

        x_prot_gc = self.gconv_rad_2(x_prot_gc, edge_index_radius)
        x_prot_gc = F.relu(x_prot_gc)

        return x_prot_gc

