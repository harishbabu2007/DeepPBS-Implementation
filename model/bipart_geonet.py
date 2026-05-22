import torch
import torch.nn as nn
import torch.nn.functional as F
from .ppf_conv import PPFConv
from torch_cluster import radius
import numpy as np


def distance(p1, p2):
    return torch.sqrt(torch.sum(torch.square(p1 - p2), dim=1).unsqueeze(1))

def make_edge_tensor(edge_list, device):
    if len(edge_list) == 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)

    edge_tensor = torch.tensor(
        np.array(edge_list),
        dtype=torch.long,
        device=device
    )

    return edge_tensor.t().contiguous()

def get_residual_indexes(edge_index, device):
    ph_indices = [0,10]# for phosphate
    su_indices = [1,9]# for phosphate
    Ma_indices = [2,3,4,5]# for major
    mi_indices = [6,7,8]# for minor 
    
    ph_edges = []
    su_edges = []
    Ma_edges = []
    mi_edges = []

    for item in edge_index.T:
        item = item.data.cpu().numpy()
        mod = item[1]%11
        if mod in ph_indices:
            ph_edges.append(item)
        elif mod in su_indices:
            su_edges.append(item)
        elif mod in Ma_indices:
            Ma_edges.append(item)
        elif mod in mi_indices:
            mi_edges.append(item)

    p_edges = make_edge_tensor(ph_edges, device)
    s_edges = make_edge_tensor(su_edges, device)
    M_edges = make_edge_tensor(Ma_edges, device)
    m_edges = make_edge_tensor(mi_edges, device)

    return p_edges, s_edges, M_edges, m_edges


class LocalMLP(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout_rate: float):
        super(LocalMLP, self).__init__()

        self.mlp = nn.Sequential(
            nn.Linear(in_features=in_channels, out_features=out_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),

            nn.Linear(in_features=out_channels, out_features=out_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
        )

    def forward(self, x):
        return self.mlp(x)


class BiPartGeoNet(nn.Module):
    def __init__(self, prot_channels, dna_channels, device):
        super(BiPartGeoNet, self).__init__()

        self.device = device

        self.dna_channels = dna_channels
        self.prot_channels = prot_channels

        # the four residual convolution as PPF

        local_nn_ph = LocalMLP(self.prot_channels + 4 + self.dna_channels, self.dna_channels, 0.3)
        local_nn_su = LocalMLP(self.prot_channels + 4 + self.dna_channels, self.dna_channels, 0.3)
        local_nn_ma = LocalMLP(self.prot_channels + 4 + self.dna_channels, self.dna_channels, 0.3)
        local_nn_mi = LocalMLP(self.prot_channels + 4 + self.dna_channels, self.dna_channels, 0.3)

        self.conv_ph = PPFConv(local_nn_ph, aggr='sum')
        self.conv_su = PPFConv(local_nn_su, aggr='sum')
        self.conv_ma = PPFConv(local_nn_ma, aggr='sum')
        self.conv_mi = PPFConv(local_nn_mi, aggr='sum')

    def forward(self, x_dna, v_dna, x_prot, v_prot, prot_vec, dna_vec):
        v_prot = v_prot.to(v_dna.device)
        v_dna = v_dna.view(-1, 3)
        dna_vec = dna_vec.view(-1, 3)

        edge_index = radius(v_prot, v_dna, r=5).flip(dims=[0])

        ph_edges, su_edges, ma_edges, mi_edges = get_residual_indexes(edge_index, self.device)

        out_ph, ph_msp = self.conv_ph(
            (x_prot, x_dna),
            (v_prot, v_dna),
            (prot_vec, dna_vec),
            ph_edges
        )
        out_ph = F.relu(out_ph)

        out_su, su_msp = self.conv_su(
            (x_prot, x_dna),
            (v_prot, v_dna),
            (prot_vec, dna_vec),
            su_edges
        )
        out_su = F.relu(out_su)

        out_ma, ma_msp = self.conv_su(
            (x_prot, x_dna),
            (v_prot, v_dna),
            (prot_vec, dna_vec),
            ma_edges
        )
        out_ma = F.relu(out_ma)

        out_mi, mi_msp = self.conv_su(
            (x_prot, x_dna),
            (v_prot, v_dna),
            (prot_vec, dna_vec),
            mi_edges
        )
        out_mi = F.relu(out_mi)

        out = out_ph + out_su + out_ma + out_mi
        out_msp = ph_msp + su_msp + ma_msp + mi_msp

        return out.view(-1, 11, self.dna_channels), out_msp

