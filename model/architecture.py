import torch
import torch.nn as nn
import torch.nn.functional as F
from .prot_encoder import ProteinEncoder
from .bipart_geonet import BiPartGeoNet
from .cnn_block import CNNBlock


class DeepPBS(nn.Module):
    def __init__(self, prot_channels: int, dna_channels: int, device: str,  out_channels=4):
        super(DeepPBS, self).__init__()
        self.device = device

        self.fn_channels = 6

        self.hidden_size = 8
        self.dna_channels = dna_channels
        self.binet_reduced_channels = 32
        self.dna_embed_dim = 10
        self.prot_embed_dim = 10


        self.dna_embed_fc = nn.Sequential(
            nn.Linear(11 + self.fn_channels, self.dna_embed_dim),
            nn.ReLU(),

            nn.Linear(self.dna_embed_dim, self.dna_embed_dim),
            nn.ReLU(),
            nn.Dropout(p=0.3),
        )

        self.prot_encoder = ProteinEncoder(prot_channels, self.prot_embed_dim, 0.3)
        self.bi_net = BiPartGeoNet(self.prot_embed_dim, self.dna_embed_dim, self.device)

        self.reduction_net = nn.Sequential(
            nn.Linear(11*self.dna_embed_dim, 2*self.binet_reduced_channels),
            nn.ReLU(),
            nn.Dropout(p=0.3),

            nn.Linear(2*self.binet_reduced_channels, self.binet_reduced_channels),
            nn.ReLU()
        )

        self.cnn = CNNBlock(
            self.binet_reduced_channels + self.dna_channels, # binet reduced + shape features concatenated
            hidden_size=self.hidden_size
        )

        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),

            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Dropout(p=0.3),

            nn.Linear(self.hidden_size, 4),
            nn.ReLU()
        )

        self.temperature = nn.Parameter(torch.randn(1)) # tunable temperature for softmax

    def forward_once(self, e_prot, v_dna, x_dna, x_dna_point, 
            x_prot, v_prot, prot_vectors, dna_vectors):
        
        x_dna_point_embed = self.dna_embed_fc(x_dna_point)

        x_prot = self.prot_encoder(x_prot, v_prot, e_prot)
        x_binet, conv = self.bi_net(x_dna_point_embed, v_dna, x_prot, v_prot, prot_vectors, dna_vectors)

        # flatten x_binet
        x_binet = x_binet.reshape(x_binet.shape[0], -1)
        x_binet = self.reduction_net(x_binet)

        x_combined_shape_and_binet = torch.hstack((x_binet, x_dna))
        x_combined_shape_and_binet = x_combined_shape_and_binet.unsqueeze(0)

        x_combined = self.cnn(x_combined_shape_and_binet)
        logits = self.mlp(x_combined)

        return logits
    
    def forward(self, data):
        v_dna = data['V_dna']
        x_dna = data['X_dna']
        x_dna_point = data['X_dna_point']
        dna_vectors = data['dna_vectors']

        v_prot = data['V_prot']
        x_prot = data['X_prot']
        e_prot = data['E_prot']
        prot_vectors = data['prot_vectors']

        # forward for the normal sequence
        out1 = self.forward_once(
            e_prot,
            v_dna,
            x_dna,
            x_dna_point,
            x_prot,
            v_prot,
            prot_vectors,
            dna_vectors
        )


        # code for getting reverse complement, borrowed from deepPBMS...
        x_dna_point = x_dna_point.reshape(-1, 11, 11 + self.fn_channels)
        
        switch = torch.LongTensor([10,9,5,4,3,2,8,7,6,1,0]).to(self.device)
        x_dna_point_rc = torch.index_select(x_dna_point, 1, switch)
        v_dna_rc = torch.index_select(data['V_dna'], 1, switch)
        dna_vecs_rc = torch.index_select(data['dna_vectors'], 1, switch)

        x_dna_point_rc[:,:,:11] = x_dna_point[:,:,:11]
        x_dna_point_rc = torch.flip(x_dna_point_rc, [0]).reshape(-1,11 + self.fn_channels)
        v_dna_rc = torch.flip(v_dna_rc, [0])
        dna_vecs_rc = torch.flip(dna_vecs_rc, [0])
        
        shape_transform = torch.LongTensor([-1, -1, 1, 1, 1, 1, -1, 1, 1, -1, 1, 1, 1,
            1]).to(self.device)

        x_dna_rc = torch.flip(data['X_dna'], [0])*shape_transform[None, :]
        tmp = x_dna_rc[0,6:12].clone().detach()
        x_dna_rc[:-1,6:12] = x_dna_rc[1:,6:12]
        x_dna_rc[-1,6:12] = tmp


        # forward for the reverse one
        out2 = self.forward_once(
            e_prot,
            v_dna_rc,
            x_dna_rc,
            x_dna_point_rc,
            x_prot,
            v_prot,
            prot_vectors,
            dna_vecs_rc
        )

        return torch.hstack((out1, out2)).squeeze(0)/torch.sigmoid(self.temperature)
        




