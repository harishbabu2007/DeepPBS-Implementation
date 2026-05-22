import torch
from torch import Tensor

from torch_geometric.nn.conv import MessagePassing
from torch_geometric.typing import OptTensor, PairOptTensor, PairTensor, Union, Adj
from torch_geometric.utils import add_self_loops, remove_self_loops
from torch_geometric.nn.inits import reset

def angle_between_vec(v1: Tensor, v2: Tensor) -> Tensor:
    dot_prod = torch.sum(v1 * v2, dim=1)

    norm_v1 = torch.linalg.norm(v1, dim=1)
    norm_v2 = torch.linalg.norm(v2, dim=1)

    cos_theta = dot_prod / (norm_v1 * norm_v2 + 1e-8)

    cos_theta = torch.clamp(cos_theta, -1.0, 1.0)

    return torch.acos(cos_theta)

def point_pair_features(pos_i: Tensor, pos_j: Tensor, normal_i: Tensor,
                        normal_j: Tensor) -> Tensor:
    duv = pos_j - pos_i
    return torch.stack([
        duv.norm(p=2, dim=1),
        angle_between_vec(normal_i, duv),
        angle_between_vec(normal_j, duv),
        angle_between_vec(normal_i, normal_j)
    ], dim=1)

class PPFConv(MessagePassing):
    def __init__(self, local_nn, **kwargs):
        super(PPFConv, self).__init__(**kwargs)

        self.local_nn = local_nn

        self.reset_parameters()

    def reset_parameters(self):
        reset(self.local_nn)

    def forward(
        self,
        x: Union[OptTensor, PairOptTensor],
        pos: Union[Tensor, PairTensor],
        normal: Union[Tensor, PairTensor],
        edge_index: Adj,
    ):
        if not isinstance(x, tuple):
            x: PairOptTensor = (x, None)

        if isinstance(pos, Tensor):
            pos: PairTensor = (pos, pos)

        if isinstance(normal, Tensor):
            normal: PairTensor = (normal, normal)


        out = self.propagate(edge_index, x=x, pos=pos, normal=normal, size=None)
        
        outf = out + x[1]/4
        
        return outf, out

    def message(self, x_j: OptTensor, x_i: OptTensor, pos_i: Tensor, pos_j: Tensor,
            normal_i: Tensor, normal_j: Tensor) -> Tensor:
        msg = point_pair_features(pos_i, pos_j, normal_i, normal_j)
        msg = torch.cat([x_j, msg, x_i], dim=1)
        msg = self.local_nn(msg)
        
        return msg