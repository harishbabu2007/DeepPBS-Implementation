# from model.architecture import DeepPBS
import torch

# device = 'cuda' if torch.cuda.is_available() else 'cpu'

# dummy_data = {
#     'V_dna': torch.rand(17,11,3).to(device=device),
#     'X_dna': torch.rand(17,14).to(device=device),
#     'X_dna_point': torch.rand(187,17).to(device=device),
#     'dna_vectors': torch.rand(17,11,3).to(device=device),
    
#     'V_prot': torch.rand(996, 3).to(device=device),
#     'X_prot': torch.rand(996, 13).to(device=device),
#     'E_prot': torch.randint(low=0, high=995, size=(2026,2)).to(device=device).t().contiguous(),
#     'prot_vectors': torch.rand(996,3).to(device=device),

#     'Y_hard': torch.rand(2,17,4).to(device=device),
#     'Y_pwm': torch.rand(2,8,4).to(device=device),
#     'pwm_mask': torch.rand(2,8).to(device=device),
#     'dna_mask': torch.rand(2,17).to(device=device)
# }

# model = DeepPBS(13, 14, device).to(device=device)
# x = model(dummy_data)
# print(x.shape)

a = torch.Tensor([1,2,3])
b = torch.Tensor([2,3,4])

d = torch.Tensor([3,2,1])
e = torch.Tensor([2,4,4])

c = torch.vstack((a,b))
f = torch.vstack((a,b))
print(torch.nn.functional.mse_loss(c))