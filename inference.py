# inference.py

import torch
import pandas as pd
import matplotlib.pyplot as plt
import logomaker

from dataset_prep.pdna_dataset import PDNADataSet
from model.architecture import DeepPBS
import random


device = 'cuda' if torch.cuda.is_available() else 'cpu'


dataset = PDNADataSet(
    data_dir="samples",
    device=device,
    scale=True
)
idx = random.randint(0, len(dataset) - 1) # gets random item from the samples directory

sample = dataset[idx]['data'][0]
file_name = dataset[idx]['file_name']

print(f"Inference for {file_name}")

model = DeepPBS(
    prot_channels=13,
    dna_channels=14,
    device=device
).to(device)

checkpoint = torch.load(
    "checkpoints/best_model.pt",
    map_location=device
)

model.load_state_dict(
    checkpoint['model_state_dict']
)

model.eval()


sample = {
    k: v.to(device)
    for k, v in sample.items()
}


with torch.no_grad():
    pred = model({
        'V_dna': sample['v_dna'],
        'X_dna': sample['x_dna'],
        'X_dna_point': sample['x_dna_point'],
        'dna_vectors': sample['dna_vecs'],

        'V_prot': sample['v_prot'],
        'X_prot': sample['x_prot'],
        'E_prot': sample['e_prot'],
        'prot_vectors': sample['prot_vecs']
    })

    forward_seq, rev_seq = torch.chunk(pred, 2)
    pred = forward_seq

    pred = pred[sample['dna_mask0']]
    pred = pred.T
    


pred = pred.cpu().numpy()

print(pred.shape)

pwm_data = {
    'A': pred[0], 
    'T': pred[1],
    'G': pred[2],
    'C': pred[3]
}

pwm_df = pd.DataFrame(pwm_data)

crp_logo = logomaker.Logo(
    pwm_df,                      
    color_scheme='classic',
    stack_order='big_on_top'
)


crp_logo.style_spines(visible=False)
crp_logo.style_spines(spines=['left', 'bottom'], visible=True)
crp_logo.ax.set_ylabel('Probability')
crp_logo.ax.set_xlabel('Position')

plt.title(f"Specificitity for f{file_name}")
plt.show()