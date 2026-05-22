import os
import wandb
import torch
import torch.nn as nn

from tqdm import tqdm
from torch.utils.data import DataLoader

from config import *

from dataset_prep.pdna_dataset import PDNADataSet
from model.architecture import DeepPBS

from losses import mseLoss
import sys

device = 'cuda' if torch.cuda.is_available() else 'cpu'

os.makedirs("checkpoints", exist_ok=True)

wandb.init(
    project="DeepPBSIMP",
    config={
        "epochs": EPOCHS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE
    }
)

train_dataset = PDNADataSet(
    data_dir=DATA_RAW_NPZ,
    device=device,
    scale=True
)

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=lambda batch: batch
)


model = DeepPBS(
    prot_channels=13,
    dna_channels=14,
    device=device
).to(device)


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

criterion = nn.MSELoss()

best_loss = float("inf")

def move_to_device(data_dict):
    return {
        k: v.to(device) for k, v in data_dict.items()
    }


for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    pbar = tqdm(train_loader)

    for batch in pbar:
        optimizer.zero_grad()

        total_batch_loss = 0.0
        total_samples = 0

        for item in batch:
            data_list = item['data']

            for data in data_list:
                data = move_to_device(data)

                pred = model({
                    'V_dna': data['v_dna'],
                    'X_dna': data['x_dna'],
                    'X_dna_point': data['x_dna_point'],
                    'dna_vectors': data['dna_vecs'],

                    'V_prot': data['v_prot'],
                    'X_prot': data['x_prot'],
                    'E_prot': data['e_prot'],
                    'prot_vectors': data['prot_vecs']
                })

                y = torch.cat((data['y_pwm0'], data['y_pwm1']), dim=0)
                y_mask = torch.cat((data['pwm_mask0'], data['pwm_mask1']), dim=0)

                out_mask = torch.cat((data['dna_mask0'], data['dna_mask1']), dim=0)

                # print(pred.shape)
                # print(y.shape)
                # print(y_mask.shape)
                # print(out_mask.shape)

                mse_loss = mseLoss(pred, y, out_mask, y_mask, weight=1, l1=True)

                total_loss = mse_loss

                total_loss.backward(retain_graph=True)

                total_batch_loss += total_loss
                total_samples += 1

                # sys.exit("break")

        total_batch_loss = total_batch_loss / total_samples
        total_batch_loss.backward()

        optimizer.step()

        running_loss += total_batch_loss.item()

        pbar.set_description(
            f"Epoch {epoch+1} | Loss {total_batch_loss.item():.4f}"
        )

    epoch_loss = running_loss / len(train_loader)

    wandb.log({
        "epoch_loss": epoch_loss,
        "epoch": epoch + 1
    })

    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    print(f"Loss: {epoch_loss:.6f}")

    if epoch_loss < best_loss:
        best_loss = epoch_loss

        checkpoint_path = os.path.join("checkpoints","best_model.pt")

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": best_loss
        }, checkpoint_path)

        print(f"Best model saved to {checkpoint_path}")


wandb.finish()