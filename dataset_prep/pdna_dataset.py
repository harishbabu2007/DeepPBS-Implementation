import os
from torch.utils.data import Dataset
from torch_geometric.data import Data
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

class NodeScaler(object):
    def __init__(self):
        self._data_arrays = []
        self.scaler = StandardScaler()
    
    def update(self, array):
        self._data_arrays.append(array)
    
    def fit(self):
        self.scaler.fit(np.concatenate(self._data_arrays, axis=0))
    
    def scale(self, array):
        return self.scaler.transform(array)


class PDNADataSet(Dataset):
    def __init__(self, data_dir: str, device: str, scale: bool = True):
        self.data_dir = data_dir
        self.file_names = os.listdir(data_dir)
        self.device = device
        self.scale = scale

        self.scaler = None
        self.protein_scaler = None

    def __len__(self):
        return len(self.file_names)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.data_dir, self.file_names[idx])
        # print("filename: ", self.file_names[idx])

        data_list = []
        
        with np.load(img_path) as data_arrays:
            Y_pwm = data_arrays["Y_pwm"]
            pwm_mask = data_arrays["pwm_mask"]
            Y_hard = data_arrays["Y_hard"]  
            dna_mask = data_arrays["dna_mask"]

            V_prot = data_arrays["V_prot"] 
            X_prot = data_arrays["X_prot"]
            E_prot = data_arrays["E_prot"]
            prot_vecs = data_arrays["prot_vectors"]

            V_dna = np.array(data_arrays["V_dna"])
            X_dna_point = np.array(data_arrays["X_dna_point"])
            X_dna = data_arrays["X_dna"]
            dna_vecs = data_arrays["dna_vectors"]

            mask = [True]*11 + [True]*6 + [False]*X_dna.shape[1] #11 bead position, 6 chemical groups ADMHPS
            X_dna_point = (X_dna_point.T[mask]).T

            V_dna = np.array(V_dna).astype(float)

            # print(X_dna.shape)
            # print(X_dna_point.shape)

            data = dict(
                v_prot = torch.tensor(V_prot, dtype=torch.float32),
                x_prot = torch.tensor(X_prot, dtype=torch.float32),
                x_dna =  torch.tensor(X_dna, dtype=torch.float32),
                v_dna = torch.tensor(V_dna, dtype=torch.float32),
                x_dna_point = torch.tensor(X_dna_point, dtype=torch.float32),
                y_pwm0 = torch.tensor(Y_pwm[0], dtype=torch.float32),
                y_pwm1 = torch.tensor(Y_pwm[1], dtype=torch.float32),
                y_hard0 = torch.tensor(Y_hard[0], dtype=torch.float32),
                y_hard1 = torch.tensor(Y_hard[1], dtype=torch.float32),
                e_prot = torch.tensor(E_prot, dtype=torch.long).t().contiguous(),
                prot_vecs = torch.tensor(prot_vecs, dtype=torch.float32),
                dna_vecs = torch.tensor(dna_vecs, dtype=torch.float32),
                dna_mask0 = torch.tensor(dna_mask[0], dtype=torch.bool),
                dna_mask1 = torch.tensor(dna_mask[1], dtype=torch.bool),
                pwm_mask0 = torch.tensor(pwm_mask[0], dtype=torch.bool),
                pwm_mask1 = torch.tensor(pwm_mask[1], dtype=torch.bool)
            )
            
            data_list.append(data)

        if self.scale:
            if self.scaler is None:
                self.scaler = NodeScaler()
                for data in data_list:
                    self.scaler.update(data['x_dna'])
                self.scaler.fit()
                self.scaler = self.scaler.scaler

            if self.protein_scaler is None:
                self.protein_scaler = NodeScaler()
                for data in data_list:
                    self.protein_scaler.update(data['x_prot'][:,4:])
                     # except 4 atom type features on protein, pass non-onehot feature indices here
                self.protein_scaler.fit()
                self.protein_scaler = self.protein_scaler.scaler

            for data in data_list:
                data['x_dna'] = torch.tensor(self.scaler.transform(data['x_dna']), dtype=torch.float32)
                data['x_prot'][:,4:] = torch.tensor(self.protein_scaler.transform(data['x_prot'][:,4:]), dtype=torch.float32)
        
        return {
            "data": data_list,
            "file_name": self.file_names[idx]
        }
    