import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import glob
from tqdm import tqdm
from model_dgas import DGAS_UNet

# --- DETECÇÃO DE HARDWARE ---
if torch.cuda.is_available():
    DEVICE = 'cuda'
    BATCH_SIZE = 16    # RTX 3090/4090 aguenta 16 ou 32
    NUM_WORKERS = 4    # RunPod tem muitos CPUs
    PIN_MEMORY = True
elif torch.backends.mps.is_available():
    DEVICE = 'mps'
    BATCH_SIZE = 4     # Mac
    NUM_WORKERS = 0    # Mac não gosta de multiprocessamento no DataLoader
    PIN_MEMORY = False
else:
    DEVICE = 'cpu'
    BATCH_SIZE = 2
    NUM_WORKERS = 0
    PIN_MEMORY = False

CONFIG = {
    'learning_rate': 1e-3,
    'epochs': 100, 
    'data_path': './dataset_tensors',
    'checkpoint_dir': './checkpoints'
}

print(f"🚀 MOTOR DE TREINO: {DEVICE.upper()} | Batch: {BATCH_SIZE} | Workers: {NUM_WORKERS}")

class DGASDataset(Dataset):
    def __init__(self, data_dir):
        self.files = sorted(glob.glob(os.path.join(data_dir, "*.pt")))
        if len(self.files) == 0: print("⚠️ ERRO: Pasta vazia!")
            
    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        try:
            data = torch.load(self.files[idx], weights_only=False)
        except:
            return self.__getitem__((idx + 1) % len(self)) 

        if 'vocals' not in data: return self.__getitem__((idx + 1) % len(self))
        base_shape = data['vocals']['shape'] # (Freq, Time)

        def densify(sparse_dict, target_shape):
            dense = torch.zeros((3, target_shape[0], target_shape[1]), dtype=torch.float32)
            if sparse_dict is None: return dense
            
            coords = sparse_dict['coords'].long() # [Time, Freq]
            feats = sparse_dict['feats'].float()
            
            # CORREÇÃO DE EIXOS CRÍTICA
            f_idx = torch.clamp(coords[:, 1], 0, target_shape[0]-1)
            t_idx = torch.clamp(coords[:, 0], 0, target_shape[1]-1)
            
            dense[0, f_idx, t_idx] = feats[:, 0]
            dense[1, f_idx, t_idx] = feats[:, 1]
            dense[2, f_idx, t_idx] = feats[:, 2]
            return dense

        vox = densify(data.get('vocals'), base_shape)
        bg = densify(data.get('drums'), base_shape) + \
             densify(data.get('bass'), base_shape) + \
             densify(data.get('other'), base_shape)
        
        mixture = vox + bg
        return mixture, vox, bg

class DGASMaskLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()
        
    def forward(self, pred_mask, target_vox, target_bg):
        # MÁSCARA IDEAL (Soft Masking)
        mag_vox = target_vox[:, 0:1, :, :]
        mag_bg = target_bg[:, 0:1, :, :]
        target_mask = mag_vox / (mag_vox + mag_bg + 1e-6)
        target_mask = torch.clamp(target_mask, 0.0, 1.0)
        return self.l1(pred_mask, target_mask)

def train():
    os.makedirs(CONFIG['checkpoint_dir'], exist_ok=True)
    
    dataset = DGASDataset(CONFIG['data_path'])
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, 
                            drop_last=True, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    
    model = DGAS_UNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])
    criterion = DGASMaskLoss()
    
    print(f"🏋️‍♂️ Dataset: {len(dataset)} chunks.")

    for epoch in range(CONFIG['epochs']):
        model.train()
        pbar = tqdm(dataloader, desc=f"Ep {epoch+1}/{CONFIG['epochs']}")
        
        for mix, target_vox, target_bg in pbar:
            mix, target_vox, target_bg = mix.to(DEVICE), target_vox.to(DEVICE), target_bg.to(DEVICE)
            
            m_vox, _, _, _ = model(mix)
            loss = criterion(m_vox, target_vox, target_bg)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            pbar.set_postfix({'Loss': f"{loss.item():.4f}"})
            
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), f"{CONFIG['checkpoint_dir']}/dgas_epoch_{epoch+1}.pth")

if __name__ == "__main__":
    train()