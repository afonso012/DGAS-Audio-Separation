import torch
import librosa
import soundfile as sf
import numpy as np
import os
from model_dgas import DGAS_UNet

# DETECÇÃO AUTOMÁTICA
if torch.cuda.is_available(): DEVICE = 'cuda'
elif torch.backends.mps.is_available(): DEVICE = 'mps'
else: DEVICE = 'cpu'

CONFIG = {
    'model_path': './checkpoints/dgas_epoch_100.pth', # AJUSTAR PARA O TEU MELHOR CHECKPOINT
    'input_file': './raw_musdb18/test/UmaMusicaQualquer/mixture.wav', # MUDAR ISTO
    'output_dir': './results',
    'sample_rate': 44100,
    'n_fft': 4096,
    'hop_length': 441,
    'chunk_duration': 6.0
}

def separate():
    print(f"🧠 Load Model em {DEVICE}...")
    model = DGAS_UNet().to(DEVICE)
    model.load_state_dict(torch.load(CONFIG['model_path'], map_location=DEVICE))
    model.eval()
    
    print(f"🎵 Processando: {CONFIG['input_file']}")
    y, sr = librosa.load(CONFIG['input_file'], sr=CONFIG['sample_rate'])
    D = librosa.stft(y, n_fft=CONFIG['n_fft'], hop_length=CONFIG['hop_length'])
    magnitude, phase = np.abs(D), np.angle(D)
    
    mag_db = librosa.amplitude_to_db(magnitude, ref=np.max)
    mag_norm = (mag_db - mag_db.min()) / (mag_db.max() - mag_db.min() + 1e-6)
    
    # Preparar Tensor
    full_tensor = torch.from_numpy(np.stack([mag_norm, np.sin(phase), np.cos(phase)])).float().to(DEVICE)
    
    # Fatiar e Inferir
    chunk_frames = int((CONFIG['chunk_duration'] * sr) / CONFIG['hop_length'])
    total_frames = full_tensor.shape[2]
    predicted_mask = torch.zeros((1, magnitude.shape[0], total_frames)).to(DEVICE)
    
    print("✂️ Separando...")
    for i in range(0, total_frames, chunk_frames):
        end = min(i + chunk_frames, total_frames)
        chunk = full_tensor[:, :, i:end].unsqueeze(0)
        
        # Padding
        orig_w = chunk.shape[3]
        pad_w = (orig_w // 16 + 1) * 16 - orig_w
        if pad_w > 0: chunk = torch.nn.functional.pad(chunk, (0, pad_w))
        
        with torch.no_grad():
            m_vox, _, _, _ = model(chunk)
            
        predicted_mask[:, :, i:end] = m_vox[:, 0, :, :orig_w]

    print("🔊 Reconstruindo...")
    mask_np = predicted_mask.squeeze().cpu().numpy()
    
    # APLICAÇÃO DA MÁSCARA (A Chave da Separação)
    vocals_D = (magnitude * mask_np) * np.exp(1j * phase)
    bg_D = (magnitude * (1 - mask_np)) * np.exp(1j * phase)
    
    rec_vocals = librosa.istft(vocals_D, hop_length=CONFIG['hop_length'])
    rec_bg = librosa.istft(bg_D, hop_length=CONFIG['hop_length'])
    
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    sf.write(f"{CONFIG['output_dir']}/final_vocals.wav", rec_vocals, sr)
    sf.write(f"{CONFIG['output_dir']}/final_bg.wav", rec_bg, sr)
    print("✅ FEITO! Verifica a pasta results/")

if __name__ == "__main__":
    separate()