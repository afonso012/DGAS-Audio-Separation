import os
import torch
import librosa
import numpy as np
import warnings
from tqdm import tqdm
from pathlib import Path

warnings.filterwarnings("ignore")

CONFIG = {
    'sample_rate': 44100,
    'n_fft': 4096,
    'hop_length': 441,
    'chunk_size': 6.0,
    'min_energy_db': -60.0,
    'target_stems': ['vocals', 'drums', 'bass', 'other'],
    'output_dir': './dataset_tensors' # Pasta Local
}

def audio_to_sparse_tensor(y, sr):
    D = librosa.stft(y, n_fft=CONFIG['n_fft'], hop_length=CONFIG['hop_length'])
    magnitude = np.abs(D)
    phase = np.angle(D)
    
    mag_db = librosa.amplitude_to_db(magnitude, ref=np.max)
    sin_phase = np.sin(phase)
    cos_phase = np.cos(phase)
    
    # Threshold Dinâmico
    peak_energy = np.max(mag_db)
    dynamic_thresh = max(peak_energy - 50.0, CONFIG['min_energy_db'])
    mask = mag_db > dynamic_thresh
    
    if np.sum(mask) < 100: return None

    f_idx, t_idx = np.where(mask)
    coords = np.stack([t_idx, f_idx], axis=1).astype(np.int16)
    
    val_mag = mag_db[mask]
    val_mag = (val_mag - val_mag.min()) / (val_mag.max() - val_mag.min() + 1e-6)
    
    feats = np.stack([val_mag, sin_phase[mask], cos_phase[mask]], axis=1).astype(np.float16)
    
    return {
        'coords': torch.from_numpy(coords),
        'feats': torch.from_numpy(feats),
        'shape': torch.tensor(mag_db.shape, dtype=torch.int16)
    }

def process_track_folder(track_path, output_base):
    track_name = track_path.name
    stems = {}
    min_len = float('inf')
    
    for stem_name in CONFIG['target_stems']:
        file_path = track_path / f"{stem_name}.wav"
        if not file_path.exists(): return
        y, sr = librosa.load(file_path, sr=CONFIG['sample_rate'], mono=True)
        stems[stem_name] = y
        min_len = min(min_len, len(y))
    
    for s in stems: stems[s] = stems[s][:min_len]

    samples_per_chunk = int(CONFIG['chunk_size'] * CONFIG['sample_rate'])
    num_chunks = min_len // samples_per_chunk
    
    saved_count = 0
    for i in range(num_chunks):
        start = i * samples_per_chunk
        end = start + samples_per_chunk
        chunk_pack = {}
        valid_chunk = True
        
        for name, audio in stems.items():
            audio_chunk = audio[start:end]
            tensor_data = audio_to_sparse_tensor(audio_chunk, CONFIG['sample_rate'])
            if tensor_data is None and name == 'vocals': 
                valid_chunk = False
                break
            chunk_pack[name] = tensor_data
            
        if valid_chunk:
            save_path = output_base / f"{track_name}_chunk{i:03d}.pt"
            torch.save(chunk_pack, save_path)
            saved_count += 1
    return saved_count

if __name__ == "__main__":
    RAW_DATASET_PATH = Path("./raw_musdb18") 
    OUTPUT_PATH = Path(CONFIG['output_dir'])
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    
    tracks = list(RAW_DATASET_PATH.rglob("vocals.wav"))
    track_folders = sorted(list(set([t.parent for t in tracks])))
    
    print(f"🏭 DGAS FACTORY: {len(track_folders)} músicas.")
    pbar = tqdm(track_folders)
    total = 0
    for folder in pbar:
        try:
            count = process_track_folder(folder, OUTPUT_PATH)
            if count: total += count
        except Exception as e: print(f"Erro: {e}")
            
    print(f"✅ Concluído: {total} tensores gerados.")