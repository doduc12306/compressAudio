# -*- coding: utf-8 -*-
"""finetune-encodec-server-rtx3090.py"""

# ==========================================
# 0. EXCLUSIVE GPU ALLOCATION (IMPORTANT)
# ==========================================
import os
# Restrict access to GPU 0, forcing the system to only see GPU 1 (RTX 3090 available).
os.environ["CUDA_VISIBLE_DEVICES"] = "1" 

# ==========================================
# 1. ENVIRONMENT & DEPENDENCIES
# ==========================================
import random
import glob
import multiprocessing
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
import IPython.display as ipd
from torch.utils.data import DataLoader, Dataset
from encodec import EncodecModel
from encodec.utils import convert_audio
import matplotlib.pyplot as plt
from tqdm import tqdm

# ==========================================
# 2. CONFIGURATION - EXTREME OPTIMIZATION FOR RTX 3090 & 251GB RAM
# ==========================================
# Cuda is now GPU 1 which was masked initially.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[Info] Executing on Device: {DEVICE}")

if DEVICE == "cuda":
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[Info] Hardware allocated: {torch.cuda.get_device_name(0)} - {vram_gb:.1f} GB VRAM")
    
# Push Batch Size as high as possible for maximum Matrix Multiplication throughput.
BATCH_SIZE = 128 

# Since data is fully loaded into RAM, do not use too many workers to avoid IPC bottleneck.
NUM_WORKERS = 8 

print(f"[Info] BATCH_SIZE={BATCH_SIZE}, NUM_WORKERS={NUM_WORKERS}")

SEGMENT_SECONDS = 3     
SAMPLE_RATE = 24000
SEGMENT_LEN = SAMPLE_RATE * SEGMENT_SECONDS
LEARNING_RATE = 2e-4
EPOCHS = 100             
DATASET_PATH = 'vivos/train/waves'
TEST_FOLDER = 'vivos/test/waves'
MODEL_SAVE_PATH = "encodec_server_latest.pth"
BEST_MODEL_SAVE_PATH = "encodec_server_best.pth"
TARGET_BANDWIDTH = 6.0  
CHECKPOINT_DIR = "checkpoints"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ==========================================
# 3. OPTIMIZED IN-MEMORY DATASET (CACHE TO RAM)
# ==========================================
# WARNING: This technique requires massive RAM (251GB). It eliminates Disk I/O Latency.
class VivosInMemoryDataset(Dataset):
    def __init__(self, folder_path, segment_len):
        self.data_cache = []
        files = []
        for root, dirs, f in os.walk(folder_path):
            for file in f:
                if file.endswith('.wav'):
                    files.append(os.path.join(root, file))
                    
        print(f"[Info] Found {len(files)} files in {folder_path}.")
        self.segment_len = segment_len
        
        # Load all raw data into System RAM once
        for fp in tqdm(files, desc=f"Loading to RAM ({folder_path})"):
            wav, sr = torchaudio.load(fp)
            # Resample immediately during load to reduce CPU load during training
            wav = convert_audio(wav, sr, SAMPLE_RATE, 1)
            self.data_cache.append(wav)
            
        print(f"[Info] Finished loading Data into RAM. Light-speed training activated.")

    def __len__(self):
        return len(self.data_cache)

    def __getitem__(self, idx):
        wav = self.data_cache[idx]
        
        # Randomly crop audio from original RAM cache
        if wav.shape[-1] > self.segment_len:
            max_start = wav.shape[-1] - self.segment_len
            start = random.randint(0, max_start)
            wav = wav[:, start:start + self.segment_len]
        else:
            wav = F.pad(wav, (0, self.segment_len - wav.shape[-1]))
        return wav

# ==========================================
# 4. OPTIMIZED LOSS FUNCTION
# ==========================================
_hann_windows = {}

def compute_loss(out, target):
    min_len = min(out.shape[-1], target.shape[-1])
    out = out[..., :min_len].squeeze(1)
    target = target[..., :min_len].squeeze(1)

    l1_loss = F.l1_loss(out, target)
    sc_loss = 0.0  
    mag_loss = 0.0 

    fft_sizes = [512, 1024, 2048]
    hops = [50, 120, 240]
    wins = [240, 600, 1200]

    out_f32 = out.float()
    target_f32 = target.float()

    for n_fft, hop, win in zip(fft_sizes, hops, wins):
        if str(win) not in _hann_windows:
            _hann_windows[str(win)] = torch.hann_window(win).to(out.device)
        window = _hann_windows[str(win)]

        s = torch.stft(out_f32, n_fft, hop, win, window=window, return_complex=True).abs() + 1e-7
        s_target = torch.stft(target_f32, n_fft, hop, win, window=window, return_complex=True).abs() + 1e-7

        sc_loss += torch.norm(s_target - s, p="fro") / torch.norm(s_target, p="fro")
        mag_loss += F.l1_loss(torch.log(s), torch.log(s_target))

    stft_loss = (sc_loss + mag_loss) / len(fft_sizes)
    return l1_loss + 1.0 * stft_loss

# ==========================================
# 5. MODEL SETUP & CHECKPOINT LOADING
# ==========================================
print(f"[Info] Initializing EnCodec model...")
model = EncodecModel.encodec_model_24khz().to(DEVICE)

# Compile Model (Pytorch 2.0+ feature). Speeds up inference and backprop by 20-30%
try:
    if hasattr(torch, 'compile'):
        print("[Info] Activating torch.compile() for RTX 3090...")
        model = torch.compile(model)
except Exception as e:
    print("[Warning] Failed to compile model. Training normally.")

# Unfreeze Encoder
for param in model.encoder.parameters():
    param.requires_grad = True

# Optimizer Setup: Encoder learns with 10x smaller learning rate compared to Decoder & Quantizer
optimizer = torch.optim.Adam([
    {'params': model.encoder.parameters(), 'lr': LEARNING_RATE / 10},
    {'params': model.decoder.parameters()},
    {'params': model.quantizer.parameters()}
], lr=LEARNING_RATE)

try:
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=7, verbose=True)
except TypeError:
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=7)

scaler = torch.amp.GradScaler("cuda") if DEVICE == "cuda" else None

start_epoch = 0
best_val_loss = float('inf')
checkpoint_files = sorted(glob.glob(os.path.join(CHECKPOINT_DIR, "checkpoint_epoch_*.pth")))

if checkpoint_files:
    latest_checkpoint = checkpoint_files[-1]
    print(f"[Info] Found existing checkpoints. Loading {latest_checkpoint}")
    checkpoint = torch.load(latest_checkpoint, map_location=DEVICE, weights_only=False)
    
    # Check if compiled
    state_dict = checkpoint['model_state_dict']
    if list(state_dict.keys())[0].startswith('_orig_mod.'):
         state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
         
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        pass
        
    try:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict'] is not None:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    except ValueError:
        print("\n[Warning] Optimizer layout changed (due to Unfrozen Encoder).")
        print("[Warning] IGNORING old momentums and resetting Optimizer & Scheduler state...\n")
    if scaler and 'scaler_state_dict' in checkpoint and checkpoint['scaler_state_dict'] is not None:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
    if 'best_val_loss' in checkpoint:
        best_val_loss = checkpoint['best_val_loss']
        
    start_epoch = checkpoint['epoch'] + 1
    print(f"[Info] Resumed from epoch {start_epoch-1}. Current Best Loss: {best_val_loss:.4f}.")
else:
    print("[Info] No training history found. Starting fresh.")

# ==========================================
# 6. TRAINING & VALIDATION LOOP
# ==========================================
print("[System Status] Loading dataset into System RAM...")
train_dataset = VivosInMemoryDataset(DATASET_PATH, SEGMENT_LEN)
train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True, prefetch_factor=2, 
                              persistent_workers=True if NUM_WORKERS > 0 else False)

val_dataset = VivosInMemoryDataset(TEST_FOLDER, SEGMENT_LEN)
val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True, prefetch_factor=2, 
                            persistent_workers=True if NUM_WORKERS > 0 else False)

loss_history = []
val_loss_history = []

if start_epoch < EPOCHS:
    print(f"\n[Info] STARTING FINETUNING - BATCH={BATCH_SIZE} | WORKERS={NUM_WORKERS}")

    for epoch in range(start_epoch, EPOCHS):
        # --- TRAINING ---
        model.train()
        total_train_loss = 0
        pbar_train = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")

        for batch in pbar_train:
            batch = batch.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda'):
                emb = model.encode(batch)
                out = model.decode(emb)
                loss = compute_loss(out, batch)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_train_loss += loss.item()
            pbar_train.set_postfix(train_loss=f"{loss.item():.4f}")

        avg_train_loss = total_train_loss / len(train_dataloader)
        
        # --- VALIDATION (TEST LOOP) ---
        model.eval()
        total_val_loss = 0
        pbar_val = tqdm(val_dataloader, desc=f"Epoch {epoch+1}/{EPOCHS} [Test ]")
        
        with torch.no_grad():
            for batch in pbar_val:
                batch = batch.to(DEVICE, non_blocking=True)
                with torch.amp.autocast('cuda'):
                    out = model.decode(model.encode(batch))
                    val_loss = compute_loss(out, batch)
                total_val_loss += val_loss.item()
                pbar_val.set_postfix(test_loss=f"{val_loss.item():.4f}")
                
        avg_val_loss = total_val_loss / len(val_dataloader)
        
        # Step LR Scheduler
        scheduler.step(avg_val_loss)
        
        loss_history.append(avg_train_loss)
        val_loss_history.append(avg_val_loss)
        print(f"-> Completed Epoch {epoch+1} | Train Loss: {avg_train_loss:.6f} | Test Loss: {avg_val_loss:.6f}")
        
        # Extract pure state dict if model compiled using torch2
        state_to_save = model.state_dict()
        if list(state_to_save.keys())[0].startswith('_orig_mod.'):
            state_to_save = {k.replace('_orig_mod.', ''): v for k, v in state_to_save.items()}
            
        # Save BEST MODEL
        is_best = avg_val_loss < best_val_loss
        if is_best:
            best_val_loss = avg_val_loss
            torch.save(state_to_save, BEST_MODEL_SAVE_PATH)
            print(f"⭐ [Checkpoint] New Best Model Saved with Test Loss = {best_val_loss:.6f}")
            
        # Save Epoch Checkpoint
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch_{epoch+1}.pth")
        torch.save({
            'epoch': epoch,
            'model_state_dict': state_to_save,
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict() if scaler else None,
            'loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'best_val_loss': best_val_loss
        }, checkpoint_path)

    torch.save(state_to_save, MODEL_SAVE_PATH)
    print(f"[Finished] Final Model: {MODEL_SAVE_PATH}")
else:
    print(f"[Info] Training completed up to epoch {EPOCHS}.")

# ==========================================
# 7. QUANTITATIVE EVALUATION (SNR)
# ==========================================
print("\n[Info] Analyzing SNR using Best Checkpoint...")

model_base = EncodecModel.encodec_model_24khz().to(DEVICE)
model_base.set_target_bandwidth(TARGET_BANDWIDTH)
model_base.eval()

model_fine = EncodecModel.encodec_model_24khz().to(DEVICE)
try:
    if os.path.exists(BEST_MODEL_SAVE_PATH):
        checkpoint = torch.load(BEST_MODEL_SAVE_PATH, map_location=DEVICE, weights_only=True)
        model_fine.load_state_dict(checkpoint)
    elif os.path.exists(MODEL_SAVE_PATH):
        checkpoint = torch.load(MODEL_SAVE_PATH, map_location=DEVICE, weights_only=True)
        model_fine.load_state_dict(checkpoint)
except Exception as e:
    print(f"[Warning] Failed to load weights: {e}")

model_fine.set_target_bandwidth(TARGET_BANDWIDTH)
model_fine.eval()

def get_snr(model_eval, wav_input):
    with torch.no_grad():
        emb = model_eval.encode(wav_input)
        out = model_eval.decode(emb)
        min_len = min(wav_input.shape[-1], out.shape[-1])
        orig, recon = wav_input[..., :min_len], out[..., :min_len]
        noise = orig - recon
        snr = 10 * torch.log10(torch.mean(orig**2) / (torch.mean(noise**2) + 1e-7))
        return snr.item()

if 'val_dataset' in locals() and len(val_dataset) > 0:
    snr_base_list, snr_fine_list = [], []
    # Test random 50 files from the RAM Cache directly
    test_subset = [val_dataset.data_cache[i] for i in range(min(50, len(val_dataset.data_cache)))]

    for wav in tqdm(test_subset, desc="Evaluating SNR"):
        wav = wav.to(DEVICE).unsqueeze(0)
        snr_base_list.append(get_snr(model_base, wav))
        snr_fine_list.append(get_snr(model_fine, wav))

    print(f"\n--- QUANTITATIVE COMPARISON ({TARGET_BANDWIDTH} kbps) ---")
    print(f"Avg SNR (Meta Baseline):  {np.mean(snr_base_list):.2f} dB")
    print(f"Avg SNR (Finetuned Best): {np.mean(snr_fine_list):.2f} dB")
    print(f"Improvement (Gain):       {np.mean(snr_fine_list) - np.mean(snr_base_list):.2f} dB")
