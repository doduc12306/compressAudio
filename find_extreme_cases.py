import os
import glob
import torch
import torchaudio
from encodec import EncodecModel
from encodec.utils import convert_audio
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

class VivosAudioDataset(Dataset):
    def __init__(self, file_paths):
        self.file_paths = file_paths
        self.audio_cache = []
        
        print(f"Pre-loading {len(file_paths)} audio files to memory...")
        from concurrent.futures import ThreadPoolExecutor
        
        def load_audio(path):
            try:
                wav, sr = torchaudio.load(path)
                wav = convert_audio(wav, sr, 24000, 1)
                return wav.squeeze(0), path
            except Exception:
                return None, path
                
        # Limit max_workers for Colab
        with ThreadPoolExecutor(max_workers=4) as executor:
            self.audio_cache = list(tqdm(executor.map(load_audio, file_paths), total=len(file_paths), desc="Caching RAM"))

    def __len__(self):
        return len(self.audio_cache)

    def __getitem__(self, idx):
        return self.audio_cache[idx]

def collate_fn(batch):
    batch = [b for b in batch if b[0] is not None]
    if not batch:
        return None, None, None
    wavs = [b[0] for b in batch]
    paths = [b[1] for b in batch]
    
    lengths = torch.tensor([w.shape[-1] for w in wavs])
    padded_wavs = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True)
    padded_wavs = padded_wavs.unsqueeze(1) 
    return padded_wavs, lengths, paths

def calc_snr_batch(out, target, lengths):
    snrs = []
    for i in range(out.size(0)):
        length = lengths[i].item()
        min_len = min(out.size(-1), target.size(-1), length)
        o = out[i, ..., :min_len]
        t = target[i, ..., :min_len]
        noise = t - o
        snr = 10 * torch.log10(torch.mean(t**2) / (torch.mean(noise**2) + 1e-7))
        snrs.append(snr.item())
    return snrs

def main():
    torch.backends.cudnn.benchmark = True
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Colab typical paths
    BASE_DIR = "/content/drive/MyDrive/encodec_finetuning"
    CHECKPOINT_PATH = f"{BASE_DIR}/encodec_server_best.pth"
    VIVOS_DIR = f"{BASE_DIR}/vivos"
    TARGET_BW = 6.0

    print(f"Scanning file list in: {VIVOS_DIR}")
    test_wavs = glob.glob(f"{VIVOS_DIR}/train/**/*.wav", recursive=True) + glob.glob(f"{VIVOS_DIR}/test/**/*.wav", recursive=True)
    
    if not test_wavs:
        print(f"Warning: No audio files found in {VIVOS_DIR}.")
        return

    print(f"Found {len(test_wavs)} audio files.")

    print("Initializing Meta Baseline...")
    model_base = EncodecModel.encodec_model_24khz().to(device)
    model_base.set_target_bandwidth(TARGET_BW)
    model_base.eval()

    print("Initializing Finetuned Model...")
    model_fine = EncodecModel.encodec_model_24khz().to(device)
    model_fine.set_target_bandwidth(TARGET_BW)
    
    if os.path.exists(CHECKPOINT_PATH):
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            checkpoint_dict = checkpoint['model_state_dict']
        elif isinstance(checkpoint, dict) and list(checkpoint.keys())[0].startswith('_orig_mod.'):
            checkpoint_dict = {k.replace('_orig_mod.', ''): v for k, v in checkpoint.items()}
        else:
            checkpoint_dict = checkpoint
            
        try:
            model_fine.load_state_dict(checkpoint_dict, strict=False)
            print("Loaded finetuned checkpoint successfully.")
        except Exception as e:
            print(f"ERROR loading checkpoint: {e}")
            return
    else:
        print(f"WARNING: Checkpoint at {CHECKPOINT_PATH} does not exist.")

    model_fine.eval()

    # T4 Optimization: Lower batch size and num_workers for Colab constraints
    BATCH_SIZE = 32
    dataset = VivosAudioDataset(test_wavs)
    dataloader = DataLoader(
        dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=2, 
        collate_fn=collate_fn, 
        pin_memory=True
    )

    best_improvement = -float('inf')
    best_file = None
    best_metrics = None

    worst_improvement = float('inf')
    worst_file = None
    worst_metrics = None

    print(f"\nProceeding with Batched Evaluation (Batch={BATCH_SIZE})...")
    
    with torch.no_grad():
        for padded_wavs, lengths, paths in tqdm(dataloader, desc="Evaluating", leave=False):
            if padded_wavs is None:
                continue
                
            padded_wavs = padded_wavs.to(device, non_blocking=True)

            with torch.amp.autocast('cuda'):
                out_base = model_base.decode(model_base.encode(padded_wavs))
                out_fine = model_fine.decode(model_fine.encode(padded_wavs))
                
            snrs_base = calc_snr_batch(out_base, padded_wavs, lengths)
            snrs_fine = calc_snr_batch(out_fine, padded_wavs, lengths)
            
            for i in range(len(paths)):
                improvement = snrs_fine[i] - snrs_base[i]
                path = paths[i]
                sb = snrs_base[i]
                sf = snrs_fine[i]

                if improvement > best_improvement:
                    best_improvement = improvement
                    best_file = path
                    best_metrics = (sb, sf)

                if improvement < worst_improvement:
                    worst_improvement = improvement
                    worst_file = path
                    worst_metrics = (sb, sf)

    print("\n================ SUMMARY ================")
    
    if best_file:
        print("\nFILE WITH HIGHEST IMPROVEMENT:")
        print(f"Path          : {best_file}")
        print(f"Baseline SNR  : {best_metrics[0]:.2f} dB")
        print(f"Finetuned SNR : {best_metrics[1]:.2f} dB")
        print(f"Improvement   : +{best_improvement:.2f} dB")
        
    if worst_file:
        print("\nFILE WITH LOWEST IMPROVEMENT:")
        print(f"Path          : {worst_file}")
        print(f"Baseline SNR  : {worst_metrics[0]:.2f} dB")
        print(f"Finetuned SNR : {worst_metrics[1]:.2f} dB")
        print(f"Variance      : {worst_improvement:.2f} dB")

if __name__ == "__main__":
    main()
