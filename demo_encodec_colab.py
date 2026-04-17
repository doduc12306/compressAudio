import os
import glob
import random
import io
import torch
import torchaudio
from encodec import EncodecModel
from encodec.utils import convert_audio
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import gradio as gr

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[*] Using device: {device}")

# Replace with standard paths so it works seamlessly if they clone into colab
BASE_DIR = "/content/drive/MyDrive/encodec_finetuning"
CHECKPOINT_PATH = f"{BASE_DIR}/encodec_server_best.pth"
TRAIN_DIR = f"{BASE_DIR}/vivos/train/"

# Get list of train files for demo
train_wavs = glob.glob(f"{TRAIN_DIR}/**/*.wav", recursive=True)
print(f"[*] Found {len(train_wavs)} training audio files.")

# Initialize Baseline Model
print("[*] Initializing Meta Baseline...")
model_base = EncodecModel.encodec_model_24khz().to(device)
model_base.eval()

# Initialize Finetuned Model
print("[*] Initializing Finetuned Model...")
model_fine = EncodecModel.encodec_model_24khz().to(device)

if os.path.exists(CHECKPOINT_PATH):
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        checkpoint_dict = checkpoint['model_state_dict']
    elif isinstance(checkpoint, dict) and list(checkpoint.keys())[0].startswith('_orig_mod.'):
        checkpoint_dict = {k.replace('_orig_mod.', ''): v for k, v in checkpoint.items()}
    else:
        checkpoint_dict = checkpoint
    
    model_fine.load_state_dict(checkpoint_dict, strict=False)
    print("[✓] Finetuned checkpoint loaded successfully!")
else:
    print(f"[!] WARNING: Checkpoint not found at {CHECKPOINT_PATH}. Using baseline for both.")

model_fine.eval()
print("[✓] Models ready!")

def get_random_train_audio():
    if train_wavs:
        return random.choice(train_wavs)
    return None

def calc_snr(out, target):
    min_len = min(out.shape[-1], target.shape[-1])
    o = out[..., :min_len]
    t = target[..., :min_len]
    noise = t - o
    snr = 10 * torch.log10(torch.mean(t**2) / (torch.mean(noise**2) + 1e-7))
    return snr.item()

def process_audio(audio_path, target_bw):
    if not audio_path:
        return None, None, None, "Please provide an audio file (Record or Upload).", None
    
    bw_options = [1.5, 3.0, 6.0, 12.0, 24.0]
    target_bw = min(bw_options, key=lambda x: abs(x - target_bw))
    
    try:
        wav, sr = torchaudio.load(audio_path)
    except Exception as e:
        return None, None, None, f"Error processing audio: {e}", None

    wav = convert_audio(wav, sr, 24000, 1)
    wav = wav.unsqueeze(0).to(device)
    
    model_base.set_target_bandwidth(target_bw)
    model_fine.set_target_bandwidth(target_bw)
    
    with torch.no_grad():
        with torch.amp.autocast('cuda') if device == "cuda" else torch.autocast('cpu'):
            out_base = model_base.decode(model_base.encode(wav))
            out_fine = model_fine.decode(model_fine.encode(wav))
        
    snr_base = calc_snr(out_base, wav)
    snr_fine = calc_snr(out_fine, wav)
    
    duration = wav.shape[-1] / 24000
    orig_size_kb = (duration * 24000 * 2) / 1024
    comp_size_kb = (duration * target_bw * 1000 / 8) / 1024
    comp_ratio = orig_size_kb / comp_size_kb if comp_size_kb > 0 else 0
    
    info_text = f"Target Bandwidth: {target_bw} kbps\n"
    info_text += f"Audio Duration  : {duration:.2f} s\n"
    info_text += f"Original Size   : {orig_size_kb:.1f} KB\n"
    info_text += f"Compressed Size : {comp_size_kb:.1f} KB ({comp_ratio:.1f}x smaller)\n\n"
    info_text += f"Baseline SNR    : {snr_base:.2f} dB\n"
    info_text += f"Finetuned SNR   : {snr_fine:.2f} dB\n"
    info_text += "-"*35 + "\n"
    info_text += f"Improvement     : {snr_fine - snr_base:.2f} dB"
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 12))
    plt.style.use('default')
    
    def plot_spec(ax, x, title):
        X = librosa.stft(x.squeeze().cpu().numpy())
        Xdb = librosa.amplitude_to_db(abs(X))
        librosa.display.specshow(Xdb, sr=24000, x_axis='time', y_axis='log', ax=ax, cmap='viridis')
        ax.set_title(title)
        
    plot_spec(axes[0], wav, "Original Audio Spectrogram (24kHz)")
    plot_spec(axes[1], out_base, f"Baseline Compressed Spectrogram ({target_bw} kbps)")
    plot_spec(axes[2], out_fine, f"Finetuned Compressed Spectrogram ({target_bw} kbps)")
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    spec_img = Image.open(buf)
    plt.close() 
    
    orig_audio = (24000, wav.squeeze().cpu().numpy())
    base_audio = (24000, out_base.squeeze().cpu().numpy())
    fine_audio = (24000, out_fine.squeeze().cpu().numpy())
    
    return orig_audio, base_audio, fine_audio, info_text, spec_img

# 4. Build & Launch Gradio UI

with gr.Blocks(title="EnCodec Live Demo", theme=gr.themes.Base()) as demo:
    gr.Markdown("# EnCodec Audio Compression - Live Demo")
    gr.Markdown("Interactive real-time audio compression test between **Original EnCodec (Baseline)** and **Finetuned Model**.")
    
    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(value="/content/drive/MyDrive/encodec_finetuning/vivos/train/waves/VIVOSSPK22/VIVOSSPK22_047.wav", type="filepath", label="Input Audio (Mic / Upload / Dataset)")
            
            sample_btn = gr.Button("Load Random Audio from Train Set", variant="secondary")
            
            bw_slider = gr.Slider(minimum=1.5, maximum=24.0, step=1.5, value=10.5, 
                                  label="Compression Bandwidth (Bitrate - kbps)", 
                                  info="Supported: 1.5, 3.0, 6.0, 12.0, 24.0 kbps")
            
            process_btn = gr.Button("Process & Compress", variant="primary")
            
        with gr.Column(scale=1):
            info_out = gr.Textbox(label="Evaluation Metrics (SNR, Bitrate & Size)", lines=10, elem_classes="metric-box")
            orig_out = gr.Audio(label="Original Audio (24 kHz)")
            
    gr.Markdown("### Playback Comparison")
    with gr.Row():
        base_out = gr.Audio(label="Result: Meta Baseline")
        fine_out = gr.Audio(label="Result: Finetuned Model")
        
    gr.Markdown("### Spectrogram Comparison")
    spec_out = gr.Image(label="Spectrograms")
    
    sample_btn.click(fn=get_random_train_audio, inputs=[], outputs=[audio_input])
    
    process_btn.click(fn=process_audio, 
                      inputs=[audio_input, bw_slider], 
                      outputs=[orig_out, base_out, fine_out, info_out, spec_out])

if __name__ == "__main__":
    demo.launch(debug=True, share=True)
