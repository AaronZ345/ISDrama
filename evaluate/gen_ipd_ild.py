import numpy as np

import torch

import torchaudio

from utils.stft import STFT, LogmelFilterBank

import tqdm

import argparse
from pathlib import Path

def resample_audio(waveform, orig_sr, target_sr=32000):
    """Resample audio waveform to a target sample rate."""
    if orig_sr != target_sr:
        resampler = torchaudio.transforms.Resample(
            orig_freq=orig_sr, 
            new_freq=target_sr,
            dtype=waveform.dtype
        )
        waveform = resampler(waveform)
    return waveform

def extract_feature(audio_path, output_dir, item_name=None):
    waveform, orig_sr = torchaudio.load(audio_path)
    if waveform.ndim != 2 or waveform.shape[0] != 2 or not waveform.shape[1]:
        raise ValueError(f"Expected nonempty stereo audio: {audio_path}")
    if orig_sr <= 0 or not torch.isfinite(waveform).all():
        raise ValueError(f"Invalid audio samples or sample rate: {audio_path}")
    if orig_sr != 32000:
        waveform = resample_audio(waveform, orig_sr, target_sr=32000)
    sr = 32000
    if waveform.shape[1] <= 512:
        raise ValueError(f"Audio must contain more than 512 samples at 32 kHz: {audio_path}")
    if not torch.isfinite(waveform).all():
        raise ValueError(f"Invalid resampled audio: {audio_path}")
    waveform = waveform.unsqueeze(0)  # (1, 2, samples)
    
    # Step 2: 应用STFT
    spectrogram_extractor = STFT(
        n_fft=1024, hop_length=320, win_length=1024, window='hann',
        center=True, pad_mode='reflect', freeze_parameters=True
    )
    
    logmel_extractor = LogmelFilterBank(
        sr=32000, n_fft=1024, n_mels=128, fmin=50, 
        fmax=14000, ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True
    )
    
    B, C, T = waveform.shape
    # print(f'waveform shape: {waveform.shape}')

    # Get STFT features
    waveform_flat = waveform.reshape(B * C, T)
    real, imag = spectrogram_extractor(waveform_flat)  # (2, 513, T)
    
    # Split real and imaginary parts for left and right channels
    real_left = real[0]  # (513, T)
    imag_left = imag[0]
    real_right = real[1]
    imag_right = imag[1]

    # Calculate IPD (Interaural Phase Difference)
    phase = torch.atan2(imag_right, real_right) - torch.atan2(imag_left, real_left)
    
    # Calculate ILD (Interaural Level Difference)
    mag_left = torch.sqrt(real_left**2 + imag_left**2)  # (513, T)
    mag_right = torch.sqrt(real_right**2 + imag_right**2)
    epsilon = 1e-10
    ILD = 20 * torch.log10((mag_right + epsilon) / (mag_left + epsilon))  # (513, T)

    # add batch dimension
    phase = phase.squeeze(0)
    ILD = ILD.squeeze(0)  # (1, 513, T)
    # print(f"IPD's shape: {IPD.shape}")
    # print(f"ILD's shape: {ILD.shape}")
    
    # Apply log-mel filter bank
    melW = logmel_extractor.melW  # (128, 513)
    # print(f'melW shape: {melW.shape}')
    IPD_mel = torch.atan2(torch.sin(phase) @ melW, torch.cos(phase) @ melW)
    ILD_mel = torch.matmul(ILD, melW)
    if not torch.isfinite(IPD_mel).all() or not torch.isfinite(ILD_mel).all():
        raise ValueError(f"Non-finite features: {audio_path}")
    
    # Turn into mel spectrograms and remove batch dimension
    IPD_mel = IPD_mel.squeeze(0).numpy()  # (T, 128)
    ILD_mel = ILD_mel.squeeze(0).numpy()
    
    # print(f"Final features shape: IPD {IPD_mel.shape}, ILD {ILD_mel.shape}")
    
    # Save the features to a .npy file
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / ((item_name or Path(audio_path).stem) + '_feature.npy')
    np.save(output_path, np.stack((IPD_mel, ILD_mel)), allow_pickle=False)
    
    return IPD_mel, ILD_mel

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract IPD and ILD features from audio files.")
    parser.add_argument('--audio-dir', type=str, required=True, help='Directory containing audio files.')
    parser.add_argument('--output-dir', type=str, default='./features', help='Directory to save extracted features.')
    args = parser.parse_args()
    audio_dir = Path(args.audio_dir)
    audio_files = sorted(path for path in audio_dir.glob("*.wav") if path.is_file())
    nested = not audio_files
    if nested:
        audio_files = sorted(path for path in audio_dir.glob("*/binaural.wav") if path.is_file())
    if not audio_files:
        parser.error(f"No WAV files found in {audio_dir}")
    for audio_file in tqdm.tqdm(audio_files,desc='extarcting ipd and ild'):
        extract_feature(audio_file, args.output_dir, audio_file.parent.name if nested else audio_file.stem)
