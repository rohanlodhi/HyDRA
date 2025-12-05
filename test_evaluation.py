#!/usr/bin/env python3
"""
Test Evaluation Script for COUGHVID Model
Uses the saved best_model.pth to evaluate on test set
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
import timm
import numpy as np
import pandas as pd
import json
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix

print("=" * 70)
print("COUGHVID Test Evaluation")
print("=" * 70)

# Configuration
class Config:
    DATA_ROOT = "/mnt/sda/aadit_rohan"
    COUGHVID_PROCESSED = f"{DATA_ROOT}/coughvid_processed"
    SR = 16000
    DURATION = 4.0
    N_MELS = 128
    TARGET_LENGTH = 1024
    BATCH_SIZE = 16
    NUM_CLASSES = 3
    EMBED_DIM = 768
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

config = Config()
print(f"Device: {config.DEVICE}")

# Dataset class
class CoughvidDataset(Dataset):
    def __init__(self, data_dir, metadata_csv, config, augment=False):
        self.data_dir = Path(data_dir)
        self.config = config
        self.augment = augment
        
        self.metadata = pd.read_csv(metadata_csv)
        
        self.audio_paths = []
        self.labels = []
        
        for _, row in self.metadata.iterrows():
            uuid = row['uuid']
            label = row['label']
            
            for ext in ['.webm', '.ogg', '.wav', '.mp3']:
                audio_file = self.data_dir / f"{uuid}{ext}"
                if audio_file.exists():
                    self.audio_paths.append(str(audio_file))
                    self.labels.append(label)
                    break
        
        self.mel_transform = T.MelSpectrogram(
            sample_rate=config.SR,
            n_fft=1024,
            hop_length=512,
            n_mels=config.N_MELS,
            f_min=0,
            f_max=8000
        )
        
        self.amplitude_to_db = T.AmplitudeToDB(stype='power', top_db=80)
    
    def load_audio(self, path):
        waveform, sr = torchaudio.load(path)
        
        if sr != self.config.SR:
            resampler = T.Resample(sr, self.config.SR)
            waveform = resampler(waveform)
        
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        target_length = int(self.config.SR * self.config.DURATION)
        
        if waveform.shape[1] < target_length:
            padding = target_length - waveform.shape[1]
            waveform = F.pad(waveform, (0, padding))
        else:
            waveform = waveform[:, :target_length]
        
        return waveform
    
    def create_spectrogram(self, waveform):
        mel_spec = self.mel_transform(waveform)
        log_mel_spec = self.amplitude_to_db(mel_spec)
        
        log_mel_spec = (log_mel_spec - log_mel_spec.mean()) / (log_mel_spec.std() + 1e-6)
        log_mel_spec = log_mel_spec * 0.5
        
        if log_mel_spec.shape[-1] < self.config.TARGET_LENGTH:
            padding = self.config.TARGET_LENGTH - log_mel_spec.shape[-1]
            log_mel_spec = F.pad(log_mel_spec, (0, padding))
        else:
            log_mel_spec = log_mel_spec[:, :, :self.config.TARGET_LENGTH]
        
        return log_mel_spec.squeeze(0)
    
    def __len__(self):
        return len(self.audio_paths)
    
    def __getitem__(self, idx):
        waveform = self.load_audio(self.audio_paths[idx])
        spec = self.create_spectrogram(waveform)
        
        return {
            'clean': spec,
            'label': self.labels[idx]
        }

# Model class
class PatchMixClassifier(nn.Module):
    def __init__(self, num_classes=3, embed_dim=768):
        super(PatchMixClassifier, self).__init__()
        
        self.encoder = timm.create_model(
            'vit_base_patch16_224',
            pretrained=True,
            num_classes=0,
            global_pool=''
        )
        
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        self.cls_head = nn.Linear(embed_dim, num_classes)
    
    def encode_spectrogram(self, x):
        x = x.unsqueeze(1)
        x_resized = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        x_resized = x_resized.repeat(1, 3, 1, 1)
        
        features = self.encoder.forward_features(x_resized)
        patch_features = features[:, 1:, :].transpose(1, 2)
        latent = self.proj(patch_features)
        
        return latent
    
    def forward(self, x):
        z = self.encode_spectrogram(x)
        cls_logits = self.cls_head(z)
        return cls_logits

# Create test dataset and loader
print("\nLoading test dataset...")
data_root = Path(config.COUGHVID_PROCESSED)

test_dataset = CoughvidDataset(
    data_dir=data_root / 'test',
    metadata_csv=data_root / 'test_metadata.csv',
    config=config,
    augment=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

print(f"Test samples: {len(test_dataset)}")
print(f"Test batches: {len(test_loader)}")

# Create model and load weights
print("\nLoading model...")
model = PatchMixClassifier(
    num_classes=config.NUM_CLASSES,
    embed_dim=config.EMBED_DIM
).to(config.DEVICE)

checkpoint_path = f'{config.DATA_ROOT}/best_model.pth'
checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
print(f"✓ Loaded best model from epoch {checkpoint['epoch']+1}")
print(f"  Best validation accuracy: {checkpoint['val_acc']:.2f}%")

# Evaluate on test set
print("\nRunning test evaluation...")
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for i, batch in enumerate(test_loader):
        spectrograms = batch['clean'].to(config.DEVICE)
        labels = batch['label']
        
        outputs = model(spectrograms)
        _, predicted = torch.max(outputs, 1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())
        
        if (i + 1) % 20 == 0:
            print(f"  Processed {i+1}/{len(test_loader)} batches...")

# Calculate and display metrics
class_names = ['Healthy', 'Respiratory', 'COVID-19']

print("\n" + "=" * 70)
print("TEST SET RESULTS")
print("=" * 70)

print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

print("\nConfusion Matrix:")
cm = confusion_matrix(all_labels, all_preds)
print(cm)

print("\nPer-Class Accuracy:")
for i, class_name in enumerate(class_names):
    if cm[i].sum() > 0:
        class_acc = 100 * cm[i, i] / cm[i].sum()
        print(f"  {class_name}: {class_acc:.2f}% ({cm[i, i]}/{cm[i].sum()})")

overall_acc = 100 * np.trace(cm) / np.sum(cm)
print(f"\n{'='*70}")
print(f"OVERALL TEST ACCURACY: {overall_acc:.2f}%")
print(f"{'='*70}")

# Save results
test_results = {
    'test_accuracy': float(overall_acc),
    'per_class_accuracy': {
        class_names[i]: float(100 * cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else 0.0 
        for i in range(len(class_names))
    },
    'confusion_matrix': cm.tolist(),
    'predictions': [int(p) for p in all_preds],
    'labels': [int(l) for l in all_labels],
    'classification_report': classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
}

with open(f'{config.DATA_ROOT}/test_results.json', 'w') as f:
    json.dump(test_results, f, indent=2)

print(f"\n✓ Saved test results to {config.DATA_ROOT}/test_results.json")
print("=" * 70)
