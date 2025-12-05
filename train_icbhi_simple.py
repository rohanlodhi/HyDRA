#!/usr/bin/env python3
"""
ICBHI Training Script - Non-interactive version for background execution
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
import random
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import Dataset, DataLoader

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)

print("=" * 70, flush=True)
print("ICBHI Respiratory Sound Classification", flush=True)
print("=" * 70, flush=True)

# Configuration
class Config:
    DATA_ROOT = "/mnt/sda/aadit_rohan"
    ICBHI_RAW = "/mnt/sda/aadit_rohan/icbhi_dataset/ICBHI_final_database"
    ICBHI_PROCESSED = f"{DATA_ROOT}/icbhi_processed"
    SR = 16000
    DURATION = 4.0
    N_MELS = 128
    TARGET_LENGTH = 1024
    BATCH_SIZE = 16
    NUM_EPOCHS = 50
    LEARNING_RATE = 1e-4
    NUM_CLASSES = 4  # Normal, Crackle, Wheeze, Both
    EMBED_DIM = 768
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

config = Config()
print(f"Device: {config.DEVICE}", flush=True)
print(f"Raw Data: {config.ICBHI_RAW}", flush=True)

# Data Preparation
def prepare_icbhi_dataset():
    icbhi_dir = Path(config.ICBHI_RAW)
    output_dir = Path(config.ICBHI_PROCESSED)
    
    if output_dir.exists() and (output_dir / 'train_metadata.csv').exists():
        print("✓ Dataset already prepared!", flush=True)
        return
    
    print("Preparing ICBHI dataset...", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    audio_files = list(icbhi_dir.glob("*.wav"))
    print(f"Found {len(audio_files)} audio files", flush=True)
    
    cycles_data = []
    for audio_file in audio_files:
        txt_file = audio_file.with_suffix('.txt')
        if not txt_file.exists():
            continue
        
        filename = audio_file.stem
        parts = filename.split('_')
        patient_id = parts[0]
        
        try:
            with open(txt_file, 'r') as f:
                lines = f.readlines()
            
            for i, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) >= 4:
                    try:
                        start = float(parts[0])
                        end = float(parts[1])
                        crackle = int(parts[2])
                        wheeze = int(parts[3])
                        
                        if crackle == 0 and wheeze == 0:
                            label = 0
                        elif crackle == 1 and wheeze == 0:
                            label = 1
                        elif crackle == 0 and wheeze == 1:
                            label = 2
                        else:
                            label = 3
                        
                        cycles_data.append({
                            'audio_file': str(audio_file),
                            'patient_id': patient_id,
                            'cycle_id': f"{filename}_{i}",
                            'start': start,
                            'end': end,
                            'label': label
                        })
                    except ValueError:
                        continue
        except:
            continue
    
    df = pd.DataFrame(cycles_data)
    print(f"Extracted {len(df)} respiratory cycles", flush=True)
    
    label_names = ['Normal', 'Crackle', 'Wheeze', 'Both']
    print("\nLabel Distribution:", flush=True)
    for label in range(4):
        count = len(df[df['label'] == label])
        print(f"  {label}: {label_names[label]} - {count} ({100*count/len(df):.1f}%)", flush=True)
    
    # Split by patient
    patients = df['patient_id'].unique()
    train_patients, temp_patients = train_test_split(patients, test_size=0.3, random_state=42)
    val_patients, test_patients = train_test_split(temp_patients, test_size=0.5, random_state=42)
    
    train_df = df[df['patient_id'].isin(train_patients)]
    val_df = df[df['patient_id'].isin(val_patients)]
    test_df = df[df['patient_id'].isin(test_patients)]
    
    print(f"\nTrain: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}", flush=True)
    
    train_df.to_csv(output_dir / 'train_metadata.csv', index=False)
    val_df.to_csv(output_dir / 'val_metadata.csv', index=False)
    test_df.to_csv(output_dir / 'test_metadata.csv', index=False)
    print("✓ Dataset preparation complete!", flush=True)

prepare_icbhi_dataset()

# Dataset Class
class ICBHIDataset(Dataset):
    def __init__(self, metadata_csv, config, augment=True):
        self.config = config
        self.augment = augment
        self.metadata = pd.read_csv(metadata_csv)
        
        self.mel_transform = T.MelSpectrogram(
            sample_rate=config.SR, n_fft=1024, hop_length=512,
            n_mels=config.N_MELS, f_min=0, f_max=8000
        )
        self.amplitude_to_db = T.AmplitudeToDB(stype='power', top_db=80)
    
    def load_cycle(self, audio_path, start, end):
        waveform, sr = torchaudio.load(audio_path)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        if sr != self.config.SR:
            resampler = T.Resample(sr, self.config.SR)
            waveform = resampler(waveform)
            start_sample = int(start * self.config.SR)
            end_sample = int(end * self.config.SR)
        else:
            start_sample = int(start * sr)
            end_sample = int(end * sr)
        
        waveform = waveform[:, start_sample:end_sample]
        target_length = int(self.config.SR * self.config.DURATION)
        
        if waveform.shape[1] < target_length:
            waveform = F.pad(waveform, (0, target_length - waveform.shape[1]))
        else:
            waveform = waveform[:, :target_length]
        
        if self.augment:
            if random.random() > 0.5:
                waveform = waveform + torch.randn_like(waveform) * random.uniform(0.001, 0.005)
            if random.random() > 0.5:
                waveform = waveform * random.uniform(0.8, 1.2)
        
        return waveform
    
    def create_spectrogram(self, waveform):
        mel_spec = self.mel_transform(waveform)
        log_mel_spec = self.amplitude_to_db(mel_spec)
        log_mel_spec = (log_mel_spec - log_mel_spec.mean()) / (log_mel_spec.std() + 1e-6) * 0.5
        
        if log_mel_spec.shape[-1] < self.config.TARGET_LENGTH:
            log_mel_spec = F.pad(log_mel_spec, (0, self.config.TARGET_LENGTH - log_mel_spec.shape[-1]))
        else:
            log_mel_spec = log_mel_spec[:, :, :self.config.TARGET_LENGTH]
        
        return log_mel_spec.squeeze(0)
    
    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        try:
            waveform = self.load_cycle(row['audio_file'], row['start'], row['end'])
            spec = self.create_spectrogram(waveform)
        except:
            spec = torch.zeros(self.config.N_MELS, self.config.TARGET_LENGTH)
        return {'clean': spec, 'label': int(row['label'])}

# Create datasets
print("\nCreating datasets...", flush=True)
data_root = Path(config.ICBHI_PROCESSED)

train_dataset = ICBHIDataset(data_root / 'train_metadata.csv', config, augment=True)
val_dataset = ICBHIDataset(data_root / 'val_metadata.csv', config, augment=False)
test_dataset = ICBHIDataset(data_root / 'test_metadata.csv', config, augment=False)

print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}", flush=True)

train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}", flush=True)

# Class weights
train_df = pd.read_csv(data_root / 'train_metadata.csv')
class_counts = train_df['label'].value_counts().sort_index()
total = len(train_df)
weights = [total / (config.NUM_CLASSES * class_counts.get(i, 1)) for i in range(config.NUM_CLASSES)]
class_weights = torch.tensor(weights, dtype=torch.float32).to(config.DEVICE)
print(f"Class weights: {class_weights.cpu().numpy()}", flush=True)

# Model
class PatchMixClassifier(nn.Module):
    def __init__(self, num_classes=4, embed_dim=768):
        super().__init__()
        self.encoder = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=0, global_pool='')
        self.proj = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(embed_dim, embed_dim))
        self.cls_head = nn.Linear(embed_dim, num_classes)
    
    def forward(self, x):
        x = x.unsqueeze(1)
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        x = x.repeat(1, 3, 1, 1)
        features = self.encoder.forward_features(x)
        latent = self.proj(features[:, 1:, :].transpose(1, 2))
        return self.cls_head(latent)

model = PatchMixClassifier(num_classes=config.NUM_CLASSES, embed_dim=config.EMBED_DIM).to(config.DEVICE)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

# Training setup
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS)

history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
best_val_acc = 0.0
model_save_path = f'{config.DATA_ROOT}/icbhi_best_model.pth'

# Training Loop
print("\n" + "=" * 70, flush=True)
print("STARTING TRAINING", flush=True)
print("=" * 70, flush=True)

for epoch in range(config.NUM_EPOCHS):
    # Training
    model.train()
    train_loss, train_correct, train_total = 0.0, 0, 0
    
    for batch_idx, batch in enumerate(train_loader):
        spectrograms = batch['clean'].to(config.DEVICE)
        labels = batch['label'].to(config.DEVICE)
        
        outputs = model(spectrograms)
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()
        
        if (batch_idx + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{config.NUM_EPOCHS}] Batch [{batch_idx+1}/{len(train_loader)}] "
                  f"Loss: {loss.item():.4f} Acc: {100*train_correct/train_total:.2f}%", flush=True)
    
    avg_train_loss = train_loss / len(train_loader)
    train_acc = 100 * train_correct / train_total
    
    # Validation
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    
    with torch.no_grad():
        for batch in val_loader:
            spectrograms = batch['clean'].to(config.DEVICE)
            labels = batch['label'].to(config.DEVICE)
            outputs = model(spectrograms)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
    
    avg_val_loss = val_loss / len(val_loader)
    val_acc = 100 * val_correct / val_total
    
    scheduler.step()
    
    history['train_loss'].append(avg_train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(avg_val_loss)
    history['val_acc'].append(val_acc)
    
    print(f"\nEpoch [{epoch+1}/{config.NUM_EPOCHS}] "
          f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%", flush=True)
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
        }, model_save_path)
        print(f"✓ Saved best model (Val Acc: {best_val_acc:.2f}%)", flush=True)

print("\n" + "=" * 70, flush=True)
print(f"TRAINING COMPLETE! Best Val Acc: {best_val_acc:.2f}%", flush=True)
print("=" * 70, flush=True)

# Save history
with open(f'{config.DATA_ROOT}/icbhi_training_history.json', 'w') as f:
    json.dump(history, f, indent=2)
print("✓ Saved training history", flush=True)

# Test Evaluation
print("\nRunning test evaluation...", flush=True)
checkpoint = torch.load(model_save_path, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])

model.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for batch in test_loader:
        spectrograms = batch['clean'].to(config.DEVICE)
        labels = batch['label']
        outputs = model(spectrograms)
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

class_names = ['Normal', 'Crackle', 'Wheeze', 'Both']
print("\n" + "=" * 70, flush=True)
print("TEST RESULTS", flush=True)
print("=" * 70, flush=True)
print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0), flush=True)

cm = confusion_matrix(all_labels, all_preds)
print("Confusion Matrix:", flush=True)
print(cm, flush=True)

overall_acc = 100 * np.trace(cm) / np.sum(cm)
print(f"\nOVERALL TEST ACCURACY: {overall_acc:.2f}%", flush=True)

# Save test results
test_results = {
    'test_accuracy': float(overall_acc),
    'best_val_accuracy': float(best_val_acc),
    'predictions': [int(p) for p in all_preds],
    'labels': [int(l) for l in all_labels],
    'classification_report': classification_report(all_labels, all_preds, target_names=class_names, output_dict=True, zero_division=0)
}

with open(f'{config.DATA_ROOT}/icbhi_test_results.json', 'w') as f:
    json.dump(test_results, f, indent=2)

print("✓ Saved test results", flush=True)
print("\nTraining finished successfully!", flush=True)
