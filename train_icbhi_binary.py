#!/usr/bin/env python3
"""
ICBHI Training Script - BINARY CLASSIFICATION (Normal vs Abnormal)
This is the standard approach used in ICBHI literature.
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
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import sys

print("=" * 70)
print("ICBHI Training - BINARY (Normal vs Abnormal)")
print("=" * 70)
sys.stdout.flush()

# Configuration
class Config:
    DATA_ROOT = "/mnt/sda/aadit_rohan"
    ICBHI_RAW = "/mnt/sda/aadit_rohan/icbhi_dataset/ICBHI_final_database"
    ICBHI_PROCESSED = f"{DATA_ROOT}/icbhi_processed_binary"
    
    SR = 16000
    DURATION = 5.0  # Longer duration for more context
    N_MELS = 64  # Reduced for simpler model
    TARGET_LENGTH = 128
    
    BATCH_SIZE = 64
    NUM_EPOCHS = 100
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 0.01
    NUM_CLASSES = 2  # Normal vs Abnormal
    
    DROPOUT = 0.3
    LABEL_SMOOTHING = 0.1
    PATIENCE = 20
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

config = Config()
print(f"Device: {config.DEVICE}")
print(f"Classes: 2 (Normal vs Abnormal)")
sys.stdout.flush()


def prepare_binary_dataset():
    """Prepare dataset with binary labels (Normal=0, Abnormal=1)"""
    icbhi_dir = Path(config.ICBHI_RAW)
    output_dir = Path(config.ICBHI_PROCESSED)
    
    if output_dir.exists() and (output_dir / 'train_metadata.csv').exists():
        print("✓ Binary dataset already prepared!")
        return
    
    print("Preparing binary ICBHI dataset...")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    audio_files = list(icbhi_dir.glob("*.wav"))
    print(f"Found {len(audio_files)} audio files")
    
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
                        
                        # Binary: 0=Normal, 1=Abnormal (any crackle or wheeze)
                        label = 0 if (crackle == 0 and wheeze == 0) else 1
                        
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
    print(f"Extracted {len(df)} cycles")
    print(f"Normal: {len(df[df['label']==0])}, Abnormal: {len(df[df['label']==1])}")
    
    # Split by patient
    patients = df['patient_id'].unique()
    train_patients, temp_patients = train_test_split(patients, test_size=0.3, random_state=42)
    val_patients, test_patients = train_test_split(temp_patients, test_size=0.5, random_state=42)
    
    train_df = df[df['patient_id'].isin(train_patients)]
    val_df = df[df['patient_id'].isin(val_patients)]
    test_df = df[df['patient_id'].isin(test_patients)]
    
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    train_df.to_csv(output_dir / 'train_metadata.csv', index=False)
    val_df.to_csv(output_dir / 'val_metadata.csv', index=False)
    test_df.to_csv(output_dir / 'test_metadata.csv', index=False)
    
    print("✓ Binary dataset prepared!")

prepare_binary_dataset()


class ICBHIDataset(Dataset):
    def __init__(self, metadata_csv, config, augment=True):
        self.config = config
        self.augment = augment
        self.metadata = pd.read_csv(metadata_csv)
        
        self.mel_transform = T.MelSpectrogram(
            sample_rate=config.SR,
            n_fft=512,
            hop_length=256,
            n_mels=config.N_MELS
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
            # Repeat pad instead of zero pad
            repeats = (target_length // waveform.shape[1]) + 1
            waveform = waveform.repeat(1, repeats)[:, :target_length]
        else:
            waveform = waveform[:, :target_length]
        
        if self.augment:
            # Noise
            if random.random() > 0.5:
                noise = torch.randn_like(waveform) * random.uniform(0.001, 0.008)
                waveform = waveform + noise
            # Volume
            if random.random() > 0.5:
                waveform = waveform * random.uniform(0.8, 1.2)
            # Time shift
            if random.random() > 0.5:
                shift = random.randint(-1600, 1600)
                waveform = torch.roll(waveform, shift, dims=1)
        
        return waveform
    
    def create_spectrogram(self, waveform):
        mel_spec = self.mel_transform(waveform)
        log_mel_spec = self.amplitude_to_db(mel_spec)
        log_mel_spec = (log_mel_spec - log_mel_spec.mean()) / (log_mel_spec.std() + 1e-6)
        
        # Resize
        if log_mel_spec.shape[-1] != self.config.TARGET_LENGTH:
            log_mel_spec = F.interpolate(
                log_mel_spec.unsqueeze(0),
                size=(self.config.N_MELS, self.config.TARGET_LENGTH),
                mode='bilinear', align_corners=False
            ).squeeze(0)
        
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


class SimpleCNN(nn.Module):
    """Simple CNN for audio classification"""
    def __init__(self, num_classes=2, dropout=0.3):
        super().__init__()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout/2),
            
            # Block 2
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout/2),
            
            # Block 3
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),
            
            # Block 4
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        x = x.unsqueeze(1)  # [B, 1, 64, 128]
        x = self.features(x)
        x = self.classifier(x)
        return x


# Create datasets
print("\nLoading datasets...")
data_root = Path(config.ICBHI_PROCESSED)

train_dataset = ICBHIDataset(data_root / 'train_metadata.csv', config, augment=True)
val_dataset = ICBHIDataset(data_root / 'val_metadata.csv', config, augment=False)
test_dataset = ICBHIDataset(data_root / 'test_metadata.csv', config, augment=False)

print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

# Weighted sampler
train_df = pd.read_csv(data_root / 'train_metadata.csv')
class_counts = train_df['label'].value_counts().sort_index()
sample_weights = [1.0 / class_counts[label] for label in train_df['label']]
sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, sampler=sampler, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

# Class weights
total = len(train_df)
weights = [total / (2 * class_counts[i]) for i in range(2)]
class_weights = torch.tensor(weights, dtype=torch.float32).to(config.DEVICE)
print(f"Class weights: {class_weights.cpu().numpy()}")

# Model
print("\nCreating simple CNN model...")
model = SimpleCNN(num_classes=2, dropout=config.DROPOUT).to(config.DEVICE)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
sys.stdout.flush()

# Training setup
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=config.LABEL_SMOOTHING)
optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)

# Training
print("\n" + "=" * 70)
print("Starting Binary Classification Training")
print("=" * 70)
sys.stdout.flush()

history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
best_val_acc = 0.0
patience_counter = 0
model_save_path = f'{config.DATA_ROOT}/icbhi_binary_best.pth'

for epoch in range(config.NUM_EPOCHS):
    model.train()
    train_loss, train_correct, train_total = 0.0, 0, 0
    
    for batch_idx, batch in enumerate(train_loader):
        spectrograms = batch['clean'].to(config.DEVICE)
        labels = batch['label'].to(config.DEVICE)
        
        outputs = model(spectrograms)
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()
        
        if (batch_idx + 1) % 30 == 0:
            print(f"Epoch [{epoch+1}/{config.NUM_EPOCHS}] Batch [{batch_idx+1}/{len(train_loader)}] "
                  f"Loss: {loss.item():.4f} Acc: {100*train_correct/train_total:.2f}%")
            sys.stdout.flush()
    
    avg_train_loss = train_loss / len(train_loader)
    train_acc = 100 * train_correct / train_total
    
    # Validation
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for batch in val_loader:
            spectrograms = batch['clean'].to(config.DEVICE)
            labels = batch['label'].to(config.DEVICE)
            
            outputs = model(spectrograms)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            probs = F.softmax(outputs, dim=1)[:, 1]
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
            
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_val_loss = val_loss / len(val_loader)
    val_acc = 100 * val_correct / val_total
    
    # Calculate AUC
    try:
        val_auc = roc_auc_score(all_labels, all_probs)
    except:
        val_auc = 0.5
    
    scheduler.step(val_acc)
    
    history['train_loss'].append(avg_train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(avg_val_loss)
    history['val_acc'].append(val_acc)
    
    print(f"\nEpoch [{epoch+1}/{config.NUM_EPOCHS}] "
          f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}% | Val AUC: {val_auc:.4f}")
    sys.stdout.flush()
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'val_acc': val_acc,
            'val_auc': val_auc
        }, model_save_path)
        print(f"✓ Saved best model (Val Acc: {best_val_acc:.2f}%, AUC: {val_auc:.4f})")
    else:
        patience_counter += 1
        print(f"No improvement for {patience_counter} epochs (best: {best_val_acc:.2f}%)")
    
    sys.stdout.flush()
    
    if patience_counter >= config.PATIENCE:
        print(f"\n*** Early stopping at epoch {epoch+1} ***")
        break

print("\n" + "=" * 70)
print(f"TRAINING COMPLETE! Best Val Acc: {best_val_acc:.2f}%")
print("=" * 70)

# Save history
with open(f'{config.DATA_ROOT}/icbhi_binary_history.json', 'w') as f:
    json.dump(history, f, indent=2)

# Test evaluation
print("\nRunning test evaluation...")
checkpoint = torch.load(model_save_path, map_location=config.DEVICE, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])

model.eval()
all_preds, all_labels, all_probs = [], [], []

with torch.no_grad():
    for batch in test_loader:
        spectrograms = batch['clean'].to(config.DEVICE)
        labels = batch['label']
        
        outputs = model(spectrograms)
        probs = F.softmax(outputs, dim=1)[:, 1]
        _, predicted = torch.max(outputs, 1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

class_names = ['Normal', 'Abnormal']

print("\n" + "=" * 70)
print("TEST RESULTS (Binary Classification)")
print("=" * 70)
print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

cm = confusion_matrix(all_labels, all_preds)
print("\nConfusion Matrix:")
print(cm)

test_acc = 100 * np.trace(cm) / np.sum(cm)
test_auc = roc_auc_score(all_labels, all_probs)

# Sensitivity and Specificity
tn, fp, fn, tp = cm.ravel()
sensitivity = tp / (tp + fn) * 100  # Recall for abnormal
specificity = tn / (tn + fp) * 100  # Recall for normal

print(f"\nOVERALL TEST ACCURACY: {test_acc:.2f}%")
print(f"TEST AUC: {test_auc:.4f}")
print(f"SENSITIVITY (Abnormal recall): {sensitivity:.2f}%")
print(f"SPECIFICITY (Normal recall): {specificity:.2f}%")

# Save results
test_results = {
    'test_accuracy': float(test_acc),
    'test_auc': float(test_auc),
    'sensitivity': float(sensitivity),
    'specificity': float(specificity),
    'confusion_matrix': cm.tolist(),
    'predictions': [int(p) for p in all_preds],
    'labels': [int(l) for l in all_labels]
}

with open(f'{config.DATA_ROOT}/icbhi_binary_results.json', 'w') as f:
    json.dump(test_results, f, indent=2)

print("\n✓ Saved test results")
print("Training finished successfully!")
sys.stdout.flush()
