#!/usr/bin/env python3
"""
ICBHI Training Script - IMPROVED VERSION
Addresses overfitting with:
1. Smaller model (ResNet18 instead of ViT)
2. Strong regularization (dropout, weight decay)
3. Early stopping
4. Better data augmentation
5. Mixup training
6. Label smoothing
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
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import sys

print("=" * 70)
print("ICBHI Training - IMPROVED (Anti-Overfitting)")
print("=" * 70)
sys.stdout.flush()

# Configuration
class Config:
    DATA_ROOT = "/mnt/sda/aadit_rohan"
    ICBHI_RAW = "/mnt/sda/aadit_rohan/icbhi_dataset/ICBHI_final_database"
    ICBHI_PROCESSED = f"{DATA_ROOT}/icbhi_processed"
    
    # Audio Parameters
    SR = 16000
    DURATION = 4.0
    
    # Spectrogram Parameters
    N_MELS = 128
    TARGET_LENGTH = 256  # Reduced from 1024 for smaller input
    
    # Training Parameters - IMPROVED
    BATCH_SIZE = 32  # Larger batch for better gradient estimates
    NUM_EPOCHS = 100  # More epochs with early stopping
    LEARNING_RATE = 3e-4  # Slightly higher LR
    WEIGHT_DECAY = 0.05  # Strong weight decay
    NUM_CLASSES = 4
    
    # Regularization
    DROPOUT = 0.5  # Strong dropout
    LABEL_SMOOTHING = 0.1  # Label smoothing
    MIXUP_ALPHA = 0.4  # Mixup augmentation
    
    # Early stopping
    PATIENCE = 15  # Stop if no improvement for 15 epochs
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

config = Config()
print(f"Device: {config.DEVICE}")
print(f"Dropout: {config.DROPOUT}, Weight Decay: {config.WEIGHT_DECAY}")
print(f"Label Smoothing: {config.LABEL_SMOOTHING}, Mixup Alpha: {config.MIXUP_ALPHA}")
print(f"Early Stopping Patience: {config.PATIENCE}")
sys.stdout.flush()


class ICBHIDataset(Dataset):
    """ICBHI Dataset with strong augmentation"""
    
    def __init__(self, metadata_csv, config, augment=True):
        self.config = config
        self.augment = augment
        self.metadata = pd.read_csv(metadata_csv)
        
        self.mel_transform = T.MelSpectrogram(
            sample_rate=config.SR,
            n_fft=1024,
            hop_length=512,
            n_mels=config.N_MELS,
            f_min=0,
            f_max=8000
        )
        self.amplitude_to_db = T.AmplitudeToDB(stype='power', top_db=80)
        
        # Augmentation transforms
        self.time_masking = T.TimeMasking(time_mask_param=30)
        self.freq_masking = T.FrequencyMasking(freq_mask_param=20)
    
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
            padding = target_length - waveform.shape[1]
            waveform = F.pad(waveform, (0, padding))
        else:
            waveform = waveform[:, :target_length]
        
        # Strong augmentations for training
        if self.augment:
            # Gaussian noise
            if random.random() > 0.3:
                noise = torch.randn_like(waveform) * random.uniform(0.002, 0.01)
                waveform = waveform + noise
            
            # Volume
            if random.random() > 0.3:
                waveform = waveform * random.uniform(0.7, 1.3)
            
            # Time shift
            if random.random() > 0.3:
                shift = random.randint(-3200, 3200)
                waveform = torch.roll(waveform, shift, dims=1)
            
            # Random gain
            if random.random() > 0.5:
                gain_db = random.uniform(-6, 6)
                waveform = waveform * (10 ** (gain_db / 20))
        
        return waveform
    
    def create_spectrogram(self, waveform):
        mel_spec = self.mel_transform(waveform)
        log_mel_spec = self.amplitude_to_db(mel_spec)
        
        # SpecAugment for training
        if self.augment:
            if random.random() > 0.3:
                log_mel_spec = self.time_masking(log_mel_spec)
            if random.random() > 0.3:
                log_mel_spec = self.freq_masking(log_mel_spec)
        
        # Normalize
        log_mel_spec = (log_mel_spec - log_mel_spec.mean()) / (log_mel_spec.std() + 1e-6)
        
        # Resize to target length
        if log_mel_spec.shape[-1] != self.config.TARGET_LENGTH:
            log_mel_spec = F.interpolate(
                log_mel_spec.unsqueeze(0), 
                size=(self.config.N_MELS, self.config.TARGET_LENGTH),
                mode='bilinear',
                align_corners=False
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


class SimpleResNetClassifier(nn.Module):
    """Smaller model with strong regularization"""
    
    def __init__(self, num_classes=4, dropout=0.5):
        super().__init__()
        
        # Use ResNet18 - much smaller than ViT
        self.backbone = timm.create_model(
            'resnet18',
            pretrained=True,
            num_classes=0,
            global_pool='avg'
        )
        
        # Classifier with dropout
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        # x: [B, 128, 256] -> [B, 3, 224, 224]
        x = x.unsqueeze(1)
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        x = x.repeat(1, 3, 1, 1)
        
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits


def mixup_data(x, y, alpha=0.4):
    """Mixup augmentation"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup loss"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# Create datasets
print("\nLoading datasets...")
data_root = Path(config.ICBHI_PROCESSED)

train_dataset = ICBHIDataset(data_root / 'train_metadata.csv', config, augment=True)
val_dataset = ICBHIDataset(data_root / 'val_metadata.csv', config, augment=False)
test_dataset = ICBHIDataset(data_root / 'test_metadata.csv', config, augment=False)

print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

# Weighted sampler for class imbalance
train_df = pd.read_csv(data_root / 'train_metadata.csv')
class_counts = train_df['label'].value_counts().sort_index()
sample_weights = []
for label in train_df['label']:
    sample_weights.append(1.0 / class_counts[label])
sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, sampler=sampler, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

print(f"Train batches: {len(train_loader)}")
sys.stdout.flush()

# Class weights for loss
total = len(train_df)
weights = []
for label in range(config.NUM_CLASSES):
    if label in class_counts.index:
        weight = total / (config.NUM_CLASSES * class_counts[label])
    else:
        weight = 1.0
    weights.append(weight)
class_weights = torch.tensor(weights, dtype=torch.float32).to(config.DEVICE)
print(f"Class weights: {class_weights.cpu().numpy()}")

# Create model
print("\nCreating model (ResNet18 with dropout)...")
model = SimpleResNetClassifier(
    num_classes=config.NUM_CLASSES,
    dropout=config.DROPOUT
).to(config.DEVICE)

total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,} (much smaller than ViT!)")
sys.stdout.flush()

# Loss with label smoothing
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=config.LABEL_SMOOTHING)

# Optimizer with strong weight decay
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=config.LEARNING_RATE,
    weight_decay=config.WEIGHT_DECAY
)

# Cosine annealing with warm restarts
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

# Training
print("\n" + "=" * 70)
print("Starting Training with Anti-Overfitting Measures")
print("=" * 70)
sys.stdout.flush()

history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
best_val_acc = 0.0
patience_counter = 0
model_save_path = f'{config.DATA_ROOT}/icbhi_best_model_v2.pth'

for epoch in range(config.NUM_EPOCHS):
    # Training
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    for batch_idx, batch in enumerate(train_loader):
        spectrograms = batch['clean'].to(config.DEVICE)
        labels = batch['label'].to(config.DEVICE)
        
        # Apply mixup
        if config.MIXUP_ALPHA > 0:
            spectrograms, labels_a, labels_b, lam = mixup_data(spectrograms, labels, config.MIXUP_ALPHA)
        
        outputs = model(spectrograms)
        
        if config.MIXUP_ALPHA > 0:
            loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
        else:
            loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        train_total += labels.size(0)
        # For mixup, use labels_a for accuracy (approximate)
        if config.MIXUP_ALPHA > 0:
            train_correct += (lam * (predicted == labels_a).sum().item() + 
                            (1 - lam) * (predicted == labels_b).sum().item())
        else:
            train_correct += (predicted == labels).sum().item()
        
        if (batch_idx + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{config.NUM_EPOCHS}] Batch [{batch_idx+1}/{len(train_loader)}] "
                  f"Loss: {loss.item():.4f} Acc: {100*train_correct/train_total:.2f}%")
            sys.stdout.flush()
    
    avg_train_loss = train_loss / len(train_loader)
    train_acc = 100 * train_correct / train_total
    
    # Validation
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    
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
          f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%")
    sys.stdout.flush()
    
    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
        }, model_save_path)
        print(f"✓ Saved best model (Val Acc: {best_val_acc:.2f}%)")
    else:
        patience_counter += 1
        print(f"No improvement for {patience_counter} epochs (best: {best_val_acc:.2f}%)")
    
    sys.stdout.flush()
    
    # Early stopping
    if patience_counter >= config.PATIENCE:
        print(f"\n*** Early stopping triggered at epoch {epoch+1} ***")
        break

print("\n" + "=" * 70)
print(f"TRAINING COMPLETE! Best Val Acc: {best_val_acc:.2f}%")
print("=" * 70)

# Save history
with open(f'{config.DATA_ROOT}/icbhi_training_history_v2.json', 'w') as f:
    json.dump(history, f, indent=2)
print("✓ Saved training history")
sys.stdout.flush()

# Test evaluation
print("\nRunning test evaluation...")
checkpoint = torch.load(model_save_path, map_location=config.DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
print(f"Loaded best model from epoch {checkpoint['epoch']+1}")

model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for batch in test_loader:
        spectrograms = batch['clean'].to(config.DEVICE)
        labels = batch['label']
        
        outputs = model(spectrograms)
        _, predicted = torch.max(outputs, 1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

class_names = ['Normal', 'Crackle', 'Wheeze', 'Both']

print("\n" + "=" * 70)
print("TEST RESULTS (Improved Model)")
print("=" * 70)
print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))

cm = confusion_matrix(all_labels, all_preds)
print("\nConfusion Matrix:")
print(cm)

overall_acc = 100 * np.trace(cm) / np.sum(cm)
print(f"\nOVERALL TEST ACCURACY: {overall_acc:.2f}%")

# Save results
test_results = {
    'test_accuracy': float(overall_acc),
    'best_val_accuracy': float(best_val_acc),
    'predictions': [int(p) for p in all_preds],
    'labels': [int(l) for l in all_labels],
    'class_names': class_names,
    'improvements': [
        'ResNet18 instead of ViT (smaller model)',
        f'Dropout: {config.DROPOUT}',
        f'Weight decay: {config.WEIGHT_DECAY}',
        f'Label smoothing: {config.LABEL_SMOOTHING}',
        f'Mixup alpha: {config.MIXUP_ALPHA}',
        'SpecAugment (time/freq masking)',
        'Weighted random sampling',
        f'Early stopping (patience={config.PATIENCE})'
    ]
}

with open(f'{config.DATA_ROOT}/icbhi_test_results_v2.json', 'w') as f:
    json.dump(test_results, f, indent=2)

print("\n✓ Saved test results")
print("Training finished successfully!")
sys.stdout.flush()
