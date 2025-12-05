#!/usr/bin/env python3
"""
ICBHI Training Script - Using COUGHVID Architecture (PatchMixClassifier with ViT)
With proper regularization to prevent overfitting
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
print("ICBHI Training - COUGHVID Architecture (PatchMixClassifier)")
print("=" * 70)
sys.stdout.flush()

# Configuration - Same as COUGHVID but adapted for ICBHI
class Config:
    DATA_ROOT = "/mnt/sda/aadit_rohan"
    ICBHI_RAW = "/mnt/sda/aadit_rohan/icbhi_dataset/ICBHI_final_database"
    ICBHI_PROCESSED = f"{DATA_ROOT}/icbhi_processed"
    
    # Audio Parameters - Same as COUGHVID
    SR = 16000              # Sample rate (16kHz)
    DURATION = 4.0          # Duration in seconds
    
    # Spectrogram Parameters - Same as COUGHVID
    N_MELS = 128            # Number of mel bands
    TARGET_LENGTH = 1024    # Time frames for spectrogram
    
    # Training Parameters
    BATCH_SIZE = 16         # Same as COUGHVID
    NUM_EPOCHS = 80         # More epochs with early stopping
    LEARNING_RATE = 5e-5    # Lower LR to prevent overfitting
    NUM_CLASSES = 4         # Normal, Crackle, Wheeze, Both
    
    # Model Architecture - Same as COUGHVID
    EMBED_DIM = 768         # ViT embedding dimension
    
    # Anti-overfitting
    DROPOUT = 0.3
    WEIGHT_DECAY = 0.01
    LABEL_SMOOTHING = 0.1
    PATIENCE = 15
    FREEZE_BACKBONE_EPOCHS = 5  # Freeze ViT backbone initially
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

config = Config()
print(f"Device: {config.DEVICE}")
print(f"Using COUGHVID architecture: PatchMixClassifier with ViT")
print(f"Classes: 4 (Normal, Crackle, Wheeze, Both)")
print(f"Learning Rate: {config.LEARNING_RATE}")
print(f"Freeze backbone for first {config.FREEZE_BACKBONE_EPOCHS} epochs")
sys.stdout.flush()


class ICBHIDataset(Dataset):
    """
    ICBHI Dataset - Same structure as CoughvidDataset
    """
    
    def __init__(self, metadata_csv, config, augment=True):
        self.config = config
        self.augment = augment
        self.metadata = pd.read_csv(metadata_csv)
        
        # Initialize transforms - Same as COUGHVID
        self.mel_transform = T.MelSpectrogram(
            sample_rate=config.SR,
            n_fft=1024,
            hop_length=512,
            n_mels=config.N_MELS,
            f_min=0,
            f_max=8000
        )
        
        self.amplitude_to_db = T.AmplitudeToDB(stype='power', top_db=80)
    
    def load_cycle(self, audio_path, start, end):
        """Load a specific respiratory cycle from audio file"""
        waveform, sr = torchaudio.load(audio_path)
        
        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Resample if necessary
        if sr != self.config.SR:
            resampler = T.Resample(sr, self.config.SR)
            waveform = resampler(waveform)
            start_sample = int(start * self.config.SR)
            end_sample = int(end * self.config.SR)
        else:
            start_sample = int(start * sr)
            end_sample = int(end * sr)
        
        # Extract cycle
        waveform = waveform[:, start_sample:end_sample]
        
        # Target length
        target_length = int(self.config.SR * self.config.DURATION)
        
        # Pad or trim
        if waveform.shape[1] < target_length:
            padding = target_length - waveform.shape[1]
            waveform = F.pad(waveform, (0, padding))
        else:
            waveform = waveform[:, :target_length]
        
        # Apply augmentations - Same as COUGHVID
        if self.augment:
            # Add noise
            if random.random() > 0.5:
                noise = torch.randn_like(waveform) * random.uniform(0.001, 0.005)
                waveform = waveform + noise
            
            # Volume augmentation
            if random.random() > 0.5:
                waveform = waveform * random.uniform(0.8, 1.2)
        
        return waveform
    
    def create_spectrogram(self, waveform):
        """Convert waveform to Log Mel Spectrogram - Same as COUGHVID"""
        mel_spec = self.mel_transform(waveform)
        log_mel_spec = self.amplitude_to_db(mel_spec)
        
        # Normalize
        log_mel_spec = (log_mel_spec - log_mel_spec.mean()) / (log_mel_spec.std() + 1e-6)
        log_mel_spec = log_mel_spec * 0.5
        
        # Ensure correct shape
        if log_mel_spec.shape[-1] < self.config.TARGET_LENGTH:
            padding = self.config.TARGET_LENGTH - log_mel_spec.shape[-1]
            log_mel_spec = F.pad(log_mel_spec, (0, padding))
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
        except Exception as e:
            spec = torch.zeros(self.config.N_MELS, self.config.TARGET_LENGTH)
        
        return {
            'clean': spec,
            'label': int(row['label'])
        }


class PatchMixClassifier(nn.Module):
    """
    Respiratory Disease Classifier using ViT backbone
    EXACT SAME ARCHITECTURE AS COUGHVID - with added dropout
    """
    
    def __init__(self, num_classes=4, embed_dim=768, dropout=0.3):
        super(PatchMixClassifier, self).__init__()
        
        # ViT backbone - Same as COUGHVID
        self.encoder = timm.create_model(
            'vit_base_patch16_224',
            pretrained=True,
            num_classes=0,
            global_pool=''
        )
        
        # Projection head - Same as COUGHVID + dropout
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),  # Added dropout
            nn.Linear(embed_dim, embed_dim)
        )
        
        # Classification head - Same as COUGHVID + dropout
        self.dropout = nn.Dropout(dropout)
        self.cls_head = nn.Linear(embed_dim, num_classes)
    
    def encode_spectrogram(self, x):
        x = x.unsqueeze(1)  # [B, 1, 128, 1024]
        x_resized = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        x_resized = x_resized.repeat(1, 3, 1, 1)  # [B, 3, 224, 224]
        
        features = self.encoder.forward_features(x_resized)
        patch_features = features[:, 1:, :].transpose(1, 2)
        latent = self.proj(patch_features)
        
        return latent
    
    def forward(self, x):
        z = self.encode_spectrogram(x)
        z = self.dropout(z)
        cls_logits = self.cls_head(z)
        return cls_logits
    
    def freeze_backbone(self):
        """Freeze ViT backbone"""
        for param in self.encoder.parameters():
            param.requires_grad = False
        print("✓ Backbone frozen")
    
    def unfreeze_backbone(self):
        """Unfreeze ViT backbone"""
        for param in self.encoder.parameters():
            param.requires_grad = True
        print("✓ Backbone unfrozen")


# Create datasets
print("\nLoading datasets...")
data_root = Path(config.ICBHI_PROCESSED)

train_dataset = ICBHIDataset(
    metadata_csv=data_root / 'train_metadata.csv',
    config=config,
    augment=True
)

val_dataset = ICBHIDataset(
    metadata_csv=data_root / 'val_metadata.csv',
    config=config,
    augment=False
)

test_dataset = ICBHIDataset(
    metadata_csv=data_root / 'test_metadata.csv',
    config=config,
    augment=False
)

print(f"Train samples: {len(train_dataset)}")
print(f"Val samples: {len(val_dataset)}")
print(f"Test samples: {len(test_dataset)}")

# Weighted sampler for class imbalance
train_df = pd.read_csv(data_root / 'train_metadata.csv')
class_counts = train_df['label'].value_counts().sort_index()
sample_weights = []
for label in train_df['label']:
    sample_weights.append(1.0 / class_counts[label])
sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

# Create dataloaders
train_loader = DataLoader(
    train_dataset,
    batch_size=config.BATCH_SIZE,
    sampler=sampler,
    num_workers=4,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

print(f"\nTrain batches: {len(train_loader)}")
print(f"Val batches: {len(val_loader)}")
print(f"Test batches: {len(test_loader)}")

# Calculate class weights - Same as COUGHVID
total = len(train_df)
weights = []
for label in range(config.NUM_CLASSES):
    if label in class_counts.index:
        weight = total / (config.NUM_CLASSES * class_counts[label])
    else:
        weight = 1.0
    weights.append(weight)

class_weights = torch.tensor(weights, dtype=torch.float32).to(config.DEVICE)

class_names = ['Normal', 'Crackle', 'Wheeze', 'Both']
print("\nClass Distribution:")
for i in range(config.NUM_CLASSES):
    count = class_counts.get(i, 0)
    print(f"  {class_names[i]}: {count} samples ({100*count/total:.1f}%)")
print(f"\nClass Weights: {class_weights.cpu().numpy()}")
sys.stdout.flush()

# Create model - Same as COUGHVID
print("\nCreating PatchMixClassifier (COUGHVID architecture)...")
model = PatchMixClassifier(
    num_classes=config.NUM_CLASSES,
    embed_dim=config.EMBED_DIM,
    dropout=config.DROPOUT
).to(config.DEVICE)

print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# Freeze backbone initially
model.freeze_backbone()
trainable_after_freeze = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable after freeze: {trainable_after_freeze:,}")
sys.stdout.flush()

# Loss function with class weights and label smoothing
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=config.LABEL_SMOOTHING)

# Optimizer - Same as COUGHVID
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=config.LEARNING_RATE,
    weight_decay=config.WEIGHT_DECAY
)

# Learning rate scheduler
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS)

# Training history
history = {
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': []
}

print("\n" + "=" * 70)
print("Starting Training - COUGHVID Architecture on ICBHI")
print("=" * 70)
sys.stdout.flush()

best_val_acc = 0.0
patience_counter = 0
model_save_path = f'{config.DATA_ROOT}/icbhi_coughvid_arch_best.pth'

for epoch in range(config.NUM_EPOCHS):
    # Unfreeze backbone after initial epochs
    if epoch == config.FREEZE_BACKBONE_EPOCHS:
        model.unfreeze_backbone()
        # Reset optimizer with lower LR for backbone
        optimizer = torch.optim.AdamW([
            {'params': model.encoder.parameters(), 'lr': config.LEARNING_RATE * 0.1},
            {'params': model.proj.parameters(), 'lr': config.LEARNING_RATE},
            {'params': model.cls_head.parameters(), 'lr': config.LEARNING_RATE},
        ], weight_decay=config.WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.NUM_EPOCHS - epoch
        )
    
    # ========== TRAINING ==========
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    for batch_idx, batch in enumerate(train_loader):
        spectrograms = batch['clean'].to(config.DEVICE)
        labels = batch['label'].to(config.DEVICE)
        
        # Forward
        outputs = model(spectrograms)
        loss = criterion(outputs, labels)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Stats
        train_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()
        
        if (batch_idx + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{config.NUM_EPOCHS}] Batch [{batch_idx+1}/{len(train_loader)}] "
                  f"Loss: {loss.item():.4f} Acc: {100*train_correct/train_total:.2f}%")
            sys.stdout.flush()
    
    avg_train_loss = train_loss / len(train_loader)
    train_acc = 100 * train_correct / train_total
    
    # ========== VALIDATION ==========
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
    
    # Update scheduler
    scheduler.step()
    
    # Save history
    history['train_loss'].append(avg_train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(avg_val_loss)
    history['val_acc'].append(val_acc)
    
    # Print metrics
    frozen_str = "(frozen)" if epoch < config.FREEZE_BACKBONE_EPOCHS else ""
    print(f"\nEpoch [{epoch+1}/{config.NUM_EPOCHS}] {frozen_str}")
    print(f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    print(f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%")
    print(f"LR: {scheduler.get_last_lr()[0]:.6f}")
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
with open(f'{config.DATA_ROOT}/icbhi_coughvid_arch_history.json', 'w') as f:
    json.dump(history, f, indent=2)
print("✓ Saved training history")
sys.stdout.flush()

# ========== TEST EVALUATION ==========
print("\nRunning test evaluation...")
checkpoint = torch.load(model_save_path, map_location=config.DEVICE, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
print(f"Loaded best model from epoch {checkpoint['epoch']+1}")
print(f"Best validation accuracy: {checkpoint['val_acc']:.2f}%")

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

print("\n" + "=" * 70)
print("TEST SET RESULTS - COUGHVID Architecture on ICBHI")
print("=" * 70)

print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))

print("\nConfusion Matrix:")
cm = confusion_matrix(all_labels, all_preds)
print(cm)

print("\nPer-Class Accuracy:")
for i, class_name in enumerate(class_names):
    if i < len(cm) and cm[i].sum() > 0:
        class_acc = 100 * cm[i, i] / cm[i].sum()
        print(f"  {class_name}: {class_acc:.2f}% ({cm[i, i]}/{cm[i].sum()})")

overall_acc = 100 * np.trace(cm) / np.sum(cm)
print(f"\n{'='*70}")
print(f"OVERALL TEST ACCURACY: {overall_acc:.2f}%")
print(f"{'='*70}")

# Save results
test_results = {
    'test_accuracy': float(overall_acc),
    'best_val_accuracy': float(best_val_acc),
    'per_class_accuracy': {
        class_names[i]: float(100 * cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else 0.0 
        for i in range(len(class_names))
    },
    'confusion_matrix': cm.tolist(),
    'predictions': [int(p) for p in all_preds],
    'labels': [int(l) for l in all_labels],
    'architecture': 'PatchMixClassifier (COUGHVID)',
    'config': {
        'learning_rate': config.LEARNING_RATE,
        'dropout': config.DROPOUT,
        'weight_decay': config.WEIGHT_DECAY,
        'label_smoothing': config.LABEL_SMOOTHING,
        'freeze_backbone_epochs': config.FREEZE_BACKBONE_EPOCHS
    }
}

with open(f'{config.DATA_ROOT}/icbhi_coughvid_arch_results.json', 'w') as f:
    json.dump(test_results, f, indent=2)

print(f"\n✓ Saved test results to {config.DATA_ROOT}/icbhi_coughvid_arch_results.json")
print("Training finished successfully!")
sys.stdout.flush()
