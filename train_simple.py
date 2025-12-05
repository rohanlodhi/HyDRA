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
import shutil

print("✓ All imports successful!", flush=True)
print(f"PyTorch version: {torch.__version__}", flush=True)
print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

# Configuration
class Config:
    DATA_ROOT = "/mnt/sda/aadit_rohan"
    COUGHVID_RAW = "/mnt/sda/aadit_rohan/coughvid-wav/public_dataset"
    COUGHVID_PROCESSED = f"{DATA_ROOT}/coughvid_processed"
    SR = 16000
    DURATION = 4.0
    N_MELS = 128
    TARGET_LENGTH = 1024
    BATCH_SIZE = 16
    NUM_EPOCHS = 50
    LEARNING_RATE = 1e-4
    NUM_CLASSES = 3
    EMBED_DIM = 768
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

config = Config()
print("\nConfiguration:", flush=True)
print(f"  Device: {config.DEVICE}", flush=True)
print(f"  Epochs: {config.NUM_EPOCHS}", flush=True)
print(f"  Batch Size: {config.BATCH_SIZE}", flush=True)

# Dataset class (same as before but simplified)
class CoughvidDataset(Dataset):
    def __init__(self, data_dir, metadata_csv, config, augment=True):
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
        
        self.mel_transform = T.MelSpectrogram(sample_rate=config.SR, n_fft=1024, hop_length=512, n_mels=config.N_MELS, f_min=0, f_max=8000)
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
        if self.augment:
            if random.random() > 0.5:
                noise = torch.randn_like(waveform) * random.uniform(0.001, 0.005)
                waveform = waveform + noise
            if random.random() > 0.5:
                waveform = waveform * random.uniform(0.8, 1.2)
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
        return {'clean': spec, 'label': self.labels[idx]}

print("\n✓ Dataset class defined", flush=True)

# Create datasets
data_root = Path(config.COUGHVID_PROCESSED)
train_dataset = CoughvidDataset(data_root / 'train', data_root / 'train_metadata.csv', config, augment=True)
val_dataset = CoughvidDataset(data_root / 'val', data_root / 'val_metadata.csv', config, augment=False)
test_dataset = CoughvidDataset(data_root / 'test', data_root / 'test_metadata.csv', config, augment=False)

print(f"\nTrain samples: {len(train_dataset)}", flush=True)
print(f"Val samples: {len(val_dataset)}", flush=True)
print(f"Test samples: {len(test_dataset)}", flush=True)

train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

print(f"✓ Dataloaders ready!", flush=True)

# Calculate class weights
train_df = pd.read_csv(data_root / 'train_metadata.csv')
class_counts = train_df['label'].value_counts().sort_index()
total = len(train_df)
weights = [total / (len(class_counts) * class_counts[label]) for label in sorted(class_counts.index)]
class_weights = torch.tensor(weights, dtype=torch.float32).to(config.DEVICE)
print(f"\nClass weights: {class_weights.cpu().numpy()}", flush=True)

# Model
class PatchMixClassifier(nn.Module):
    def __init__(self, num_classes=3, embed_dim=768):
        super(PatchMixClassifier, self).__init__()
        self.encoder = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=0, global_pool='')
        self.proj = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(embed_dim, embed_dim))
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

model = PatchMixClassifier(num_classes=config.NUM_CLASSES, embed_dim=config.EMBED_DIM).to(config.DEVICE)
print(f"\n✓ Model created ({sum(p.numel() for p in model.parameters()):,} parameters)", flush=True)

# Training setup
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS)
history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

print("\n" + "="*70, flush=True)
print("STARTING TRAINING", flush=True)
print("="*70, flush=True)

best_val_acc = 0.0

for epoch in range(config.NUM_EPOCHS):
    print(f"\nEpoch [{epoch+1}/{config.NUM_EPOCHS}]", flush=True)
    
    # Training
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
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
        
        if (batch_idx + 1) % 100 == 0:
            print(f"  Batch [{batch_idx+1}/{len(train_loader)}] Loss: {loss.item():.4f} Acc: {100*train_correct/train_total:.2f}%", flush=True)
    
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
    
    print(f"  Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}%", flush=True)
    print(f"  Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%", flush=True)
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
        }, f'{config.DATA_ROOT}/best_model.pth')
        print(f"  ✓ Saved best model (Val Acc: {best_val_acc:.2f}%)", flush=True)

print("\n" + "="*70, flush=True)
print(f"TRAINING COMPLETE! Best Val Acc: {best_val_acc:.2f}%", flush=True)
print("="*70, flush=True)

with open(f'{config.DATA_ROOT}/training_history.json', 'w') as f:
    json.dump(history, f, indent=2)
print("\n✓ Saved training history", flush=True)
print("Training finished successfully!", flush=True)
