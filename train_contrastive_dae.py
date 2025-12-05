#!/usr/bin/env python3
"""
Contrastive DAE Training Script - Non-interactive version for background execution
Two-Stage Pipeline: Self-Supervised Disentanglement + Supervised PatchMix

Usage:
    nohup python train_contrastive_dae.py > training_log.txt 2>&1 &
    
Or with tmux:
    tmux new-session -d -s training 'python train_contrastive_dae.py'
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
import numpy as np
import pandas as pd
import timm
import random
import sys
import copy
import json
import warnings
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

warnings.filterwarnings('ignore')

# Force unbuffered output for real-time logging
sys.stdout.reconfigure(line_buffering=True)

print("=" * 70, flush=True)
print("Contrastive DAE Training - ICBHI Respiratory Sound Classification", flush=True)
print("=" * 70, flush=True)

# ============================================================================
# Configuration
# ============================================================================
class Config:
    # Data paths
    ICBHI_RAW = "/mnt/sda/aadit_rohan/icbhi_dataset/ICBHI_final_database"
    ICBHI_PROCESSED = "/mnt/sda/aadit_rohan/icbhi_processed"
    
    # Audio Processing
    SR = 16000
    N_MELS = 128
    TARGET_LENGTH = 512
    HOP_LENGTH = 256
    TARGET_DURATION = 4.0
    
    # Training Parameters
    BATCH_SIZE = 32
    NUM_CLASSES = 2
    
    # Stage 1 (Self-Supervised)
    STAGE1_EPOCHS = 30
    STAGE1_LR = 1e-4
    MASK_RATIO = 0.75
    
    # Stage 2 (Supervised)
    STAGE2_EPOCHS = 50
    STAGE2_LR = 1e-4
    FINETUNE_EPOCHS = 20
    FINETUNE_LR = 1e-5
    MIX_RATIO = 0.5
    
    # Model Architecture
    EMBED_DIM = 768
    
    # Regularization
    DROPOUT = 0.5
    LABEL_SMOOTHING = 0.1
    WEIGHT_DECAY = 0.05
    
    # SpecAugment
    FREQ_MASK_PARAM = 27
    TIME_MASK_PARAM = 100
    NUM_FREQ_MASKS = 2
    NUM_TIME_MASKS = 2
    
    # Early Stopping
    PATIENCE = 10
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

config = Config()
print(f"Device: {config.DEVICE}", flush=True)
print(f"Raw Data: {config.ICBHI_RAW}", flush=True)
print(f"Processed Data: {config.ICBHI_PROCESSED}", flush=True)

# ============================================================================
# Dataset Preparation
# ============================================================================
def prepare_icbhi_dataset():
    """Prepare ICBHI dataset by extracting respiratory cycles."""
    raw_dir = Path(config.ICBHI_RAW)
    output_dir = Path(config.ICBHI_PROCESSED)
    
    if output_dir.exists() and (output_dir / 'train_metadata.csv').exists():
        print("✓ Dataset already prepared!", flush=True)
        train_df = pd.read_csv(output_dir / 'train_metadata.csv')
        val_df = pd.read_csv(output_dir / 'val_metadata.csv')
        test_df = pd.read_csv(output_dir / 'test_metadata.csv')
        print(f"  Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}", flush=True)
        return train_df, val_df, test_df
    
    print(f"Preparing ICBHI dataset...", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    audio_files = list(raw_dir.glob("*.wav"))
    print(f"Found {len(audio_files)} audio files", flush=True)
    
    cycles_data = []
    for audio_file in audio_files:
        txt_file = audio_file.with_suffix('.txt')
        if not txt_file.exists():
            continue
        
        filename = audio_file.stem
        parts = filename.split('_')
        patient_id = parts[0] if parts else filename[:3]
        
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
                        label = 0 if (crackle == 0 and wheeze == 0) else 1
                        
                        cycles_data.append({
                            'audio_file': str(audio_file),
                            'patient_id': patient_id,
                            'cycle_id': f"{filename}_{i}",
                            'start': start,
                            'end': end,
                            'crackle': crackle,
                            'wheeze': wheeze,
                            'label': label
                        })
                    except ValueError:
                        continue
        except Exception as e:
            continue
    
    df = pd.DataFrame(cycles_data)
    print(f"Extracted {len(df)} respiratory cycles", flush=True)
    
    # Label distribution
    for label in range(2):
        count = len(df[df['label'] == label])
        name = 'Healthy' if label == 0 else 'Unhealthy'
        print(f"  {label}: {name} - {count} ({100*count/len(df):.1f}%)", flush=True)
    
    # Split by patient
    patients = df['patient_id'].unique()
    train_patients, temp_patients = train_test_split(patients, test_size=0.3, random_state=42)
    val_patients, test_patients = train_test_split(temp_patients, test_size=0.5, random_state=42)
    
    train_df = df[df['patient_id'].isin(train_patients)].reset_index(drop=True)
    val_df = df[df['patient_id'].isin(val_patients)].reset_index(drop=True)
    test_df = df[df['patient_id'].isin(test_patients)].reset_index(drop=True)
    
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}", flush=True)
    
    train_df.to_csv(output_dir / 'train_metadata.csv', index=False)
    val_df.to_csv(output_dir / 'val_metadata.csv', index=False)
    test_df.to_csv(output_dir / 'test_metadata.csv', index=False)
    
    return train_df, val_df, test_df


# ============================================================================
# Dataset Class
# ============================================================================
class ICBHICycleDataset(Dataset):
    """Dataset for ICBHI respiratory cycles."""
    
    def __init__(self, metadata_df, is_stage1=True, is_training=True):
        self.metadata = metadata_df
        self.is_stage1 = is_stage1
        self.is_training = is_training
        self.target_samples = int(config.SR * config.TARGET_DURATION)
        
        self.mel_transform = T.MelSpectrogram(
            sample_rate=config.SR, n_fft=1024, hop_length=config.HOP_LENGTH,
            n_mels=config.N_MELS, f_min=50, f_max=8000
        )
        self.amplitude_to_db = T.AmplitudeToDB(stype='power', top_db=80)
        self.freq_mask = T.FrequencyMasking(freq_mask_param=config.FREQ_MASK_PARAM)
        self.time_mask = T.TimeMasking(time_mask_param=config.TIME_MASK_PARAM)
    
    def load_cycle(self, audio_path, start, end):
        try:
            waveform, sr = torchaudio.load(audio_path)
        except:
            return torch.zeros(1, self.target_samples)
        
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        if sr != config.SR:
            resampler = T.Resample(orig_freq=sr, new_freq=config.SR)
            waveform = resampler(waveform)
            sr = config.SR
        
        start_sample = int(start * sr)
        end_sample = int(end * sr)
        waveform = waveform[:, start_sample:end_sample]
        
        if waveform.shape[1] < self.target_samples:
            waveform = F.pad(waveform, (0, self.target_samples - waveform.shape[1]))
        elif waveform.shape[1] > self.target_samples:
            if self.is_training:
                start_idx = random.randint(0, waveform.shape[1] - self.target_samples)
            else:
                start_idx = (waveform.shape[1] - self.target_samples) // 2
            waveform = waveform[:, start_idx:start_idx + self.target_samples]
        
        return waveform
    
    def apply_waveform_augmentation(self, waveform):
        if not self.is_training:
            return waveform
        if random.random() > 0.5:
            waveform = waveform + torch.randn_like(waveform) * random.uniform(0.001, 0.01)
        if random.random() > 0.5:
            waveform = waveform * random.uniform(0.8, 1.2)
        return waveform
    
    def create_spectrogram(self, waveform):
        mel_spec = self.mel_transform(waveform)
        log_mel_spec = self.amplitude_to_db(mel_spec)
        log_mel_spec = (log_mel_spec + 40) / 40
        
        if log_mel_spec.shape[-1] != config.TARGET_LENGTH:
            log_mel_spec = F.interpolate(
                log_mel_spec.unsqueeze(0),
                size=(config.N_MELS, config.TARGET_LENGTH),
                mode='bilinear', align_corners=False
            ).squeeze(0)
        
        return log_mel_spec.squeeze(0)
    
    def apply_spec_augmentation(self, spec):
        if not self.is_training:
            return spec
        spec = spec.unsqueeze(0)
        for _ in range(config.NUM_FREQ_MASKS):
            spec = self.freq_mask(spec)
        for _ in range(config.NUM_TIME_MASKS):
            spec = self.time_mask(spec)
        return spec.squeeze(0)
    
    def create_shuffled_spec(self, clean_spec):
        n_chunks = 16
        chunk_size = config.TARGET_LENGTH // n_chunks
        chunks = clean_spec.unfold(1, chunk_size, chunk_size)
        chunks = chunks.permute(1, 0, 2)
        indices = torch.randperm(n_chunks)
        shuffled_chunks = chunks[indices].permute(1, 0, 2)
        shuffled_spec = shuffled_chunks.reshape(config.N_MELS, -1)
        if shuffled_spec.shape[1] != config.TARGET_LENGTH:
            shuffled_spec = F.interpolate(
                shuffled_spec.unsqueeze(0).unsqueeze(0),
                size=(config.N_MELS, config.TARGET_LENGTH), mode='bilinear'
            ).squeeze(0).squeeze(0)
        return shuffled_spec
    
    def create_masked_spec(self, clean_spec):
        patch_size = 16
        n_mel_patches = config.N_MELS // patch_size
        n_time_patches = config.TARGET_LENGTH // patch_size
        total_patches = n_mel_patches * n_time_patches
        n_masked = int(total_patches * config.MASK_RATIO)
        mask_indices = random.sample(range(total_patches), n_masked)
        
        masked_spec = clean_spec.clone()
        for idx in mask_indices:
            mel_idx = (idx // n_time_patches) * patch_size
            time_idx = (idx % n_time_patches) * patch_size
            masked_spec[mel_idx:mel_idx+patch_size, time_idx:time_idx+patch_size] = 0
        return masked_spec
    
    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        waveform = self.load_cycle(row['audio_file'], row['start'], row['end'])
        waveform = self.apply_waveform_augmentation(waveform)
        clean_spec = self.create_spectrogram(waveform)
        clean_spec = self.apply_spec_augmentation(clean_spec)
        
        if self.is_stage1:
            return {
                'clean': clean_spec,
                'shuffled': self.create_shuffled_spec(clean_spec),
                'masked': self.create_masked_spec(clean_spec)
            }
        else:
            return {'clean': clean_spec, 'label': row['label']}


def get_weighted_sampler(labels):
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(weights=sample_weights, num_samples=len(labels), replacement=True)


# ============================================================================
# Models
# ============================================================================
class DisentangledMAE(nn.Module):
    """Stage 1: Self-Supervised Disentanglement Model."""
    
    def __init__(self):
        super().__init__()
        
        self.encoder_respiratory = timm.create_model(
            'efficientnet_b0', pretrained=True, num_classes=0, global_pool='avg', in_chans=1
        )
        self.encoder_noise = timm.create_model(
            'efficientnet_b0', pretrained=True, num_classes=0, global_pool='avg', in_chans=1
        )
        
        encoder_dim = 1280
        
        self.resp_proj = nn.Sequential(
            nn.Linear(encoder_dim, config.EMBED_DIM),
            nn.LayerNorm(config.EMBED_DIM),
            nn.Dropout(config.DROPOUT),
            nn.GELU(),
            nn.Linear(config.EMBED_DIM, config.EMBED_DIM)
        )
        
        self.noise_proj = nn.Sequential(
            nn.Linear(encoder_dim, config.EMBED_DIM),
            nn.LayerNorm(config.EMBED_DIM),
            nn.Dropout(config.DROPOUT),
            nn.GELU(),
            nn.Linear(config.EMBED_DIM, config.EMBED_DIM)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(config.EMBED_DIM, 256 * 8 * 32),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Unflatten(1, (256, 8, 32)),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.GELU(), nn.Dropout2d(0.2),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.GELU(), nn.Dropout2d(0.2),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.GELU(),
            nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Tanh()
        )
    
    def encode(self, x, encoder, projector):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = F.interpolate(x, size=(128, 128), mode='bilinear', align_corners=False)
        return projector(encoder(x))
    
    def forward(self, x_masked, x_shuffled):
        z_resp = self.encode(x_masked, self.encoder_respiratory, self.resp_proj)
        z_noise = self.encode(x_shuffled, self.encoder_noise, self.noise_proj)
        z_combined = z_resp + z_noise
        return z_resp, z_noise, self.decoder(z_combined)


class PatchMixClassifier(nn.Module):
    """Stage 2: Classifier with regularization."""
    
    def __init__(self, pretrained_encoder=None):
        super().__init__()
        
        if pretrained_encoder is not None:
            self.encoder = pretrained_encoder
        else:
            self.encoder = timm.create_model(
                'efficientnet_b0', pretrained=True, num_classes=0, global_pool='avg', in_chans=1
            )
        encoder_dim = 1280
        
        self.feature_proj = nn.Sequential(
            nn.Linear(encoder_dim, config.EMBED_DIM),
            nn.LayerNorm(config.EMBED_DIM),
            nn.Dropout(config.DROPOUT),
            nn.GELU(),
        )
        
        self.cls_head = nn.Sequential(
            nn.Linear(config.EMBED_DIM, 256), nn.LayerNorm(256), nn.Dropout(config.DROPOUT), nn.GELU(),
            nn.Linear(256, 64), nn.LayerNorm(64), nn.Dropout(config.DROPOUT), nn.GELU(),
            nn.Linear(64, config.NUM_CLASSES)
        )
        
        self.contrastive_head = nn.Sequential(
            nn.Linear(config.EMBED_DIM, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 128)
        )
    
    def encode(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = F.interpolate(x, size=(128, 128), mode='bilinear', align_corners=False)
        return self.feature_proj(self.encoder(x))
    
    def forward(self, x):
        z = self.encode(x)
        return self.cls_head(z), self.contrastive_head(z)


# ============================================================================
# Training Functions
# ============================================================================
def compute_stage1_losses(model, clean_spec, masked_spec, shuffled_spec):
    z_resp, z_noise, reconstructed_spec = model(masked_spec, shuffled_spec)
    
    clean_target = clean_spec.unsqueeze(1)
    clean_target = F.interpolate(clean_target, size=reconstructed_spec.shape[2:], mode='bilinear')
    
    recon_loss = F.mse_loss(reconstructed_spec, clean_target)
    
    z_resp_norm = F.normalize(z_resp, dim=1)
    z_noise_norm = F.normalize(z_noise, dim=1)
    ortho_loss = ((z_resp_norm * z_noise_norm).sum(dim=1) ** 2).mean()
    
    z_noise_clean = model.encode(clean_spec, model.encoder_noise, model.noise_proj)
    z_noise_clean_norm = F.normalize(z_noise_clean, dim=1)
    noise_consistency_loss = (1 - (z_noise_clean_norm * z_noise_norm).sum(dim=1)).mean()
    
    total_loss = recon_loss + 0.05 * ortho_loss + 0.05 * noise_consistency_loss
    return total_loss, recon_loss, ortho_loss, noise_consistency_loss


def train_stage1(model, train_loader, val_loader, num_epochs, lr):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    
    print("=" * 70, flush=True)
    print("Stage 1 Training", flush=True)
    print("=" * 70, flush=True)
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            clean = batch['clean'].to(config.DEVICE)
            masked = batch['masked'].to(config.DEVICE)
            shuffled = batch['shuffled'].to(config.DEVICE)
            
            optimizer.zero_grad()
            total_loss, _, _, _ = compute_stage1_losses(model, clean, masked, shuffled)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += total_loss.item()
        
        train_loss /= len(train_loader)
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                clean = batch['clean'].to(config.DEVICE)
                masked = batch['masked'].to(config.DEVICE)
                shuffled = batch['shuffled'].to(config.DEVICE)
                total_loss, _, _, _ = compute_stage1_losses(model, clean, masked, shuffled)
                val_loss += total_loss.item()
        val_loss /= len(val_loader)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= config.PATIENCE:
            print(f"Early stopping at epoch {epoch+1}", flush=True)
            break
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1:3d} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | Patience: {patience_counter}/{config.PATIENCE}", flush=True)
        
        scheduler.step()
    
    if best_model_state:
        model.load_state_dict(best_model_state)
    return model


def mixup_data(x, y, alpha=0.4):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
    index = torch.randperm(x.size(0)).to(x.device)
    return lam * x + (1 - lam) * x[index], y, y[index], lam


def train_stage2(model, train_loader, val_loader, num_epochs, lr, freeze_encoder=True):
    if freeze_encoder:
        for param in model.encoder.parameters():
            param.requires_grad = False
        print("Encoder frozen", flush=True)
    else:
        for param in model.encoder.parameters():
            param.requires_grad = True
        print("Encoder unfrozen", flush=True)
    
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=num_epochs, steps_per_epoch=len(train_loader)
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    
    best_val_acc = 0.0
    best_model_state = None
    patience_counter = 0
    
    print("=" * 70, flush=True)
    print("Stage 2 Training", flush=True)
    print("=" * 70, flush=True)
    
    for epoch in range(num_epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        
        for batch in train_loader:
            spec = batch['clean'].to(config.DEVICE)
            labels = batch['label'].to(config.DEVICE)
            
            optimizer.zero_grad()
            logits, _ = model(spec)
            loss = criterion(logits, labels)
            
            if random.random() > 0.5:
                mixed_spec, labels_a, labels_b, lam = mixup_data(spec, labels)
                logits_mix, _ = model(mixed_spec)
                loss = 0.5 * loss + 0.5 * (lam * criterion(logits_mix, labels_a) + (1 - lam) * criterion(logits_mix, labels_b))
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
        
        train_loss /= len(train_loader)
        train_acc = 100 * train_correct / train_total
        
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                spec = batch['clean'].to(config.DEVICE)
                labels = batch['label'].to(config.DEVICE)
                logits, _ = model(spec)
                val_loss += criterion(logits, labels).item()
                _, predicted = torch.max(logits, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_loss /= len(val_loader)
        val_acc = 100 * val_correct / val_total
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= config.PATIENCE:
            print(f"Early stopping at epoch {epoch+1}", flush=True)
            break
        
        if (epoch + 1) % 2 == 0 or epoch == 0:
            gap = train_acc - val_acc
            status = "OVERFITTING" if gap > 15 else "OK"
            print(f"Epoch {epoch+1:3d} | Train: {train_acc:.1f}% | Val: {val_acc:.1f}% | Gap: {gap:.1f}% [{status}]", flush=True)
    
    if best_model_state:
        model.load_state_dict(best_model_state)
        print(f"Best model: {best_val_acc:.1f}%", flush=True)
    
    return model


def evaluate_model(model, test_loader):
    model.eval()
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for batch in test_loader:
            spec = batch['clean'].to(config.DEVICE)
            labels = batch['label']
            logits, _ = model(spec)
            _, preds = torch.max(logits, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    print("\n" + "=" * 50, flush=True)
    print("CLASSIFICATION REPORT", flush=True)
    print("=" * 50, flush=True)
    print(classification_report(all_labels, all_preds, target_names=['Healthy', 'Unhealthy']), flush=True)
    print("\nConfusion Matrix:", flush=True)
    print(confusion_matrix(all_labels, all_preds), flush=True)
    
    return all_preds, all_labels


# ============================================================================
# Main Training
# ============================================================================
if __name__ == "__main__":
    # Prepare dataset
    print("\n" + "=" * 70, flush=True)
    print("STEP 1: Preparing Dataset", flush=True)
    print("=" * 70, flush=True)
    train_df, val_df, test_df = prepare_icbhi_dataset()
    
    # Create data loaders
    print("\n" + "=" * 70, flush=True)
    print("STEP 2: Creating Data Loaders", flush=True)
    print("=" * 70, flush=True)
    
    # Stage 1 loaders
    train_dataset_s1 = ICBHICycleDataset(train_df, is_stage1=True, is_training=True)
    val_dataset_s1 = ICBHICycleDataset(val_df, is_stage1=True, is_training=False)
    train_loader_s1 = DataLoader(train_dataset_s1, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader_s1 = DataLoader(val_dataset_s1, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    print(f"Stage 1 - Train: {len(train_loader_s1)} batches | Val: {len(val_loader_s1)} batches", flush=True)
    
    # Stage 2 loaders
    train_dataset_s2 = ICBHICycleDataset(train_df, is_stage1=False, is_training=True)
    val_dataset_s2 = ICBHICycleDataset(val_df, is_stage1=False, is_training=False)
    test_dataset_s2 = ICBHICycleDataset(test_df, is_stage1=False, is_training=False)
    train_sampler = get_weighted_sampler(train_df['label'].values)
    train_loader_s2 = DataLoader(train_dataset_s2, batch_size=config.BATCH_SIZE, sampler=train_sampler, num_workers=4, pin_memory=True)
    val_loader_s2 = DataLoader(val_dataset_s2, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    test_loader_s2 = DataLoader(test_dataset_s2, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    print(f"Stage 2 - Train: {len(train_loader_s2)} | Val: {len(val_loader_s2)} | Test: {len(test_loader_s2)}", flush=True)
    
    # Stage 1: Self-supervised training
    print("\n" + "=" * 70, flush=True)
    print("STEP 3: Stage 1 - Self-Supervised Disentanglement", flush=True)
    print("=" * 70, flush=True)
    
    stage1_model = DisentangledMAE().to(config.DEVICE)
    print(f"Model parameters: {sum(p.numel() for p in stage1_model.parameters()):,}", flush=True)
    stage1_model = train_stage1(stage1_model, train_loader_s1, val_loader_s1, config.STAGE1_EPOCHS, config.STAGE1_LR)
    
    output_dir = Path(config.ICBHI_PROCESSED)
    torch.save(stage1_model.state_dict(), output_dir / 'stage1_model.pth')
    print("Stage 1 model saved!", flush=True)
    
    # Stage 2: Supervised training
    print("\n" + "=" * 70, flush=True)
    print("STEP 4: Stage 2 - Supervised Classification", flush=True)
    print("=" * 70, flush=True)
    
    stage2_model = PatchMixClassifier(pretrained_encoder=stage1_model.encoder_respiratory).to(config.DEVICE)
    print(f"Classifier parameters: {sum(p.numel() for p in stage2_model.parameters()):,}", flush=True)
    stage2_model = train_stage2(stage2_model, train_loader_s2, val_loader_s2, config.STAGE2_EPOCHS, config.STAGE2_LR, freeze_encoder=True)
    
    # Fine-tune
    print("\n" + "=" * 70, flush=True)
    print("STEP 5: Fine-tuning with Unfrozen Encoder", flush=True)
    print("=" * 70, flush=True)
    stage2_model = train_stage2(stage2_model, train_loader_s2, val_loader_s2, config.FINETUNE_EPOCHS, config.FINETUNE_LR, freeze_encoder=False)
    
    torch.save(stage2_model.state_dict(), output_dir / 'stage2_model.pth')
    print("Stage 2 model saved!", flush=True)
    
    # Evaluate
    print("\n" + "=" * 70, flush=True)
    print("STEP 6: Final Evaluation", flush=True)
    print("=" * 70, flush=True)
    
    all_preds, all_labels = evaluate_model(stage2_model, test_loader_s2)
    
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    
    print(f"\nSummary Metrics:", flush=True)
    print(f"  Accuracy:  {accuracy*100:.2f}%", flush=True)
    print(f"  Precision: {precision*100:.2f}%", flush=True)
    print(f"  Recall:    {recall*100:.2f}%", flush=True)
    print(f"  F1 Score:  {f1*100:.2f}%", flush=True)
    
    # Save results
    with open(output_dir / 'training_results.json', 'w') as f:
        json.dump({
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }, f, indent=2)
    
    print("\n" + "=" * 70, flush=True)
    print("TRAINING COMPLETE!", flush=True)
    print(f"Models saved to: {output_dir}", flush=True)
    print("=" * 70, flush=True)
