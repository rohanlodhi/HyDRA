#!/usr/bin/env python
# coding: utf-8

# # COUGHVID Training with HyDRA Pipeline
# ## Complete Self-Contained Notebook
# 
# **Just run all cells in order!**
# 
# This notebook:
# 1. Prepares the COUGHVID dataset
# 2. Creates dataloaders
# 3. Defines the model
# 4. Trains the classifier
# 5. Evaluates on test set
# 6. Saves results

# ## 1. Imports and Configuration

# In[1]:


# Imports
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
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import Dataset, DataLoader
import shutil

print("✓ All imports successful!")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# In[4]:


# Configuration
class Config:
    # **SERVER PATHS** - Change these for your server
    DATA_ROOT = "/mnt/sda/aadit_rohan"  # Server data root
    COUGHVID_RAW = "/mnt/sda/aadit_rohan/coughvid-wav/public_dataset"  # Raw COUGHVID data (UPDATED)
    COUGHVID_PROCESSED = f"{DATA_ROOT}/coughvid_processed"  # Processed data

    # Audio Parameters
    SR = 16000              # Sample rate (16kHz)
    DURATION = 4.0          # Duration in seconds

    # Spectrogram Parameters
    N_MELS = 128            # Number of mel bands
    TARGET_LENGTH = 1024    # Time frames for spectrogram

    # Training Parameters
    BATCH_SIZE = 16         # Batch size (reduce if OOM)
    NUM_EPOCHS = 50         # Number of epochs
    LEARNING_RATE = 1e-4    # Learning rate
    NUM_CLASSES = 3         # Healthy, Respiratory, COVID

    # Model Architecture
    EMBED_DIM = 768         # ViT embedding dimension

    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

config = Config()
print("Configuration:")
print(f"  Device: {config.DEVICE}")
print(f"  Data Root: {config.DATA_ROOT}")
print(f"  Raw Data: {config.COUGHVID_RAW}")
print(f"  Batch Size: {config.BATCH_SIZE}")
print(f"  Epochs: {config.NUM_EPOCHS}")
print(f"  Num Classes: {config.NUM_CLASSES}")


# ## 2. Data Preparation
# This cell prepares the COUGHVID dataset (run once)

# In[5]:


def prepare_coughvid_dataset():
    """
    Prepare COUGHVID dataset: load metadata, filter, create labels, split data
    """
    coughvid_dir = Path(config.COUGHVID_RAW)
    output_dir = Path(config.COUGHVID_PROCESSED)

    # Check if already processed
    if output_dir.exists() and (output_dir / 'train_metadata.csv').exists():
        print("✓ Dataset already prepared!")
        return

    print("Preparing COUGHVID dataset...")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load metadata
    print("\nStep 1: Loading metadata from JSON files...")
    metadata_list = []
    json_files = list(coughvid_dir.glob("*.json"))
    print(f"Found {len(json_files)} JSON files")

    for json_file in tqdm(json_files, desc="Loading metadata"):
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            data['uuid'] = json_file.stem

            # Handle expert labels
            if 'expert_labels_4' in data:
                expert = data.pop('expert_labels_4')
                for key, value in expert.items():
                    data[f'expert_{key}'] = value

            metadata_list.append(data)
        except:
            continue

    df = pd.DataFrame(metadata_list)
    print(f"Loaded {len(df)} samples")

    # Filter by cough detection confidence
    print("\nStep 2: Filtering by cough detection...")
    if 'cough_detected' in df.columns:
        df['cough_detected'] = pd.to_numeric(df['cough_detected'], errors='coerce')
        df = df[df['cough_detected'] >= 0.5]
        print(f"Samples with cough detected >= 0.5: {len(df)}")

    # Create labels
    print("\nStep 3: Creating labels...")
    def assign_label(row):
        if 'status' in row and pd.notna(row['status']):
            status = str(row['status']).lower()
            if status == 'healthy':
                return 0
            elif status == 'symptomatic':
                if 'respiratory_condition' in row and str(row['respiratory_condition']) == 'True':
                    return 1
                elif 'expert_diagnosis' in row and pd.notna(row['expert_diagnosis']):
                    diagnosis = str(row['expert_diagnosis']).lower()
                    if 'covid' in diagnosis:
                        return 2
                    else:
                        return 1
                else:
                    return 1
            elif 'covid' in status:
                return 2

        if 'respiratory_condition' in row and str(row['respiratory_condition']) == 'True':
            return 1

        return 0

    df['label'] = df.apply(assign_label, axis=1)

    print("\nLabel Distribution:")
    print(df['label'].value_counts().sort_index())
    print("\n0: Healthy, 1: Respiratory, 2: COVID-19")

    # Split data
    print("\nStep 4: Creating train/val/test splits...")
    train_df, temp_df = train_test_split(df, test_size=0.3, stratify=df['label'], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42)

    print(f"Train: {len(train_df)} samples")
    print(f"Val: {len(val_df)} samples")
    print(f"Test: {len(test_df)} samples")

    # Create directories and copy files
    for split_name, split_df in [('train', train_df), ('val', val_df), ('test', test_df)]:
        split_dir = output_dir / split_name
        split_dir.mkdir(exist_ok=True)

        print(f"\nCopying {split_name} files...")
        for _, row in tqdm(split_df.iterrows(), total=len(split_df)):
            uuid = row['uuid']

            # Find audio file
            for ext in ['.webm', '.ogg', '.wav', '.mp3']:
                src_file = coughvid_dir / f"{uuid}{ext}"
                if src_file.exists():
                    dst_file = split_dir / f"{uuid}{ext}"
                    shutil.copy2(src_file, dst_file)
                    break

    # Save metadata CSVs
    train_df.to_csv(output_dir / 'train_metadata.csv', index=False)
    val_df.to_csv(output_dir / 'val_metadata.csv', index=False)
    test_df.to_csv(output_dir / 'test_metadata.csv', index=False)

    print("\n✓ Dataset preparation complete!")
    print(f"Output directory: {output_dir}")

# Run data preparation
prepare_coughvid_dataset()


# ## 3. Dataset Class

# In[12]:


class CoughvidDataset(Dataset):
    """
    COUGHVID Dataset for respiratory audio classification
    """

    def __init__(self, data_dir, metadata_csv, config, augment=True):
        self.data_dir = Path(data_dir)
        self.config = config
        self.augment = augment

        # Load metadata
        self.metadata = pd.read_csv(metadata_csv)

        # Get audio paths and labels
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

        # Initialize transforms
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
        """Load and preprocess audio"""
        waveform, sr = torchaudio.load(path)

        # Resample if necessary
        if sr != self.config.SR:
            resampler = T.Resample(sr, self.config.SR)
            waveform = resampler(waveform)

        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # Target length
        target_length = int(self.config.SR * self.config.DURATION)

        # Pad or trim
        if waveform.shape[1] < target_length:
            padding = target_length - waveform.shape[1]
            waveform = F.pad(waveform, (0, padding))
        else:
            waveform = waveform[:, :target_length]

        # Apply augmentations
        if self.augment:
            # Time stretch (skip if causes issues)
            # if random.random() > 0.5:
            #     stretch_factor = random.uniform(0.9, 1.1)
            #     waveform = torchaudio.functional.speed(waveform, self.config.SR, stretch_factor)

            # Add noise
            if random.random() > 0.5:
                noise = torch.randn_like(waveform) * random.uniform(0.001, 0.005)
                waveform = waveform + noise

            # Volume augmentation
            if random.random() > 0.5:
                waveform = waveform * random.uniform(0.8, 1.2)

        return waveform

    def create_spectrogram(self, waveform):
        """Convert waveform to Log Mel Spectrogram"""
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
        return len(self.audio_paths)

    def __getitem__(self, idx):
        waveform = self.load_audio(self.audio_paths[idx])
        spec = self.create_spectrogram(waveform)

        return {
            'clean': spec,
            'label': self.labels[idx]
        }

print("✓ Dataset class defined")


# ## 4. Create Dataloaders

# In[13]:


# Create datasets
data_root = Path(config.COUGHVID_PROCESSED)

train_dataset = CoughvidDataset(
    data_dir=data_root / 'train',
    metadata_csv=data_root / 'train_metadata.csv',
    config=config,
    augment=True
)

val_dataset = CoughvidDataset(
    data_dir=data_root / 'val',
    metadata_csv=data_root / 'val_metadata.csv',
    config=config,
    augment=False
)

test_dataset = CoughvidDataset(
    data_dir=data_root / 'test',
    metadata_csv=data_root / 'test_metadata.csv',
    config=config,
    augment=False
)

print(f"Train samples: {len(train_dataset)}")
print(f"Val samples: {len(val_dataset)}")
print(f"Test samples: {len(test_dataset)}")

# Create dataloaders
train_loader = DataLoader(
    train_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=True,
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
print("\n✓ Dataloaders ready!")


# ## 5. Calculate Class Weights (for Imbalanced Data)

# In[8]:


# Calculate class weights
train_df = pd.read_csv(data_root / 'train_metadata.csv')
class_counts = train_df['label'].value_counts().sort_index()

total = len(train_df)
weights = []
for label in sorted(class_counts.index):
    weight = total / (len(class_counts) * class_counts[label])
    weights.append(weight)

class_weights = torch.tensor(weights, dtype=torch.float32).to(config.DEVICE)

print("Class Distribution:")
for i, count in class_counts.items():
    class_name = ['Healthy', 'Respiratory', 'COVID-19'][i]
    print(f"  {class_name}: {count} samples ({100*count/total:.1f}%)")

print(f"\nClass Weights: {class_weights.cpu().numpy()}")
print("(Higher weights for minority classes)")


# ## 6. Model Architecture

# In[9]:


class PatchMixClassifier(nn.Module):
    """
    Respiratory Disease Classifier using ViT backbone
    """

    def __init__(self, num_classes=3, embed_dim=768):
        super(PatchMixClassifier, self).__init__()

        # ViT backbone
        self.encoder = timm.create_model(
            'vit_base_patch16_224',
            pretrained=True,
            num_classes=0,
            global_pool=''
        )

        # Projection head
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(embed_dim, embed_dim)
        )

        # Classification head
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
        cls_logits = self.cls_head(z)
        return cls_logits

# Create model
model = PatchMixClassifier(
    num_classes=config.NUM_CLASSES,
    embed_dim=config.EMBED_DIM
).to(config.DEVICE)

print(f"✓ Model created")
print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")


# ## 7. Training Setup

# In[10]:


# Loss function with class weights
criterion = nn.CrossEntropyLoss(weight=class_weights)

# Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=config.LEARNING_RATE,
    weight_decay=1e-4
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

print("✓ Training setup complete")
print(f"Optimizer: AdamW (lr={config.LEARNING_RATE})")
print(f"Scheduler: CosineAnnealing")
print(f"Loss: CrossEntropy with class weights")


# ## 8. Training Loop
# **This cell will take several hours to run depending on your GPU**

# In[14]:


best_val_acc = 0.0

print("="*70)
print("Starting Training")
print("="*70)

for epoch in range(config.NUM_EPOCHS):
    print(f"\nEpoch [{epoch+1}/{config.NUM_EPOCHS}]")
    print("-"*70)

    # ========== TRAINING ==========
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0

    pbar = tqdm(train_loader, desc="Training")
    for batch in pbar:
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

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100 * train_correct / train_total:.2f}%'
        })

    avg_train_loss = train_loss / len(train_loader)
    train_acc = 100 * train_correct / train_total

    # ========== VALIDATION ==========
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation"):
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
    print(f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    print(f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%")
    print(f"LR: {scheduler.get_last_lr()[0]:.6f}")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
        }, f'{config.DATA_ROOT}/best_model.pth')
        print(f"✓ Saved best model (Val Acc: {best_val_acc:.2f}%)")

print("\n" + "="*70)
print("Training Complete!")
print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
print("="*70)

# Save history
with open(f'{config.DATA_ROOT}/training_history.json', 'w') as f:
    json.dump(history, f, indent=2)
print("\n✓ Saved training history")


# ## 9. Test Evaluation

# In[ ]:


# Load best model
checkpoint = torch.load(f'{config.DATA_ROOT}/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
print(f"Loaded best model from epoch {checkpoint['epoch']+1}")

# Evaluate on test set
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for batch in tqdm(test_loader, desc="Testing"):
        spectrograms = batch['clean'].to(config.DEVICE)
        labels = batch['label']

        outputs = model(spectrograms)
        _, predicted = torch.max(outputs, 1)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

# Calculate metrics
class_names = ['Healthy', 'Respiratory', 'COVID-19']

print("\n" + "="*70)
print("Test Set Evaluation")
print("="*70)
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=class_names))

print("\nConfusion Matrix:")
cm = confusion_matrix(all_labels, all_preds)
print(cm)

print("\nPer-Class Accuracy:")
for i, class_name in enumerate(class_names):
    if cm[i].sum() > 0:
        class_acc = 100 * cm[i, i] / cm[i].sum()
        print(f"  {class_name}: {class_acc:.2f}%")

overall_acc = 100 * np.trace(cm) / np.sum(cm)
print(f"\nOverall Test Accuracy: {overall_acc:.2f}%")

# Save results
test_results = {
    'test_accuracy': float(overall_acc),
    'predictions': [int(p) for p in all_preds],
    'labels': [int(l) for l in all_labels]
}

with open(f'{config.DATA_ROOT}/test_results.json', 'w') as f:
    json.dump(test_results, f, indent=2)

print("\n✓ Saved test results")
print("="*70)


# ## 10. Training Visualization (Optional)

# In[ ]:


import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Loss plot
ax1.plot(history['train_loss'], label='Train Loss')
ax1.plot(history['val_loss'], label='Val Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training and Validation Loss')
ax1.legend()
ax1.grid(True)

# Accuracy plot
ax2.plot(history['train_acc'], label='Train Accuracy')
ax2.plot(history['val_acc'], label='Val Accuracy')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Training and Validation Accuracy')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig(f'{config.DATA_ROOT}/training_curves.png', dpi=150, bbox_inches='tight')
plt.show()

print("✓ Saved training curves")


# ## ✅ Training Complete!
# 
# Files saved:
# - `best_model.pth` - Best model checkpoint
# - `training_history.json` - Loss and accuracy per epoch  
# - `test_results.json` - Final test evaluation
# - `training_curves.png` - Visualization
# 
# All files are in: `/mnt/sda/aadit_rohan/`
