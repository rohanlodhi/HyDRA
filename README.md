# Disentangled PatchMix AST

PyTorch implementation of **DiP-AST** (Disentangled PatchMix Audio Spectrogram Transformer), a noise-robust architecture for classifying respiratory diseases (COPD, Asthma) from small, noisy smartphone datasets.

This approach combines **self-supervised disentanglement** (to physically separate background noise from disease features) with **PatchMix contrastive learning** (to handle data scarcity).

---

## Architecture Overview

### Stage 1: Disentanglement

```mermaid
graph LR
    A[Input Spec] --> B(Masked)
    A --> C(Time-Shuffled)
    B --> D[Respiratory Encoder]
    C --> E[Noise Encoder]
    D -- Orthogonal Loss --> E
    D --> F[Decoder]
    E --> F
    F --> G[Reconstructed Spec]
```

### Stage 2: Classification

**Backbone:** AST (Audio Spectrogram Transformer) pretrained on ImageNet/AudioSet.

**Input Pipeline:** Raw Audio (resampled to 16kHz) → Log Mel Spectrogram (128×1024)

