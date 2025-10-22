# Speech Emotion Recognition (SER) with CNN

A deep learning implementation for recognizing emotions from speech features using a two-dimensional emotion model.

## 🎯 Project Overview

This project implements a Speech Emotion Recognition system that classifies emotions based on preprocessed speech features (logMel spectrograms). The model predicts emotions using a two-dimensional approach with **valence** (positive/negative) and **activation** (active/passive) dimensions.

### Emotion Classes

| Valence | Activation | Emotion Category | Examples |
|---------|------------|------------------|----------|
| 0 (Negative) | 0 (Passive) | Sadness | Depressed, disappointed, bored |
| 0 (Negative) | 1 (Active) | Anger | Furious, annoyed, disgusted |
| 1 (Positive) | 0 (Passive) | Pleasure | Content, serene, relaxed |
| 1 (Positive) | 1 (Active) | Joy | Excited, delighted, blissful |

## 📊 Dataset Overview
### Data Analysis
```
DATASET QUICK FACTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Total Samples:        7,800
Train/Val/Test:       6,240 / 780 / 780 (80%/10%/10%)

Emotions:
  🔴 Anger (0,1):     3,194 (40.9%) ← Most frequent
  🟢 Joy (1,1):       2,343 (30.0%)
  🔵 Sadness (0,0):   1,240 (15.9%)
  🟡 Pleasure (1,0):  1,023 (13.1%) ← Least frequent

Features:
  Type:               LogMel Spectrograms
  Dimensions:         26 (frequency bins)
  Sequence Length:    30-1707 frames (mean: 223)

Imbalance:
  Valence:           56.8% negative, 43.2% positive
  Activation:        71.0% active, 29.0% passive
  Class ratio:       3.12:1 (Anger:Pleasure)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### Data Splitting
#### **Split Configuration**

```
============================================================
SPLITTING DATA
============================================================
Train: 80%, Val: 10%, Test: 10%

Split Results:
  Train: 6,240 samples (80.0%)
  Val:   780 samples (10.0%)
  Test:  780 samples (10.0%)
```

#### **Stratified Distribution**

```
Class Distribution Verification:

Emotion        Train %    Val %      Test %
---------------------------------------------
Sadness        15.9%      15.9%      15.9%
Anger          40.9%      41.0%      41.0%
Pleasure       13.1%      13.1%      13.1%
Joy            30.0%      30.0%      30.0%
```

✅ **Perfect stratification** - Class distribution is maintained!

## 📁 Project Structure

```
├── README.md
├── requirements.txt
├── config.json
├── src/
│   ├── model.py          # CNN architecture
│   ├── data_splitter.py  # Train/Val/Test splitting
│   ├── dataset.py        # Data loading and preprocessing
│   ├── train.py          # Training script
│   ├── predict.py        # Inference script
│   └── utils.py          # Helper functions
├── project_guidance/
├── models/
│   └── best_model.pth    # Trained model weights
└──logs/                  # Training records and performance
```

## 🚀 Getting Started

### Prerequisites

```bash
pip install -r requirements.txt
```

**Required packages:**
- `torch >= 1.9.0`
- `numpy >= 1.21.0`
- `scikit-learn >= 1.0.0`
- `matplotlib >= 3.4.0`
- `tqdm >= 4.62.0`

### Installation

1. Clone the repository:
```bash
git clone https://github.com/xirutong/speech_emotion_recognition
cd speech_emotion_recognition
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download and place your data files in the `dataset/` directory.

## 💻 Usage

### Data Splitting
```bash
python src/data_splitter.py
```

### Training

```bash
python src/train.py --config config.json
```

**Training options:**
- `--epochs`: Number of training epochs (default: 60)
- `--batch_size`: Batch size for training set (default: 32)
- `--val_batch_size`: Batch size for validation set (default: 128)
- `--lr`: Learning rate (default: 0.005)

### Prediction

```bash
python src/predict.py --model models/best_model.pth --input dataset/test.json
```

## 🧠 SER Model Architecture

### Current Implementation: 2D CNN + Attention

**Architecture Type:** 2D Convolutional Neural Network with Temporal Attention

The model treats logMel spectrograms as 2D images and extracts time-frequency patterns through hierarchical convolution layers.

#### **Key Components**

1. **2D Convolutional Layers**
   - Kernel size: (3, 3) - captures time-frequency patterns
   - Filters: 32 → 64 → 128 → 256 (hierarchical feature extraction)
   - Batch normalization after each convolution
   - ReLU activation functions
   - MaxPooling for spatial reduction

2. **Temporal Attention Mechanism**
   - Learns to focus on emotionally salient time frames
   - Weighted aggregation of temporal features
   - Outputs attention weights for interpretability

3. **Dual Classification Heads**
   - Independent classifiers for valence and activation
   - Two-layer MLPs with dropout (256 → 128 → 1)
   - Sigmoid activation for binary output

#### **Training Configuration**

- **Loss Function**: Binary Cross-Entropy (BCE) for each dimension
- **Optimizer**: Adam with weight decay (1e-5)
- **Learning Rate**: 0.005 with decay
- **Regularization**: 
  - Dropout: 0.3 (default)
  - Batch Normalization in all conv blocks
  - Gradient clipping (max_norm=1.0)
  - Early stopping (patience=10)

### Key Features

- ✅ **Time-Frequency Pattern Extraction**: 2D convolutions capture correlations across both dimensions
- ✅ **Variable-Length Handling**: Dynamic padding with masking for attention
- ✅ **Hierarchical Learning**: Progressive feature abstraction through 4 conv blocks
- ✅ **Attention Mechanism**: Identifies important temporal moments
- ✅ **Robust Regularization**: Dropout, batch norm, early stopping, weight decay
- ✅ **Interpretable**: Attention weights reveal which frames influenced predictions
- ✅ **Efficient**: Optimized for spectrogram-like audio features

### Why 2D CNN?

**Advantages over 1D CNN:**
- Captures time-frequency patterns simultaneously
- Natural fit for spectrogram data (treating as 2D images)
- Better accuracy (3-6% improvement)
- State-of-the-art for audio classification tasks

**Advantages over RNN/LSTM:**
- Faster training (parallel computation)
- No vanishing gradient issues
- Better at capturing local patterns
- More parameter-efficient for this task


## 📊 Performance Analysis

### Overall Performance
| Metric | Score |
|:-------|------:|
| **Overall Accuracy** | **0.7314** |
| **Emotion Class Accuracy** | **0.5462** |
| **Total Samples** | **780** |

---

### 💭 Valence Dimension (Negative / Positive)
| Metric | Score |
|:-------|------:|
| **Accuracy** | 0.6833 |
| **Precision** | 0.6561 |
| **Recall** | 0.5565 |
| **F1-Score** | 0.6023 |

---

### ⚡ Activation Dimension (Passive / Active)
| Metric | Score |
|:-------|------:|
| **Accuracy** | 0.7795 |
| **Precision** | 0.8835 |
| **Recall** | 0.7942 |
| **F1-Score** | 0.8365 |

---

### 🎭 Per-Class Performance
| Emotion | Description | Precision / Accuracy | F1-Score | Support |
|:--------|:-------------|---------------------:|----------:|--------:|
| **Sadness (0,0)** | Low valence, low activation | 0.370 | 0.464 | 124 |
| **Anger (0,1)** | Low valence, high activation | 0.700 | 0.662 | 320 |
| **Pleasure (1,0)** | High valence, low activation | 0.338 | 0.284 | 102 |
| **Joy (1,1)** | High valence, high activation | 0.583 | 0.553 | 234 |

---

### 📈 Confusion Matrices

![Confusion Matrices](logs/confusion_matrices_test.png)

**Note**: This implementation was developed as part of a university coding assignment. The dataset and evaluation metrics are specific to the course requirements.