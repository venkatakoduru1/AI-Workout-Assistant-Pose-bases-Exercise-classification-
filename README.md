# AI Workout Assistant  
### Pose-Based Exercise Classification with Temporal Modeling

## Overview
This project investigates **pose-based exercise classification** using synthetic motion data from the *InfiniteRep* dataset.  
The goal is to understand how **representation choice** (static vs temporal) and **model inductive bias** (classical vs sequence models) affect performance in human-motion understanding tasks.

Rather than optimizing for a single accuracy number, this project emphasizes:
- clean preprocessing,
- fair evaluation,
- and explicit analysis of failure modes under distribution shift.

---

## Problem Statement
Given human pose data extracted per video frame, classify the performed exercise among **10 exercise types** (e.g., squat, push-up, curl).

Two key modeling questions are explored:
1. Can **static, rep-level features** support reliable classification?
2. Do **temporal sequence models** generalize better for human motion data?

---

## Dataset
- **Source**: InfiniteRep (synthetic exercise motion dataset)
- **Modalities**:
  - Joint **angles**
  - Joint **positions**
- **Representations**:
  - **Frame-wise sequences** (100 frames per sample)
  - **Rep-wise summaries** (variable-length motion per repetition)

### Notes
- Test data differs in distribution and size from training data.
- No manual relabeling or leakage correction was applied.
- All preprocessing decisions are explicit and reproducible.

---

## Approach

### Preprocessing
- Converted Excel-based pose data into `.npy` tensors
- Standardized sequence length to **100 frames**
- Added motion features:
  - First-order derivatives (velocity)
  - Second-order derivatives (acceleration)
- Normalized features using training-set statistics only

### Models

#### KNN (Classical Baseline)
- Input: rep-wise biomechanical summaries
- Features: mean, std, min, max, range per joint
- Purpose: diagnostic baseline

#### BiLSTM (Sequence Model)
- Input: (T=100, D=27) pose trajectories
- Architecture:
  - 2-layer bidirectional LSTM
  - Temporal mean pooling
  - Linear classifier
- Optimizer: AdamW with early stopping

---

## Results

### KNN
- Near-chance accuracy
- Poor generalization
- Indicates static summaries lose discriminative temporal information

### BiLSTM
- >99% validation accuracy on in-distribution data
- Significant drop on held-out test set

**Interpretation**:
- Temporal models learn motion patterns effectively
- Performance degrades under distribution shift

---

## Key Insights
- Representation choice dominates performance
- Static summaries are insufficient for complex motion
- Temporal models are sensitive to preprocessing and data consistency
- Honest evaluation reveals real-world failure modes

---

## Project Structure
```
ai-workout-assistant/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── data/
│   ├── models/
│   ├── training/
│   └── evaluation/
├── results/
│   └── metrics/
└── README.md
```

---

## How to Run

### Preprocessing
```bash
python scripts/preprocess_data.py
```

### Train KNN
```bash
python -m src.training.train_knn
```

### Train BiLSTM
```bash
python -m src.training.train_lstm
```

---

## Limitations
- Small, distribution-shifted test set
- Results are diagnostic, not benchmark-competitive

---

## Future Work
- Clean re-splitting of dataset
- Transformer-based temporal models
- Evaluation on real video pose data

---

