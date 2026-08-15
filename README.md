# AI-Generated Image Detection

A CPU-friendly AI-generated image detector built using frozen CLIP embeddings and a lightweight
classifier, with a focus on robustness under real-world image degradations (JPEG compression,
resizing, noise).

Built as part of an internship project, inspired by research gaps identified in:
Koutlis, C., et al. "AI-Generated Image Detection: Challenges and Recent Advances." In
*Countering Disinformation in the Era of Generative AI*. Springer, Cham, 2026.

## Approach

Instead of training a CNN from scratch (expensive on CPU), this project uses a pretrained
CLIP model (`openai/clip-vit-base-patch32`) as a frozen feature extractor. A simple Logistic
Regression classifier is trained on top of the 512-dimensional CLIP embeddings to distinguish
real vs. AI-generated images. This tests the "vision-language features" direction the reference
paper flags as underexplored, and keeps the whole pipeline trainable on a CPU-only laptop.

## Dataset

[CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
(real vs. AI-generated images). A subset was sampled for CPU feasibility:
- Train: 1500 REAL + 1500 FAKE
- Test: 300 REAL + 300 FAKE

## Pipeline

1. `src/data_prep.py` — samples a balanced subset from the raw CIFAKE dataset
2. `src/extract_features.py` — extracts CLIP embeddings for clean train/test images
3. `src/train.py` — trains a baseline Logistic Regression classifier on clean embeddings
4. `src/degrade.py` — applies JPEG compression, resize, and Gaussian noise to test images,
   then evaluates the baseline model's robustness to these degradations
5. `src/train_augmented.py` — retrains the classifier on clean + degraded training embeddings
   (data augmentation), then re-evaluates on both clean and degraded test sets

## Results

| Model | Clean Test Accuracy | Degraded Test Accuracy |
|---|---|---|
| Baseline (clean data only) | 92.0% | 51.0% |
| Augmented (clean + degraded training data) | 92.7% | 82.5% |

**Key finding:** The baseline model's accuracy collapses to near-random (51%) under realistic
degradations such as compression and resizing, echoing the generalization gap identified in the
reference paper. Training with degraded examples included (data augmentation) recovers most of
this lost performance (51% → 82.5%) without hurting clean-image accuracy.

## Project Structure

ai-image-detector/
├── data/
│ ├── raw/ # original CIFAKE download
│ ├── processed/ # sampled subset (clean images)
│ └── features/ # saved CLIP embeddings (.npy)
├── models/
│ ├── clip_logreg_baseline.joblib
│ └── clip_logreg_augmented.joblib
├── src/
│ ├── data_prep.py
│ ├── extract_features.py
│ ├── train.py
│ ├── degrade.py
│ └── train_augmented.py
├── requirements.txt
└── README.md


## Limitations / Future Work

- Only one generator family is represented in CIFAKE; testing on a truly unseen generator
  (e.g. a different diffusion model not in the training distribution) would more directly test
  cross-generator generalization, as recommended by the reference paper.
- Degradations were simulated with fixed parameters (JPEG quality 30, 2x downscale, fixed noise
  level); a production system would benefit from randomized degradation strength during training.
- Logistic Regression was used for speed and CPU feasibility; a small MLP head on top of CLIP
  embeddings could be explored for further gains.

## How to Run

```bash
pip install -r requirements.txt

python src/data_prep.py
python src/extract_features.py
python src/train.py
python src/degrade.py
python src/train_augmented.py
```

