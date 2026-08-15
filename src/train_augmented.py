import os
import numpy as np
import joblib
from io import BytesIO
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

DEVICE = "cpu"
MODEL_NAME = "openai/clip-vit-base-patch32"

PROCESSED_DIR = "data/processed"
FEATURES_DIR = "data/features"
MODELS_DIR = "models"


def load_clip():
    print("Loading CLIP model...")
    model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model.eval()
    return model, processor


def degrade_image(image):
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=30)
    buffer.seek(0)
    image = Image.open(buffer).convert("RGB")

    w, h = image.size
    image = image.resize((w // 2, h // 2))
    image = image.resize((w, h))

    arr = np.array(image).astype(np.float32)
    noise = np.random.normal(0, 15, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    image = Image.fromarray(arr)

    return image


def extract_embeddings_degraded(model, processor, folder_path):
    embeddings = []
    filenames = os.listdir(folder_path)
    total = len(filenames)

    for i, fname in enumerate(filenames):
        img_path = os.path.join(folder_path, fname)
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"    Skipping {fname}: {e}")
            continue

        image = degrade_image(image)

        inputs = processor(images=image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            features = model.get_image_features(**inputs)

        embeddings.append(features.squeeze().numpy())

        if (i + 1) % 200 == 0 or (i + 1) == total:
            print(f"    Processed {i + 1}/{total} images")

    return np.array(embeddings)


def load_clean_split(split):
    real = np.load(os.path.join(FEATURES_DIR, f"{split}_REAL.npy"))
    fake = np.load(os.path.join(FEATURES_DIR, f"{split}_FAKE.npy"))
    X = np.concatenate([real, fake], axis=0)
    y = np.concatenate([np.zeros(len(real)), np.ones(len(fake))])
    return X, y


def main():
    model, processor = load_clip()

    print("\nExtracting DEGRADED embeddings for train/REAL...")
    real_deg = extract_embeddings_degraded(model, processor, os.path.join(PROCESSED_DIR, "train", "REAL"))
    np.save(os.path.join(FEATURES_DIR, "train_REAL_degraded.npy"), real_deg)

    print("\nExtracting DEGRADED embeddings for train/FAKE...")
    fake_deg = extract_embeddings_degraded(model, processor, os.path.join(PROCESSED_DIR, "train", "FAKE"))
    np.save(os.path.join(FEATURES_DIR, "train_FAKE_degraded.npy"), fake_deg)

    X_clean, y_clean = load_clean_split("train")
    X_degraded_train = np.concatenate([real_deg, fake_deg], axis=0)
    y_degraded_train = np.concatenate([np.zeros(len(real_deg)), np.ones(len(fake_deg))])

    X_train_aug = np.concatenate([X_clean, X_degraded_train], axis=0)
    y_train_aug = np.concatenate([y_clean, y_degraded_train], axis=0)

    print(f"\nAugmented training set shape: {X_train_aug.shape}")

    print("\nTraining augmented Logistic Regression classifier...")
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_aug, y_train_aug)

    X_test_clean, y_test_clean = load_clean_split("test")
    y_pred_clean = clf.predict(X_test_clean)
    acc_clean = accuracy_score(y_test_clean, y_pred_clean)
    print(f"\nClean Test Accuracy (augmented model): {acc_clean:.4f}")

    print("\nExtracting DEGRADED embeddings for test set (for evaluation)...")
    real_test_deg = extract_embeddings_degraded(model, processor, os.path.join(PROCESSED_DIR, "test", "REAL"))
    fake_test_deg = extract_embeddings_degraded(model, processor, os.path.join(PROCESSED_DIR, "test", "FAKE"))

    X_test_degraded = np.concatenate([real_test_deg, fake_test_deg], axis=0)
    y_test_degraded = np.concatenate([np.zeros(len(real_test_deg)), np.ones(len(fake_test_deg))])

    y_pred_degraded = clf.predict(X_test_degraded)
    acc_degraded = accuracy_score(y_test_degraded, y_pred_degraded)

    print(f"\nDegraded Test Accuracy (augmented model): {acc_degraded:.4f}")
    print("\nClassification Report (degraded test, augmented model):")
    print(classification_report(y_test_degraded, y_pred_degraded, target_names=["REAL", "FAKE"]))

    model_path = os.path.join(MODELS_DIR, "clip_logreg_augmented.joblib")
    joblib.dump(clf, model_path)
    print(f"\nAugmented model saved to {model_path}")

    print("\n=== SUMMARY ===")
    print(f"Baseline model on degraded test:  0.5100 (from earlier run)")
    print(f"Augmented model on clean test:    {acc_clean:.4f}")
    print(f"Augmented model on degraded test: {acc_degraded:.4f}")


if __name__ == "__main__":
    main()