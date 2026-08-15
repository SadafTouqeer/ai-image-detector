import os
import numpy as np
import joblib
from io import BytesIO
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor

DEVICE = "cpu"
MODEL_NAME = "openai/clip-vit-base-patch32"

PROCESSED_DIR = "data/processed/test"
MODELS_DIR = "models"


def load_clip():
    print("Loading CLIP model...")
    model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model.eval()
    return model, processor


def degrade_image(image):
    # 1. JPEG compression (quality 30)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=30)
    buffer.seek(0)
    image = Image.open(buffer).convert("RGB")

    # 2. Resize down then back up (simulates re-upload/downscale)
    w, h = image.size
    image = image.resize((w // 2, h // 2))
    image = image.resize((w, h))

    # 3. Add Gaussian noise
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

        if (i + 1) % 100 == 0 or (i + 1) == total:
            print(f"    Processed {i + 1}/{total} images")

    return np.array(embeddings)


def main():
    model, processor = load_clip()

    print("\nExtracting DEGRADED embeddings for test/REAL...")
    real_deg = extract_embeddings_degraded(model, processor, os.path.join(PROCESSED_DIR, "REAL"))

    print("\nExtracting DEGRADED embeddings for test/FAKE...")
    fake_deg = extract_embeddings_degraded(model, processor, os.path.join(PROCESSED_DIR, "FAKE"))

    X_test_degraded = np.concatenate([real_deg, fake_deg], axis=0)
    y_test_degraded = np.concatenate([
        np.zeros(len(real_deg)),
        np.ones(len(fake_deg))
    ])

    print("\nLoading trained baseline classifier...")
    clf = joblib.load(os.path.join(MODELS_DIR, "clip_logreg_baseline.joblib"))

    from sklearn.metrics import accuracy_score, classification_report
    y_pred = clf.predict(X_test_degraded)
    acc = accuracy_score(y_test_degraded, y_pred)

    print(f"\nDegraded Test Accuracy: {acc:.4f}")
    print("\nClassification Report (degraded images):")
    print(classification_report(y_test_degraded, y_pred, target_names=["REAL", "FAKE"]))


if __name__ == "__main__":
    main()