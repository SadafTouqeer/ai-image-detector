import os
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

DEVICE = "cpu"
MODEL_NAME = "openai/clip-vit-base-patch32"

PROCESSED_DIR = "data/processed"
FEATURES_DIR = "data/features"


def load_clip():
    print("Loading CLIP model (this may take a minute the first time)...")
    model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model.eval()
    return model, processor


def extract_embeddings(model, processor, folder_path):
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

        inputs = processor(images=image, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            features = model.get_image_features(**inputs)

        embeddings.append(features.squeeze().numpy())

        if (i + 1) % 200 == 0 or (i + 1) == total:
            print(f"    Processed {i + 1}/{total} images")

    return np.array(embeddings)


def main():
    os.makedirs(FEATURES_DIR, exist_ok=True)
    model, processor = load_clip()

    splits = ["train", "test"]
    labels = ["REAL", "FAKE"]

    for split in splits:
        for label in labels:
            folder_path = os.path.join(PROCESSED_DIR, split, label)
            print(f"Extracting embeddings: {split}/{label}")
            embeddings = extract_embeddings(model, processor, folder_path)

            out_path = os.path.join(FEATURES_DIR, f"{split}_{label}.npy")
            np.save(out_path, embeddings)
            print(f"  Saved {embeddings.shape} to {out_path}\n")

    print("Feature extraction complete!")


if __name__ == "__main__":
    main()