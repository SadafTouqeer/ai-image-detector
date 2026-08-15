import os
import random
import shutil

random.seed(42)

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"

TRAIN_PER_CLASS = 1500
TEST_PER_CLASS = 300


def sample_images(src_folder, dest_folder, n_samples):
    os.makedirs(dest_folder, exist_ok=True)
    all_files = os.listdir(src_folder)
    print(f"  Found {len(all_files)} images in {src_folder}")

    sampled = random.sample(all_files, min(n_samples, len(all_files)))

    for fname in sampled:
        src_path = os.path.join(src_folder, fname)
        dest_path = os.path.join(dest_folder, fname)
        shutil.copy2(src_path, dest_path)

    print(f"  Copied {len(sampled)} images to {dest_folder}")


def main():
    splits = {
        "train": TRAIN_PER_CLASS,
        "test": TEST_PER_CLASS,
    }

    for split, n_samples in splits.items():
        for label in ["REAL", "FAKE"]:
            src = os.path.join(RAW_DIR, split, label)
            dest = os.path.join(PROCESSED_DIR, split, label)
            print(f"Processing {split}/{label}...")
            sample_images(src, dest, n_samples)

    print("\nData preparation complete!")


if __name__ == "__main__":
    main()