import os
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

FEATURES_DIR = "data/features"
MODELS_DIR = "models"


def load_split(split):
    real = np.load(os.path.join(FEATURES_DIR, f"{split}_REAL.npy"))
    fake = np.load(os.path.join(FEATURES_DIR, f"{split}_FAKE.npy"))

    X = np.concatenate([real, fake], axis=0)
    y = np.concatenate([
        np.zeros(len(real)),  # REAL = 0
        np.ones(len(fake))    # FAKE = 1
    ])

    return X, y


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Loading training data...")
    X_train, y_train = load_split("train")
    print(f"  Train shape: {X_train.shape}")

    print("Loading test data...")
    X_test, y_test = load_split("test")
    print(f"  Test shape: {X_test.shape}")

    print("\nTraining Logistic Regression classifier...")
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    print("\nEvaluating on test set...")
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nTest Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["REAL", "FAKE"]))

    model_path = os.path.join(MODELS_DIR, "clip_logreg_baseline.joblib")
    joblib.dump(clf, model_path)
    print(f"\nModel saved to {model_path}")


if __name__ == "__main__":
    main()