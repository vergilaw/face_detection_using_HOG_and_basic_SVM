import numpy as np
import os
from hog_extractor import HOGFeatureExtractor
from svm_classifier import SimpleSVM
from utils import load_dataset


def train_face_detector(positive_dir, negative_dir, model_save_path='face_detector.npz'):
    print("FACE DETECTOR TRAINING")

    print("\n[1/4] Loading dataset...")
    images, labels = load_dataset(
        positive_dir,
        negative_dir,
        target_size=(64, 64),
        max_samples=1000
    )

    print(f"Total samples: {len(images)}")
    print(f"Positive: {np.sum(labels == 1)}, Negative: {np.sum(labels == -1)}")

    print("\n[2/4] Extracting HOG features...")
    hog = HOGFeatureExtractor(cell_size=8, block_size=2, bins=9)

    X = []
    for i, img in enumerate(images):
        if (i + 1) % 50 == 0:
            print(f"Processing image {i + 1}/{len(images)}...")

        features = hog.extract_features(img)
        X.append(features)

    X = np.array(X)
    print(f"Feature matrix shape: {X.shape}")

    print("\n[3/4] Normalizing features...")
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0) + 1e-8
    X_normalized = (X - mean) / std

    np.savez('normalization_params.npz', mean=mean, std=std)
    print("Saved normalization parameters")

    print("\n[4/4] Training SVM classifier...")
    svm = SimpleSVM(
        learning_rate=0.0001,
        lambda_param=0.01,
        n_iterations=1000
    )

    svm.fit(X_normalized, labels)

    predictions = svm.predict(X_normalized)
    accuracy = np.mean(predictions == labels)
    print(f"\nTraining Accuracy: {accuracy * 100:.2f}%")

    svm.save_model(model_save_path)

    np.savez('hog_params.npz',
             cell_size=hog.cell_size,
             block_size=hog.block_size,
             bins=hog.bins)
    print("Saved HOG parameters")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED!")
    print("=" * 60)
    print(f"Model saved to: {model_save_path}")
    print(f"Ready to detect faces!")


if __name__ == "__main__":
    POSITIVE_DIR = "data/faces"
    NEGATIVE_DIR = "data/non_faces"

    if not os.path.exists(POSITIVE_DIR):
        print(f"ERROR: Directory {POSITIVE_DIR} not found!")
        print("Please create the directory and add face images.")
        exit(1)

    if not os.path.exists(NEGATIVE_DIR):
        print(f"ERROR: Directory {NEGATIVE_DIR} not found!")
        print("Please create the directory and add non-face images.")
        exit(1)

    train_face_detector(POSITIVE_DIR, NEGATIVE_DIR)