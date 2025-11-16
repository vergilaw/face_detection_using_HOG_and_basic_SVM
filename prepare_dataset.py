import os
import urllib.request
import zipfile
from PIL import Image
import numpy as np


def create_directories():
    dirs = [
        'data/faces',
        'data/non_faces',
        'test_images',
        'results'
    ]

    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"Created: {d}")


def download_sample_dataset():
    print("\n" + "=" * 60)
    print("DATASET PREPARATION GUIDE")
    print("=" * 60)

    print("\nOption 1: Manual Collection")
    print("-" * 40)
    print("1. Collect face images:")
    print("   - Google Images: search 'face front view'")
    print("   - Minimum 100 images")
    print("   - Save to: data/faces/")
    print("   - Format: JPG, PNG")
    print("   - Size: any (will be resized to 64x64)")

    print("\n2. Collect non-face images:")
    print("   - Google Images: search 'landscapes', 'objects', 'textures'")
    print("   - Minimum 100 images")
    print("   - Save to: data/non_faces/")
    print("   - Should NOT contain faces")

    print("\n" + "=" * 60)
    print("\nOption 2: Use Webcam to Collect Faces")
    print("-" * 40)
    print("Run: python collect_from_webcam.py")
    print("(Will create this script next)")

    print("\n" + "=" * 60)
    print("\nOption 3: Download from Public Datasets")
    print("-" * 40)
    print("1. LFW Dataset: http://vis-www.cs.umass.edu/lfw/")
    print("2. CelebA: https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html")
    print("3. Extract and organize into data/faces/")

    print("\n" + "=" * 60)


def create_synthetic_non_faces(output_dir='data/non_faces', count=100):

    print(f"\nCreating {count} synthetic non-face images...")

    for i in range(count):
        pattern_type = np.random.choice(['gradient', 'noise', 'stripes'])

        img = np.zeros((64, 64, 3), dtype=np.uint8)

        if pattern_type == 'gradient':
            # Gradient
            for x in range(64):
                for y in range(64):
                    img[y, x] = [x * 4, y * 4, (x + y) * 2]

        elif pattern_type == 'noise':
            # Random noise
            img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)

        else:  # stripes
            # Vertical or horizontal stripes
            stripe_width = np.random.randint(2, 10)
            for x in range(64):
                color = 255 if (x // stripe_width) % 2 == 0 else 0
                img[:, x] = color

        # Save
        pil_img = Image.fromarray(img)
        pil_img.save(os.path.join(output_dir, f'synthetic_{i:04d}.png'))

    print(f"Created {count} synthetic images in {output_dir}")


def verify_dataset():
    """Kiểm tra dataset đã đủ chưa"""
    print("\n" + "=" * 60)
    print("DATASET VERIFICATION")
    print("=" * 60)

    faces_dir = 'data/faces'
    non_faces_dir = 'data/non_faces'

    # Count files
    if os.path.exists(faces_dir):
        faces_count = len([f for f in os.listdir(faces_dir)
                           if f.endswith(('.jpg', '.jpeg', '.png'))])
    else:
        faces_count = 0

    if os.path.exists(non_faces_dir):
        non_faces_count = len([f for f in os.listdir(non_faces_dir)
                               if f.endswith(('.jpg', '.jpeg', '.png'))])
    else:
        non_faces_count = 0

    print(f"\nFace images: {faces_count}")
    print(f"Non-face images: {non_faces_count}")

    min_required = 50

    if faces_count >= min_required and non_faces_count >= min_required:
        print("\n✓ Dataset is ready for training!")
        print(f"  Recommended: 100+ images each")
        print(f"  Current: {faces_count} faces, {non_faces_count} non-faces")
    else:
        print("\n✗ Dataset is NOT ready!")
        print(f"  Minimum required: {min_required} images each")
        print(f"  Missing: {max(0, min_required - faces_count)} faces, "
              f"{max(0, min_required - non_faces_count)} non-faces")


if __name__ == "__main__":
    create_directories()

    download_sample_dataset()

    create_synthetic = input("\nCreate synthetic non-face images? (y/n): ")
    if create_synthetic.lower() == 'y':
        count = int(input("How many? (default 100): ") or "100")
        create_synthetic_non_faces(count=count)

    verify_dataset()