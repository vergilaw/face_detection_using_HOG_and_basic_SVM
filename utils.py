import os
import numpy as np
from PIL import Image


def load_image_grayscale(image_path, target_size=(64, 64)):

    try:
        img = Image.open(image_path).convert('L')  # Convert to grayscale
        img = img.resize(target_size)
        return np.array(img)
    except Exception as e:
        print(f"Error loading {image_path}: {e}")
        return None


def load_dataset(positive_dir, negative_dir, target_size=(64, 64), max_samples=None):

    images = []
    labels = []

    print("Loading positive samples (faces)...")
    positive_files = [f for f in os.listdir(positive_dir)
                      if f.endswith(('.jpg', '.jpeg', '.png'))]

    if max_samples:
        positive_files = positive_files[:max_samples]

    for filename in positive_files:
        img = load_image_grayscale(
            os.path.join(positive_dir, filename),
            target_size
        )
        if img is not None:
            images.append(img)
            labels.append(1)

    print(f"Loaded {len([l for l in labels if l == 1])} positive samples")

    print("Loading negative samples (non-faces)...")
    negative_files = [f for f in os.listdir(negative_dir)
                      if f.endswith(('.jpg', '.jpeg', '.png'))]

    if max_samples:
        negative_files = negative_files[:max_samples]

    for filename in negative_files:
        img = load_image_grayscale(
            os.path.join(negative_dir, filename),
            target_size
        )
        if img is not None:
            images.append(img)
            labels.append(-1)

    print(f"Loaded {len([l for l in labels if l == -1])} negative samples")

    return np.array(images), np.array(labels)


def sliding_window(image, window_size=(64, 64), step_size=16):

    height, width = image.shape
    win_h, win_w = window_size

    for y in range(0, height - win_h + 1, step_size):
        for x in range(0, width - win_w + 1, step_size):
            window = image[y:y + win_h, x:x + win_w]
            yield (x, y, window)


def image_pyramid(image, scale=1.2, min_size=(64, 64)):

    yield image, 1.0

    while True:
        height, width = image.shape
        new_width = int(width / scale)
        new_height = int(height / scale)

        if new_width < min_size[0] or new_height < min_size[1]:
            break

        pil_img = Image.fromarray(image)
        pil_img = pil_img.resize((new_width, new_height))
        image = np.array(pil_img)

        yield image, scale ** len(list(image_pyramid(image, scale, min_size)))


def non_max_suppression(boxes, scores, threshold=0.3):

    if len(boxes) == 0:
        return []

    boxes = np.array(boxes)
    scores = np.array(scores)

    indices = np.argsort(scores)[::-1]

    keep = []

    while len(indices) > 0:
        current = indices[0]
        keep.append(current)

        if len(indices) == 1:
            break

        current_box = boxes[current]
        other_boxes = boxes[indices[1:]]

        x1 = np.maximum(current_box[0], other_boxes[:, 0])
        y1 = np.maximum(current_box[1], other_boxes[:, 1])
        x2 = np.minimum(current_box[0] + current_box[2],
                        other_boxes[:, 0] + other_boxes[:, 2])
        y2 = np.minimum(current_box[1] + current_box[3],
                        other_boxes[:, 1] + other_boxes[:, 3])

        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

        area_current = current_box[2] * current_box[3]
        area_others = other_boxes[:, 2] * other_boxes[:, 3]
        union = area_current + area_others - intersection

        iou = intersection / (union + 1e-6)

        indices = indices[1:][iou < threshold]

    return boxes[keep].tolist()