import numpy as np
from PIL import Image, ImageDraw
import os
from hog_extractor import HOGFeatureExtractor
from svm_classifier import SimpleSVM
from utils import sliding_window, image_pyramid, non_max_suppression


class FaceDetector:


    def __init__(self, model_path='face_detector.npz',
                 hog_params_path='hog_params.npz',
                 norm_params_path='normalization_params.npz'):

        print("Loading Face Detector...")

        self.svm = SimpleSVM()
        self.svm.load_model(model_path)

        hog_params = np.load(hog_params_path)
        self.hog = HOGFeatureExtractor(
            cell_size=int(hog_params['cell_size']),
            block_size=int(hog_params['block_size']),
            bins=int(hog_params['bins'])
        )

        norm_params = np.load(norm_params_path)
        self.mean = norm_params['mean']
        self.std = norm_params['std']

        print("Face Detector loaded successfully!")

    def normalize_features(self, features):
        return (features - self.mean) / self.std

    def detect_single_scale(self, image, window_size=(64, 64),
                            step_size=16, threshold=0.5):
        detections = []

        for (x, y, window) in sliding_window(image, window_size, step_size):
            features = self.hog.extract_features(window)
            features = self.normalize_features(features)

            score = self.svm.decision_function(features.reshape(1, -1))[0]

            if score > threshold:
                detections.append((x, y, window_size[0], window_size[1], score))

        return detections

    def detect_multi_scale(self, image, scale=1.2, min_size=(64, 64),
                           step_size=16, threshold=0.5):

        all_detections = []

        print("Detecting faces at multiple scales...")

        for level, (scaled_img, scale_factor) in enumerate(
                image_pyramid(image, scale, min_size)
        ):
            print(f"Scale {level}: {scaled_img.shape}")

            detections = self.detect_single_scale(
                scaled_img,
                min_size,
                step_size,
                threshold
            )

            for (x, y, w, h, score) in detections:
                x_original = int(x * (scale ** level))
                y_original = int(y * (scale ** level))
                w_original = int(w * (scale ** level))
                h_original = int(h * (scale ** level))

                all_detections.append((
                    x_original, y_original,
                    w_original, h_original,
                    score
                ))

        print(f"Found {len(all_detections)} raw detections")

        return all_detections

    def detect(self, image_path, output_path=None,
               threshold=0.5, nms_threshold=0.3):

        print(f"Detecting faces in: {image_path}")

        img_color = Image.open(image_path)
        img_gray = np.array(img_color.convert('L'))

        print(f"Image size: {img_gray.shape}")

        detections = self.detect_multi_scale(
            img_gray,
            scale=1.2,
            min_size=(64, 64),
            step_size=16,
            threshold=threshold
        )

        if len(detections) == 0:
            print("No faces detected!")
            return []

        boxes = [(x, y, w, h) for x, y, w, h, _ in detections]
        scores = [score for _, _, _, _, score in detections]

        filtered_boxes = non_max_suppression(boxes, scores, nms_threshold)

        print(f"After NMS: {len(filtered_boxes)} faces detected")

        if output_path:
            draw = ImageDraw.Draw(img_color)

            for (x, y, w, h) in filtered_boxes:
                draw.rectangle(
                    [(x, y), (x + w, y + h)],
                    outline='red',
                    width=3
                )

                draw.text((x, y - 10), "Face", fill='red')

            img_color.save(output_path)
            print(f"Result saved to: {output_path}")

        return filtered_boxes


def main():

    if not os.path.exists('face_detector.npz'):
        print("ERROR: Model not found!")
        print("Please run train.py first to train the model.")
        return

    detector = FaceDetector()

    test_image = "test_images/test1.jpg"

    if not os.path.exists(test_image):
        print(f"ERROR: Test image {test_image} not found!")
        print("Please add test images to test_images/ directory")
        return

    output_path = "result.jpg"
    boxes = detector.detect(
        test_image,
        output_path,
        threshold=0.5,
        nms_threshold=0.3
    )

    print(f"\n{'=' * 60}")
    print(f"DETECTION COMPLETED!")
    print(f"Found {len(boxes)} face(s)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()