import numpy as np
import math


class HOGFeatureExtractor:
    """
    Trích xuất HOG (Histogram of Oriented Gradients) features từ ảnh
    """

    def __init__(self, cell_size=8, block_size=2, bins=9):
        """
        Args:
            cell_size: Kích thước mỗi cell (pixel)
            block_size: Số cell trong mỗi block
            bins: Số bins trong histogram (số hướng gradient)
        """
        self.cell_size = cell_size
        self.block_size = block_size
        self.bins = bins
        self.bin_width = 180 / bins  # Mỗi bin rộng bao nhiêu độ

    def compute_gradient(self, image):
        """Tính gradient bằng NumPy - nhanh hơn 20-50 lần"""
        image = image.astype(np.float32)  # Chuyển sang float để tính toán

        gradient_x = np.zeros_like(image)
        gradient_y = np.zeros_like(image)

        # Gradient x: so sánh pixel bên phải và trái (vectorized)
        gradient_x[:, 1:-1] = image[:, 2:] - image[:, :-2]

        # Gradient y: so sánh pixel dưới và trên (vectorized)
        gradient_y[1:-1, :] = image[2:, :] - image[:-2, :]

        return gradient_x, gradient_y

    def compute_magnitude_and_direction(self, gradient_x, gradient_y):
        """Tính magnitude và direction bằng NumPy - nhanh hơn 30-50 lần"""
        # Magnitude = sqrt(gx^2 + gy^2) - vectorized
        magnitude = np.sqrt(gradient_x ** 2 + gradient_y ** 2)

        # Direction = arctan2(gy, gx) chuyển sang độ - vectorized
        direction = np.degrees(np.arctan2(gradient_y, gradient_x))

        # Chuyển về 0-180 độ (unsigned gradients)
        direction[direction < 0] += 180

        return magnitude, direction

    def create_cell_histogram(self, magnitude, direction, cell_i, cell_j):
        """Tạo histogram cho một cell - vectorized version"""
        histogram = np.zeros(self.bins)

        # Lấy vùng của cell (array slicing - rất nhanh)
        start_i = cell_i * self.cell_size
        end_i = start_i + self.cell_size
        start_j = cell_j * self.cell_size
        end_j = start_j + self.cell_size

        cell_mag = magnitude[start_i:end_i, start_j:end_j]
        cell_dir = direction[start_i:end_i, start_j:end_j]

        # Tính bin index.html cho toàn bộ cell (vectorized)
        bin_idx = cell_dir / self.bin_width
        bin_low = np.floor(bin_idx).astype(int) % self.bins
        bin_high = (bin_low + 1) % self.bins

        # Tính weights (vectorized)
        weight_high = bin_idx - np.floor(bin_idx)
        weight_low = 1 - weight_high

        # Vote vào histogram bằng masking (nhanh hơn loop)
        for b in range(self.bins):
            mask_low = (bin_low == b)
            mask_high = (bin_high == b)
            histogram[b] += np.sum(cell_mag * weight_low * mask_low)
            histogram[b] += np.sum(cell_mag * weight_high * mask_high)

        return histogram

    def normalize_block(self, block_histograms):
        """
        Chuẩn hóa block để bất biến với ánh sáng

        L2 normalization: chia mỗi giá trị cho norm của vector
        Giúp giảm ảnh hưởng của độ sáng tối
        """
        # Nối tất cả histogram trong block thành 1 vector
        vector = np.concatenate(block_histograms)

        # Tính L2 norm
        norm = np.sqrt(np.sum(vector ** 2) + 1e-6)  # +epsilon tránh chia 0

        # Chuẩn hóa
        normalized = vector / norm

        return normalized

    def extract_features(self, image):

        height, width = image.shape

        print("Computing gradients...")
        gradient_x, gradient_y = self.compute_gradient(image)
        magnitude, direction = self.compute_magnitude_and_direction(
            gradient_x, gradient_y
        )

        cells_per_row = height // self.cell_size
        cells_per_col = width // self.cell_size

        print(f"Creating histograms for {cells_per_row}x{cells_per_col} cells...")
        cell_histograms = []

        for i in range(cells_per_row):
            row_histograms = []
            for j in range(cells_per_col):
                hist = self.create_cell_histogram(magnitude, direction, i, j)
                row_histograms.append(hist)
            cell_histograms.append(row_histograms)

        print("Normalizing blocks...")
        features = []

        blocks_per_row = cells_per_row - self.block_size + 1
        blocks_per_col = cells_per_col - self.block_size + 1

        for i in range(blocks_per_row):
            for j in range(blocks_per_col):
                block_hists = []
                for bi in range(self.block_size):
                    for bj in range(self.block_size):
                        block_hists.append(
                            cell_histograms[i + bi][j + bj]
                        )

                normalized = self.normalize_block(block_hists)
                features.append(normalized)

        final_features = np.concatenate(features)

        print(f"Feature vector size: {len(final_features)}")
        return final_features


if __name__ == "__main__":
    test_image = np.random.randint(0, 255, (64, 64)).astype(np.uint8)

    hog = HOGFeatureExtractor(cell_size=8, block_size=2, bins=9)

    features = hog.extract_features(test_image)

    print(f"\nExtracted {len(features)} HOG features!")