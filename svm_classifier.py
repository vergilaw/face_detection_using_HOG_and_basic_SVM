import numpy as np


class SimpleSVM:
    """
    SVM (Support Vector Machine) đơn giản với Linear Kernel
    SVM tìm một đường thẳng (hyperplane) tốt nhất để phân tách
    hai lớp (khuôn mặt vs không phải khuôn mặt)
    """

    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iterations=1000):
        """
        Args:
            learning_rate: Tốc độ học (bước nhảy mỗi iteration)
            lambda_param: Regularization parameter (tránh overfitting)
            n_iterations: Số vòng lặp training
        """
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iterations
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        """
        Training SVM với dữ liệu

        Args:
            X: Ma trận features (n_samples x n_features)
            y: Nhãn (-1 hoặc 1) cho mỗi sample

        SVM tối ưu hóa: minimize ||w||^2 + C * sum(max(0, 1 - y*(w*x + b)))
        Sử dụng Gradient Descent để tìm w và b tối ưu
        """
        n_samples, n_features = X.shape

        y_ = np.where(y <= 0, -1, 1)

        self.weights = np.zeros(n_features)
        self.bias = 0

        print(f"\nTraining SVM for {self.n_iters} iterations...")

        for iteration in range(self.n_iters):
            total_loss = 0

            for idx, x_i in enumerate(X):
                condition = y_[idx] * (np.dot(x_i, self.weights) + self.bias) >= 1

                if condition:
                    self.weights -= self.lr * (2 * self.lambda_param * self.weights)
                else:

                    self.weights -= self.lr * (
                            2 * self.lambda_param * self.weights - np.dot(x_i, y_[idx])
                    )
                    self.bias -= self.lr * y_[idx]
                    total_loss += 1

            if (iteration + 1) % 100 == 0:
                print(f"Iteration {iteration + 1}/{self.n_iters}, "
                      f"Misclassifications: {total_loss}/{n_samples}")

        print("Training completed!")

    def predict(self, X):

        linear_output = np.dot(X, self.weights) + self.bias

        return np.sign(linear_output)

    def decision_function(self, X):

        return np.dot(X, self.weights) + self.bias

    def save_model(self, filepath):
        np.savez(filepath, weights=self.weights, bias=self.bias)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath):

        data = np.load(filepath)
        self.weights = data['weights']
        self.bias = data['bias']
        print(f"Model loaded from {filepath}")


if __name__ == "__main__":
    np.random.seed(42)

    X1 = np.random.randn(50, 2) + np.array([2, 2])
    y1 = np.ones(50)

    X2 = np.random.randn(50, 2) + np.array([-2, -2])
    y2 = -np.ones(50)

    X = np.vstack([X1, X2])
    y = np.hstack([y1, y2])

    indices = np.random.permutation(len(X))
    X, y = X[indices], y[indices]

    svm = SimpleSVM(learning_rate=0.001, lambda_param=0.01, n_iterations=1000)
    svm.fit(X, y)

    predictions = svm.predict(X)
    accuracy = np.mean(predictions == y)
    print(f"\nAccuracy: {accuracy * 100:.2f}%")