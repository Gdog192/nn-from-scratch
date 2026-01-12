# Building a Neural Network from Scratch
# File: neural_network_scratch.py

import numpy as np
import matplotlib.pyplot as plt

class NeuralNetwork:
    """
    A simple feedforward neural network with one hidden layer
    Built from scratch using only NumPy
    """
    
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.1):
        self.lr = learning_rate
        
        # Initialize weights with small random values
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))
        
        self.losses = []
    
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
    
    def sigmoid_derivative(self, z):
        s = self.sigmoid(z)
        return s * (1 - s)
    
    def relu(self, z):
        return np.maximum(0, z)
    
    def relu_derivative(self, z):
        return (z > 0).astype(float)
    
    def forward(self, X):
        # Hidden layer
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self.relu(self.Z1)
        
        # Output layer
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.sigmoid(self.Z2)
        
        return self.A2
    
    def backward(self, X, y):
        m = X.shape[0]
        
        dZ2 = self.A2 - y
        dW2 = (1 / m) * np.dot(self.A1.T, dZ2)
        db2 = (1 / m) * np.sum(dZ2, axis=0, keepdims=True)
        
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self.relu_derivative(self.Z1)
        dW1 = (1 / m) * np.dot(X.T, dZ1)
        db1 = (1 / m) * np.sum(dZ1, axis=0, keepdims=True)
        
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
    
    def compute_loss(self, y_true, y_pred):
        m = y_true.shape[0]
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        loss = -(1 / m) * np.sum(
            y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)
        )
        return loss
    
    def train(self, X, y, epochs=1000, verbose=True):
        for epoch in range(epochs):
            y_pred = self.forward(X)
            loss = self.compute_loss(y, y_pred)
            self.losses.append(loss)
            
            self.backward(X, y)
            
            if verbose and epoch % 100 == 0:
                accuracy = self.evaluate(X, y)
                print(f"Epoch {epoch}/{epochs} - Loss: {loss:.4f} - Accuracy: {accuracy:.4f}")
    
    def predict(self, X):
        return (self.forward(X) > 0.5).astype(int)
    
    def evaluate(self, X, y):
        predictions = self.predict(X)
        accuracy = np.mean(predictions == y)
        return accuracy

# ========== EXAMPLE: XOR PROBLEM ==========
def xor_example():
    print("=" * 60)
    print("NEURAL NETWORK - XOR PROBLEM")
    print("=" * 60)
    
    X = np.array([[0, 0],
                  [0, 1],
                  [1, 0],
                  [1, 1]])
    
    y = np.array([[0],
                  [1],
                  [1],
                  [0]])
    
    nn = NeuralNetwork(input_size=2, hidden_size=4, output_size=1, learning_rate=0.5)
    nn.train(X, y, epochs=1000, verbose=True)
    
    print("\n" + "=" * 60)
    print("PREDICTIONS:")
    print("=" * 60)
    predictions = nn.predict(X)
    for i in range(len(X)):
        print(f"Input: {X[i]} -> Predicted: {predictions[i][0]}, Actual: {y[i][0]}")
    
    plt.figure(figsize=(10, 5))
    plt.plot(nn.losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Over Time')
    plt.grid(True)
    plt.savefig('plots/nn_training_loss.png', dpi=150)
    print("\n✓ Training loss plot saved to 'nn_training_loss.png'")
    plt.show()

# ========== EXAMPLE: BINARY CLASSIFICATION ==========
def binary_classification_example():
    """Demonstrate neural network on binary classification"""
    print("\n" + "=" * 60)
    print("NEURAL NETWORK - BINARY CLASSIFICATION")
    print("=" * 60)

    # Generate sample data
    np.random.seed(42)
    n_samples = 200

    # Class 0
    X_class0 = np.random.randn(n_samples // 2, 2) + np.array([2, 2])
    y_class0 = np.zeros((n_samples // 2, 1))

    # Class 1
    X_class1 = np.random.randn(n_samples // 2, 2) + np.array([5, 5])
    y_class1 = np.ones((n_samples // 2, 1))

    # Combine
    X = np.vstack([X_class0, X_class1])
    y = np.vstack([y_class0, y_class1])

    # Shuffle
    shuffle_idx = np.random.permutation(n_samples)
    X = X[shuffle_idx]
    y = y[shuffle_idx]

    # Train network
    nn = NeuralNetwork(input_size=2, hidden_size=16, output_size=1, learning_rate=0.05)
    nn.train(X, y, epochs=1500, verbose=True)

    # Evaluate
    accuracy = nn.evaluate(X, y)
    print(f"\nFinal Accuracy: {accuracy:.4f}")

    # Visualize
    plt.figure(figsize=(10, 5))

    # Plot 1: Data points
    plt.subplot(1, 2, 1)
    plt.scatter(X[y.flatten() == 0, 0], X[y.flatten() == 0, 1],
                c='blue', label='Class 0', alpha=0.6)
    plt.scatter(X[y.flatten() == 1, 0], X[y.flatten() == 1, 1],
                c='red', label='Class 1', alpha=0.6)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('Data Distribution')
    plt.legend()
    plt.grid(True)

    # Plot 2: Training loss
    plt.subplot(1, 2, 2)
    plt.plot(nn.losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('plots/nn_classification_results.png', dpi=150)
    print("\n✓ Results saved to 'nn_classification_results.png'")
    plt.show()

if __name__ == "__main__":
    xor_example()
    binary_classification_example()
