# Neural Network from Scratch

A simple feedforward neural network implemented from scratch using only NumPy, designed to solve the XOR problem and demonstrate binary classification.

## Overview

This project implements a basic neural network with one hidden layer, built entirely from scratch using NumPy. It demonstrates core machine learning concepts including:

- Forward propagation
- Backpropagation
- Gradient descent
- Loss computation (binary cross-entropy)
- Activation functions (ReLU and Sigmoid)

## Key Concepts

- **Neural Network Architecture**: Input layer → Hidden layer (ReLU activation) → Output layer (Sigmoid activation)
- **Forward Pass**: Computes predictions through weighted connections and activation functions
- **Backward Pass**: Computes gradients using backpropagation to update weights
- **Loss Function**: Binary cross-entropy loss for binary classification
- **Training**: Gradient descent optimization over multiple epochs

## Requirements

- Python 3.8+
- NumPy
- Matplotlib

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the main script to see the neural network solve the XOR problem and perform binary classification:

```bash
python src/neural_network_scratch.py
```

### Expected Output

The script will:
1. Train a neural network on the XOR problem (4 input patterns)
2. Print training progress (loss and accuracy every 100 epochs)
3. Display final predictions for all XOR inputs
4. Save a training loss plot to `plots/nn_training_loss.png`
5. Train a second model on a binary classification task
6. Save classification results plot to `plots/nn_classification_results.png`

### XOR Problem Results

The network should achieve 100% accuracy on the XOR problem, demonstrating that a single-layer perceptron cannot solve XOR, but a multi-layer network can.

### Binary Classification Results

The network will train on a 2D dataset with two classes and typically achieve >95% accuracy, with visualization showing the decision boundary.

## Project Structure

```
nn-from-scratch/
├── src/
│   └── neural_network_scratch.py    # Main implementation
├── plots/
│   ├── nn_training_loss.png         # Training loss curve
│   └── nn_classification_results.png # Classification visualization
├── README.md
└── requirements.txt
```

## What You'll Learn

- How neural networks process data through layers
- The mathematics behind forward and backward propagation
- How activation functions introduce non-linearity
- Why multi-layer networks are necessary for non-linearly separable problems like XOR
- How gradient descent optimizes network weights

## Implementation Details

- **Hidden Layer**: Uses ReLU activation for non-linearity
- **Output Layer**: Uses Sigmoid activation for binary classification (outputs between 0 and 1)
- **Loss Function**: Binary cross-entropy
- **Optimization**: Gradient descent with configurable learning rate
- **Initialization**: Small random weights (Xavier-like initialization)
