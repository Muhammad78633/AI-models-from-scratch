"""
o           o

o       o   o
    o
o       o   o   o   o
    o
o       o   o

o           o


Simple Neural Network Forward Propagation Demo

Architecture:
5 Input Neurons
↓
2 Hidden Neurons
↓
3 Hidden Neurons
↓
5 Hidden Neurons
↓
1 Hidden Neuron
↓
1 Output Neuron

Weights and biases are initialized randomly.
This project demonstrates forward propagation using NumPy.
"""

import math
import random
import numpy as np

def neuralnetwork():

    # Input layer with 5 randomly generated features
    input_layer = [random.random() for _ in range(5)]

    # First hidden layer weights (2 neurons, 5 inputs each)
    hidden_1 = [[random.random() for _ in range(5)],
                [random.random() for _ in range(5)]]
    bias_1 = [random.random() for _ in range(2)]

    # Forward propagation: Input -> Hidden Layer 1
    hidden_layer_1 = np.dot(input_layer, np.array(hidden_1).T) + bias_1

    # Second hidden layer weights (3 neurons, 2 inputs each)
    hidden_2 = [[random.random() for _ in range(2)],
                [random.random() for _ in range(2)],
                [random.random() for _ in range(2)]]
    bias_2 = [random.random() for _ in range(3)]

    # Forward propagation: Hidden Layer 1 -> Hidden Layer 2
    hidden_layer_2 = np.dot(hidden_layer_1, np.array(hidden_2).T) + bias_2

    # Third hidden layer weights (5 neurons, 3 inputs each)
    hidden_3 = [[random.random() for _ in range(3)],
                [random.random() for _ in range(3)],
                [random.random() for _ in range(3)],
                [random.random() for _ in range(3)],
                [random.random() for _ in range(3)]]
    bias_3 = [random.random() for _ in range(5)]

    # Forward propagation: Hidden Layer 2 -> Hidden Layer 3
    hidden_layer_3 = np.dot(hidden_layer_2, np.array(hidden_3).T) + bias_3

    # Fourth hidden layer (single neuron)
    hidden_4 = [random.random() for _ in range(5)]
    bias_4 = random.random()

    # Forward propagation: Hidden Layer 3 -> Hidden Layer 4
    hidden_layer_4 = np.dot(hidden_layer_3, np.array(hidden_4).T) + bias_4

    # Output neuron weight and bias
    hidden_5 = random.random()
    bias_5 = random.random()

    # Calculate raw output value
    output = np.dot(hidden_layer_4, hidden_5) + bias_5

    # Apply Sigmoid activation function
    finalAnswer = 1 / (1 + math.exp(-output))

    # Display final prediction
    print(finalAnswer)

# Run the neural network
neuralnetwork()