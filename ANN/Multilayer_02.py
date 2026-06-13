"""
o
    o   o
o           o
    o   o
o
"""

import random
import math
import numpy as np

def neural_network():
    
    input_layer = [random.random() for _ in range(3)]
    hidden_1 = [[random.random() for _ in range(3)], [random.random() for _ in range(3)]]
    bias_1 = [random.random() for _ in range(2)]

    hidden_layer_1 = np.dot(input_layer, np.array(hidden_1).T) + bias_1
    
    hidden_2 = [[random.random() for _ in range(2)], [random.random() for _ in range(2)]]
    bias_2 = [random.random() for _ in range(2)]

    hidden_layer_2 = np.dot(hidden_layer_1, hidden_2) + bias_2

    weights = [random.random() for _ in range(2)]
    bias_3 = random.random()

    output = np.dot(hidden_layer_2, np.array(weights).T) + bias_3
    print(output)

    answer = 1 / (1 + math.exp(-output))
    print(answer)


neural_network()