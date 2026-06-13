"""
o
    o
o       o
    o
o
"""

import random
import math
import numpy as np

def function():
    
    x = [random.random() for _ in range(3)]
    h = [ [random.random() for _ in range(3)], [random.random() for _ in range(3)] ]
    b = [random.random() for _ in range(2)]

    hidden_values = np.dot(x, np.array(h).T)
    hidden_layer = hidden_values + b

    w = [random.random() for _ in range(2)]
    b1 = random.random()

    output = np.dot(hidden_layer, np.array(w).T) + b1
    
    output = 1 / (1 + math.exp(-output))
    print(output)

function()