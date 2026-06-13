import random
import math

def perceptron():
    
    x = [random.random() for _ in range(3)]
    w = [random.random() for _ in range(3)]
    b = random.random()
    output = 0

    for i in range(3):
        output += x[i] * w[i]
    
    output += b

    answer = 1 / (1 + math.exp(-output))
    print(answer)

perceptron()