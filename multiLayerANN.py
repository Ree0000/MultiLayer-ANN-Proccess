import math
import random

# Fungsi aktivasi (Sigmoid)
def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def sigmoid_derivative(output):
    return output * (1 - output)

# Data XOR
data = [
    (0, 0, 0),
    (0, 1, 1),
    (1, 0, 1),
    (1, 1, 0)
]

# Init bobot & bias
w_input_hidden = [
    [random.random(), random.random()],
    [random.random(), random.random()]
]

w_hidden_output = [random.random(), random.random()]

bias_hidden = [random.random(), random.random()]
bias_output = random.random()

learning_rate = 0.5

# Fungsi Pelatihan
for epoch in range(5000):

    for x1, x2, target in data:

        # Forward Propagation
        hidden = []
        for i in range(2):
            z = (
                x1 * w_input_hidden[0][i] +
                x2 * w_input_hidden[1][i] +
                bias_hidden[i]
            )
            hidden.append(sigmoid(z))

        z_out = (
            hidden[0] * w_hidden_output[0] +
            hidden[1] * w_hidden_output[1] +
            bias_output
        )
        output = sigmoid(z_out)

        # Hitung Error
        error = target - output

        # Backpropagation
        d_output = error * sigmoid_derivative(output)

        d_hidden = []
        for i in range(2):
            d = d_output * w_hidden_output[i] * sigmoid_derivative(hidden[i])
            d_hidden.append(d)

        # Update Bobot & Bias
        for i in range(2):
            w_hidden_output[i] += learning_rate * d_output * hidden[i]
        bias_output += learning_rate * d_output

        w_input_hidden[0][0] += learning_rate * d_hidden[0] * x1
        w_input_hidden[1][0] += learning_rate * d_hidden[0] * x2
        w_input_hidden[0][1] += learning_rate * d_hidden[1] * x1
        w_input_hidden[1][1] += learning_rate * d_hidden[1] * x2

        bias_hidden[0] += learning_rate * d_hidden[0]
        bias_hidden[1] += learning_rate * d_hidden[1]

# TEST Hasil
print("Hasil setelah training:")
for x1, x2, _ in data:
    hidden = []
    for i in range(2):
        z = (
            x1 * w_input_hidden[0][i] +
            x2 * w_input_hidden[1][i] +
            bias_hidden[i]
        )
        hidden.append(sigmoid(z))

    z_out = (
        hidden[0] * w_hidden_output[0] +
        hidden[1] * w_hidden_output[1] +
        bias_output
    )
    output = sigmoid(z_out)

    print(f"{x1} XOR {x2} ≈ {round(output, 3)}")

