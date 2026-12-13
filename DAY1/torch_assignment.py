#
# '''
# Hello, this is a basic PyTorch script.
# Each model has 1 input, and learns to extract formula for converting celsius to fahrenheit.
# z = w.x + b
# # where w is the weight, x is the input, and b is the bias.
# F = 3 * C + 100
# '''
#
# import torch
# import torch.nn as nn
#
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print("Using device:", device)
#
# # print torch version
# print(torch.__version__)
#
# # create a celsius tensor
# celsius = torch.tensor(
#     [[-20.0], [-10.0], [0.0], [10.0], [20.0], [25.0], [30.0], [37.0], [100.0]],
#                 dtype=torch.float32,
#                 device=device
#                 )
#
# fahrenheit = torch.tensor(
#     [[40.0], [70.0], [100.0], [130.0], [160.0], [175.0], [190.0], [211.0], [400.0]],
#     dtype=torch.float32,
#     device=device
# )
#
# # 1 input feature -> 1 output value (learns weight w and bias b)
# model = nn.Linear(in_features=1, out_features=1)
# model.to(device)
#
# loss_fn = nn.MSELoss() # Mean Squared Error loss for regression tasks
# optimizer = torch.optim.SGD(model.parameters(), lr=0.0001) # Stochastic Gradient Descent optimizer
#
# # Train the model
# for epoch in range(1, 50000):  # number of training iterations
#     optimizer.zero_grad() # 1. Clearing previous gradients
#     # Forward pass: compute predicted y by passing x to the model
#     predictions = model(celsius) # 2. forward pass
#
#     # Compute and print loss
#     loss = loss_fn(predictions, fahrenheit) # 3. compute loss (MSE)
#
#     loss.backward() # 4. backpropogation (compute gradients)
#     optimizer.step() # 5. update weights and bias
#
#     if epoch % 1000 == 0:
#         print(f"Epoch {epoch:4d} | Loss: {loss.item():.6f}")
#
# # Inspect learned parameters
# learned_w = model.weight.item()
# learned_b = model.bias.item()
# print(f"\nLearned equation: F = {learned_w:.4f} * C + {learned_b:.4f}")
#
# # Test on an unseen value (40°C should be 220.0°F)
# model.eval()
# # torch.no_grad() context is used to disable gradient calculation for inference, which reduces memory usage and speeds up computations.
# with torch.no_grad():
#     test_celsius = torch.tensor([[40.0]], dtype=torch.float32, device=device)
#     test_fahrenheit = model(test_celsius)
#     print(f"Predicted Fahrenheit for 40°C: {test_fahrenheit.item():.2f}")


# Practical 1: Celsius to Fahrenheit using PyTorch
# Objective: Train a single neuron to learn F = 1.8C + 32

import torch
import torch.nn as nn

# Select GPU if CUDA is available, otherwise use CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)
print("PyTorch version:", torch.__version__)

# Set random seed for reproducible results
torch.manual_seed(42)


# 1. Prepare the training data

# Input tensor: 9 samples, 1 feature per sample
# float32 is the standard floating-point type for model training
celsius = torch.tensor(
    [[-20.0], [-10.0], [0.0], [10.0], [20.0],
     [25.0], [30.0], [37.0], [100.0]],
    dtype=torch.float32,
    device=device
)

# Target tensor: actual Fahrenheit values
fahrenheit = torch.tensor(
    [[-4.0], [14.0], [32.0], [50.0], [68.0],
     [77.0], [86.0], [98.6], [212.0]],
    dtype=torch.float32,
    device=device
)

# Both tensors have shape (9, 1)
print("Input shape:", celsius.shape)
print("Target shape:", fahrenheit.shape)


# 2. Build the neural network

# nn.Linear implements the equation: y = wx + b
# in_features=1: one input feature (Celsius)
# out_features=1: one output value (Fahrenheit)
# Weight and bias are initialized randomly by PyTorch
model = nn.Linear(in_features=1, out_features=1)

# Move the model to the same device as the training data
model.to(device)

print("Model:", model)
print("Initial weight:", model.weight.item())
print("Initial bias:", model.bias.item())


# 3. Define the loss function

# Mean Squared Error measures the prediction error
# MSE = mean((predicted - actual)^2)
# Used because this is a regression problem
loss_fn = nn.MSELoss()


# 4. Define the optimizer

# SGD updates weights and biases using calculated gradients
# model.parameters() provides the trainable parameters
# lr controls the size of each parameter update
# New weight = Old weight - Learning rate * Gradient
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.0001
)


# 5. Train the model

epochs = 50000

# Set the model to training mode
model.train()

for epoch in range(epochs):

    # Clear gradients from the previous iteration
    # PyTorch accumulates gradients by default
    optimizer.zero_grad()

    # Forward propagation: calculate predictions using y = wx + b
    predictions = model(celsius)

    # Calculate the error between predictions and actual values
    loss = loss_fn(predictions, fahrenheit)

    # Backward propagation: calculate gradients of loss
    # with respect to weight and bias using the chain rule
    loss.backward()

    # Update weight and bias using the calculated gradients
    optimizer.step()

    # Display training progress after every 1000 epochs
    # .item() converts a scalar tensor into a Python number
    if (epoch + 1) % 1000 == 0:
        print(f"Epoch: {epoch + 1} | Loss: {loss.item():.6f}")


# 6. Inspect the learned parameters

# Extract the learned weight and bias from the model
learned_w = model.weight.item()
learned_b = model.bias.item()

# Expected weight: approximately 1.8
# Expected bias: approximately 32
print("\nLearned weight:", learned_w)
print("Learned bias:", learned_b)

print(f"Learned equation: F = {learned_w:.4f}C + {learned_b:.4f}")


# 7. Evaluate the model

# Switch the model to evaluation mode
model.eval()

# Disable gradient calculation because we are not training
with torch.no_grad():

    # Generate predictions for the training dataset
    predictions = model(celsius)

    # Calculate the final mean squared error
    final_loss = loss_fn(predictions, fahrenheit)

    print("\nFinal MSE:", final_loss.item())


# 8. Predict an unseen value

with torch.no_grad():

    # Create a new input tensor with shape (1, 1)
    test_celsius = torch.tensor(
        [[40.0]],
        dtype=torch.float32,
        device=device
    )

    # Pass the new input through the trained model
    test_fahrenheit = model(test_celsius)

    # Expected prediction: approximately 104°F
    print(f"40°C = {test_fahrenheit.item():.2f}°F")