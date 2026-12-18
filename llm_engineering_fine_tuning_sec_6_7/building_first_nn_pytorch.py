"""
What we're building ?
- we will build a neural network that predicts the category
of a flower using the Iris dataset.

1. Input: 4 flower features.
2. Hidden layer: 16 neurons.
3. Output: 3 flower categories.

task: multi-class classification.
"""

import torch 
import torch.nn as nn 
import torch.optim as optim

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# load dataset
X, y = load_iris(return_X_y=True)

# split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# feature scaling
scaler = StandardScaler()

# Convert into PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

# define neural network
class NeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.network == nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 3)
        )

    def forward(self, x):
        return self.network(x)


# initialization
model = NeuralNetwork()

# define loss and optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.prarameters(), lr = 0.001)

# 8. Train model
for epoch in range(100):

    predictions = model(X_train)

    loss = loss_fn(predictions, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# 9. Evaluate model
model.eval()

with torch.no_grad():
    predictions = model(X_test).argmax(dim=1)

accuracy = (predictions == y_test).float().mean()

print("Test Accuracy:", accuracy.item())