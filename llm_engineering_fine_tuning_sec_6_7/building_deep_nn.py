"""
LLM fine-tuning often falls short on high-frequency numerical/tabular signals, strict physical/statistical constraints, or massive dense feature interactions where autoregressive token prediction is inefficient. In those cases, build a dedicated deep neural network (MLP, ResNet-like tabular net, or temporal network) with proper normalization, loss functions, and regularization.

Attributes / Fields: input_dim, hidden_dims, dropout_p, optimizer, criterion, device.

Methods: fit(), evaluate(), predict(), save_checkpoint().

Parameters: hidden_dims, dropout, weight_decay, batch_size, lr, epochs.
"""

import torch
import torch.nn as nn

# Approach 7: PyTorch tabular/numerical deep neural network with Dropout & Weight Decay
class TabularDNN(nn.Module):
    def __init__(self, in_features: int, hidden_dims=(128, 64), out_features=1, dropout=0.2):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

torch.manual_seed(42)
model = TabularDNN(in_features=8, hidden_dims=(64, 32), dropout=0.15)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.MSELoss()

x_batch = torch.randn(16, 8)
y_batch = torch.randn(16, 1)
loss = criterion(model(x_batch), y_batch)
loss.backward()
optimizer.step()
print("Step MSE loss:", round(loss.item(), 4))