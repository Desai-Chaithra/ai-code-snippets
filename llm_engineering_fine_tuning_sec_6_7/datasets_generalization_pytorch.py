import torch
import torch.nn as nn 
from torch.utils.data import DatLoader, TensorDataset, random_split

torch.manual_seed(42)

# wrap tensors in a dataset and split into train 400 and val 100
X = torch.randn(500, 6)
y = torch.randint(0, 2, (500,))

dataset = TensorDataset(X, y)
train_data, val_data = random_split(dataset, [400, 100])

## create mini-batch loaders
# 2. Create mini-batch loaders
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32)

# 3. Define model, loss, and optimizer
model = nn.Sequential(
    nn.Linear(6, 16),
    nn.ReLU(),
    nn.Linear(16, 2),
)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 4. Train and validate
for epoch in range(5):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()          # reset old gradients
        loss = loss_fn(model(xb), yb)  # forward pass + loss
        loss.backward()                # compute gradients
        optimizer.step()               # update weights

    model.eval()
    correct = 0
    with torch.no_grad():              # no gradient tracking during eval
        for xb, yb in val_loader:
            preds = model(xb).argmax(dim=1)
            correct += (preds == yb).sum().item()

    val_acc = correct / len(val_data)
    print(f"Epoch {epoch + 1} | Val accuracy: {val_acc:.2f}")