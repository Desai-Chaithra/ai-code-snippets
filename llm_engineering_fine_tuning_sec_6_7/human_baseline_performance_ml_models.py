import torch

# Actual labels
y_true = torch.tensor([1, 0, 1, 1, 0, 0, 1, 0, 1, 0])

# Human predictions
human_predictions = torch.tensor(
    [1, 0, 1, 0, 0, 0, 1, 1, 1, 0]
)

# ML model predictions
model_predictions = torch.tensor(
    [1, 0, 1, 1, 0, 0, 1, 0, 1, 0]
)

# Calculate accuracy
human_accuracy = (human_predictions == y_true).float().mean()

model_accuracy = (model_predictions == y_true).float().mean()

print("Human Accuracy:", human_accuracy.item() * 100)
print("ML Accuracy:", model_accuracy.item() * 100)

# Comparison
if model_accuracy > human_accuracy:
    print("ML model outperforms human baseline")
else:
    print("Human baseline performs better")