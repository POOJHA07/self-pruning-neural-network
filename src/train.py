import torch
import torch.nn as nn
import torch.optim as optim
from model import PruningNet, PrunableLinear
from dataset import get_dataloaders
from tqdm import tqdm
from utils import plot_gate_distribution

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Hyperparameters
# -----------------------------
batch_size = 64
epochs = 3
learning_rate = 0.001
lambda_ = 3.0   # change this later (0.001, 0.01, 0.1)

# -----------------------------
# Data
# -----------------------------
trainloader, testloader = get_dataloaders(batch_size)

# -----------------------------
# Model
# -----------------------------
model = PruningNet().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# -----------------------------
# Sparsity Loss (L1 on gates)
# -----------------------------
def compute_sparsity_loss(model):
    l1_loss = 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            l1_loss += torch.mean(torch.abs(gates))
    return l1_loss

# -----------------------------
# Accuracy
# -----------------------------
def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total

# -----------------------------
# Sparsity %
# -----------------------------
def calculate_sparsity(model, threshold=1e-2):
    total = 0
    pruned = 0

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            total += gates.numel()
            pruned += (gates < threshold).sum().item()

    return 100 * pruned / total

# -----------------------------
# Training Loop
# -----------------------------
for epoch in range(epochs):
    model.train()
    running_loss = 0

    loop = tqdm(trainloader, desc=f"Epoch [{epoch+1}/{epochs}]")

    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        ce_loss = criterion(outputs, labels)
        sparsity_loss = compute_sparsity_loss(model)

        loss = ce_loss + lambda_ * sparsity_loss

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        loop.set_postfix(loss=loss.item())

    # Evaluation after each epoch
    acc = evaluate(model, testloader)
    sparsity = calculate_sparsity(model)

    print(f"\nEpoch {epoch+1} Summary:")
    print(f"Loss: {running_loss:.4f}")
    print(f"Test Accuracy: {acc:.2f}%")
    print(f"Sparsity: {sparsity:.2f}%\n")

# -----------------------------
# Final Results
# -----------------------------
final_acc = evaluate(model, testloader)
final_sparsity = calculate_sparsity(model)

print("Final Results:")
print(f"Accuracy: {final_acc:.2f}%")
print(f"Sparsity: {final_sparsity:.2f}%")
plot_gate_distribution(model)