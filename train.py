import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os

device = "cpu"

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2,0.2,0.2),
    transforms.RandomApply([transforms.GaussianBlur(3)], p=0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3,[0.5]*3)
])

dataset = datasets.ImageFolder("data", transform=transform)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

model = models.mobilenet_v3_small(weights=None)

model.classifier[3] = nn.Sequential(
    nn.Linear(model.classifier[3].in_features,128),
    nn.ReLU(),
    nn.Linear(128,2)
)

model.to(device)

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

for epoch in range(12):
    total = 0
    correct = 0

    for x,y in loader:
        x,y = x.to(device),y.to(device)

        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out,y)
        loss.backward()
        optimizer.step()

        pred = out.argmax(1)
        correct += (pred==y).sum().item()
        total += y.size(0)

    print(f"Epoch {epoch+1} Accuracy:",correct/total)

os.makedirs("model",exist_ok=True)
torch.save(model.state_dict(),"model/model.pth")
print("Saved model/model.pth")
