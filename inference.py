import torch
from torchvision import models, transforms
import torch.nn as nn
from PIL import Image

device="cpu"

model = models.mobilenet_v3_small()
model.classifier[3] = nn.Sequential(
    nn.Linear(model.classifier[3].in_features,128),
    nn.ReLU(),
    nn.Linear(128,2)
)

model.load_state_dict(torch.load("model/model.pth",map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3,[0.5]*3)
])

def predict(image_path):

    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0)

    with torch.no_grad():
        out = model(x)
        probs = torch.softmax(out/1.2,dim=1)

    conf,label = probs.max(1)

    return int(label.item()), float(conf.item())
