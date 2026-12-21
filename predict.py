# predict.py - one-command inference demo
# Classifies a photo with the fine-tuned ResNet-18 (calibrated, with abstention).
#
#   pip install -r requirements.txt
#   python predict.py path/to/photo.jpg
#
# The weights are downloaded automatically the first time.

import sys
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torchvision import transforms as T

WEIGHTS_URL = "https://github.com/dilya17/scene-classifier/releases/download/v1.0/model_resnet18_s0.pt"
WEIGHTS = Path("model_resnet18_s0.pt")

CLASSES = ["buildings", "forest", "glacier", "mountain", "water", "street"]
TEMPERATURE = 1.176   # T fitted on validation (ResNet-18, seed 0)
TAU = 0.836           # abstention threshold chosen on validation for 98% accuracy

if len(sys.argv) != 2:
    sys.exit("Usage: python predict.py path/to/photo.jpg")

if not WEIGHTS.exists():
    print("Downloading weights...")
    torch.hub.download_url_to_file(WEIGHTS_URL, str(WEIGHTS))

model = torchvision.models.resnet18()
model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
model.eval()

preprocess = T.Compose([
    T.Resize(256), T.CenterCrop(224), T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

x = preprocess(Image.open(sys.argv[1]).convert("RGB")).unsqueeze(0)
with torch.no_grad():
    probs = torch.softmax(model(x) / TEMPERATURE, dim=1)[0]

conf, idx = probs.max(0)
label = CLASSES[idx] if conf >= TAU else f"ABSTAIN (best guess: {CLASSES[idx]})"
print(f"Prediction: {label}   confidence: {conf:.2f}")
for c, p in sorted(zip(CLASSES, probs.tolist()), key=lambda t: -t[1]):
    print(f"  {c:10} {p:.3f}")
