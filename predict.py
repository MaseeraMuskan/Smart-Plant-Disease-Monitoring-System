import torch
from torchvision import transforms, models
from PIL import Image
import os
import torch.nn as nn

# load class names
classes = os.listdir("dataset/val")

# model
model = models.resnet18()

model.fc = nn.Linear(model.fc.in_features, len(classes))

model.load_state_dict(torch.load("plant_disease_model.pth"))

model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

img = Image.open("test.jpg")

img = transform(img).unsqueeze(0)

output = model(img)

_, predicted = torch.max(output,1)

print("Predicted disease:", classes[predicted])