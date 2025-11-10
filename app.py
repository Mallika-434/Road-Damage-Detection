import gradio as gr
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch import nn

# ----------------------------
# Load model
# ----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["Crack", "Manhole", "Other", "Pothole", "Rutting", "Uneven_Surface"]

# Define the same CNN_Optimized_B architecture used in training
class CNN_Optimized_B(nn.Module):
    def __init__(self, num_classes=len(CLASSES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.LeakyReLU(0.01),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.LeakyReLU(0.01),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.LeakyReLU(0.01),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.LeakyReLU(0.01),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(512 * 4 * 4, 512), nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )
    def forward(self, x):
        return self.net(x)

# Load model weights
model = CNN_Optimized_B()
model.load_state_dict(torch.load("CNN_Optimized_B_best.pth", map_location=DEVICE))
model.to(DEVICE)
model.eval()

# ----------------------------
# Image preprocessing
# ----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ----------------------------
# Prediction function
# ----------------------------
def predict(img):
    image = Image.fromarray(img).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
    result = {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}
    return result

# ----------------------------
# Gradio Interface
# ----------------------------
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Upload Road Image"),
    outputs=gr.Label(num_top_classes=6, label="Predicted Damage Type"),
    title="🛣️ Road Damage Detector (CNN)",
    description="Upload a road surface image to classify damage type — crack, pothole, manhole, rutting, and more."
)

demo.launch()
