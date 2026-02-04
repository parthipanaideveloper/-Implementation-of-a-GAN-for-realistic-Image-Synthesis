# app.py
import os
import io
import torch
import torch.nn as nn
from flask import Flask, render_template, request, send_file
from torchvision.utils import make_grid
from torchvision import transforms
from PIL import Image

# -----------------------------
# 1. Generator (same as train.py)
# -----------------------------
class Generator(nn.Module):
    def __init__(self, latent_dim=100, img_channels=3, feature_g=64):
        super().__init__()
        self.model = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, feature_g * 16, 7, 1, 0, bias=False),  # 7x7
            nn.BatchNorm2d(feature_g * 16),
            nn.ReLU(True),

            nn.ConvTranspose2d(feature_g * 16, feature_g * 8, 4, 2, 1, bias=False),  # 14x14
            nn.BatchNorm2d(feature_g * 8),
            nn.ReLU(True),

            nn.ConvTranspose2d(feature_g * 8, feature_g * 4, 4, 2, 1, bias=False),  # 28x28
            nn.BatchNorm2d(feature_g * 4),
            nn.ReLU(True),

            nn.ConvTranspose2d(feature_g * 4, feature_g * 2, 4, 2, 1, bias=False),  # 56x56
            nn.BatchNorm2d(feature_g * 2),
            nn.ReLU(True),

            nn.ConvTranspose2d(feature_g * 2, feature_g, 4, 2, 1, bias=False),  # 112x112
            nn.BatchNorm2d(feature_g),
            nn.ReLU(True),

            nn.ConvTranspose2d(feature_g, img_channels, 4, 2, 1, bias=False),  # 224x224
            nn.Tanh()
        )

    def forward(self, z):
        return self.model(z)

# -----------------------------
# 2. Flask App
# -----------------------------
app = Flask(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

latent_dim = 100
generator = Generator(latent_dim=latent_dim).to(device)

checkpoint_path = "generator_epoch85.pth"
generator.load_state_dict(torch.load(checkpoint_path, map_location=device))
generator.eval()

# -----------------------------
# 3. Routes
# -----------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/generate", methods=["POST"])
def generate():
    num_images = int(request.form.get("num_images", 3))
    z = torch.randn(num_images, latent_dim, 1, 1, device=device)

    with torch.no_grad():
        fake_imgs = generator(z).cpu()

    # make grid if multiple images
    grid = make_grid(fake_imgs, nrow=min(4, num_images), normalize=True, value_range=(-1, 1))
    transform = transforms.ToPILImage()
    pil_img = transform(grid)

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")  # ✅ explicit PNG format
    buf.seek(0)

    return send_file(buf, mimetype="image/png")

# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
