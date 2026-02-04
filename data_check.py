# check.py
import os
from PIL import Image
import matplotlib.pyplot as plt
import random

# -----------------------------
# CONFIG
# -----------------------------
DATA_DIR = "data/images"   # Change this to your dataset folder path
NUM_SAMPLES = 9            # Number of images to preview

def check_dataset(data_dir=DATA_DIR):
    if not os.path.exists(data_dir):
        print(f"❌ Dataset path not found: {data_dir}")
        return
    
    files = [f for f in os.listdir(data_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"✅ Found {len(files)} images in: {data_dir}")
    
    if len(files) == 0:
        print("⚠️ No image files found. Please check dataset path.")
        return

    # Check if images can be opened
    sample_files = random.sample(files, min(NUM_SAMPLES, len(files)))
    print("🔍 Checking a few sample images...")

    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    axes = axes.flatten()

    for idx, file in enumerate(sample_files):
        try:
            img_path = os.path.join(data_dir, file)
            img = Image.open(img_path).convert("RGB")
            axes[idx].imshow(img)
            axes[idx].set_title(file[:15])
            axes[idx].axis("off")
        except Exception as e:
            print(f"❌ Error opening {file}: {e}")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    check_dataset()
