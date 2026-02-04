import os
import random

# Paths
images_dir = "data/images"   # change this to your images folder
annotations_dir = "data/annotations"  # if you want to include annotation paths
output_dir = "data/"

# Train/Val split ratio
train_split = 0.8  # 80% train, 20% val

# Collect all image files
image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

# Shuffle images
random.shuffle(image_files)

# Split into train and val
train_size = int(len(image_files) * train_split)
train_files = image_files[:train_size]
val_files = image_files[train_size:]

# Save train.txt
with open(os.path.join(output_dir, "train.txt"), "w") as f:
    for img in train_files:
        img_path = os.path.join(images_dir, img)
        # If you want to also save annotation path, add:
        # ann_path = os.path.join(annotations_dir, img.replace(".jpg", ".xml"))  # example for VOC
        f.write(img_path + "\n")

# Save val.txt
with open(os.path.join(output_dir, "val.txt"), "w") as f:
    for img in val_files:
        img_path = os.path.join(images_dir, img)
        f.write(img_path + "\n")

print("✅ train.txt and val.txt generated!")
print(f"Total images: {len(image_files)}, Train: {len(train_files)}, Val: {len(val_files)}")
