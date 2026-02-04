# train.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.utils import save_image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# -----------------------------
# 1. Dataset Loader
# -----------------------------
class TxtImageDataset(Dataset):
    def __init__(self, txt_file, img_dir=None, transform=None):
        self.samples = []
        self.img_dir = img_dir
        self.transform = transform

        with open(txt_file, "r") as f:
            for line in f:
                img_path = line.strip()
                if img_path:
                    # If line already contains full/absolute path
                    if os.path.isabs(img_path) or img_path.startswith("data/") or img_path.startswith("D:/"):
                        self.samples.append(img_path)
                    else:
                        # If only filename, join with img_dir
                        self.samples.append(os.path.join(img_dir, img_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]

        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")

        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)

        return img, 0   # dummy label


# -----------------------------
# 2. Generator (224x224)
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
# 3. Discriminator (224x224)
# -----------------------------
class Discriminator(nn.Module):
    def __init__(self, img_channels=3, feature_d=64):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(img_channels, feature_d, 4, 2, 1, bias=False),   # 112x112
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(feature_d, feature_d * 2, 4, 2, 1, bias=False),  # 56x56
            nn.BatchNorm2d(feature_d * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(feature_d * 2, feature_d * 4, 4, 2, 1, bias=False),  # 28x28
            nn.BatchNorm2d(feature_d * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(feature_d * 4, feature_d * 8, 4, 2, 1, bias=False),  # 14x14
            nn.BatchNorm2d(feature_d * 8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(feature_d * 8, feature_d * 16, 4, 2, 1, bias=False),  # 7x7
            nn.BatchNorm2d(feature_d * 16),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(feature_d * 16, 1, 7, 1, 0, bias=False),  # 1x1
            nn.Sigmoid()
        )

    def forward(self, img):
        return self.model(img)


# -----------------------------
# 4. Training Loop
# -----------------------------
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = 100
    batch_size = 32
    lr = 0.0002
    latent_dim = 100
    img_size = 224
    img_channels = 3

    img_dir = "D:/GAN/data/images"
    train_txt = "D:/GAN/data/train.txt"
    val_txt = "D:/GAN/data/val.txt"

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    # ✅ Now Dataset handles both filenames & full paths
    train_dataset = TxtImageDataset(train_txt, img_dir, transform=transform)
    val_dataset = TxtImageDataset(val_txt, img_dir, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    generator = Generator(latent_dim, img_channels).to(device)
    discriminator = Discriminator(img_channels).to(device)

    criterion = nn.BCELoss()
    optimizer_G = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

    fixed_noise = torch.randn(64, latent_dim, 1, 1, device=device)

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(epochs):
        g_loss_sum, d_loss_sum = 0, 0
        for i, (real_imgs, _) in enumerate(train_loader):
            real_imgs = real_imgs.to(device)
            b_size = real_imgs.size(0)

            valid = torch.ones(b_size, 1, device=device)
            fake = torch.zeros(b_size, 1, device=device)

            # Generator
            optimizer_G.zero_grad()
            z = torch.randn(b_size, latent_dim, 1, 1, device=device)
            gen_imgs = generator(z)
            g_loss = criterion(discriminator(gen_imgs).view(-1, 1), valid)
            g_loss.backward()
            optimizer_G.step()

            # Discriminator
            optimizer_D.zero_grad()
            real_loss = criterion(discriminator(real_imgs).view(-1, 1), valid)
            fake_loss = criterion(discriminator(gen_imgs.detach()).view(-1, 1), fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()

            g_loss_sum += g_loss.item()
            d_loss_sum += d_loss.item()

            if i % 50 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] Batch {i}/{len(train_loader)} "
                      f"Loss D: {d_loss.item():.4f}, Loss G: {g_loss.item():.4f}")

        save_image(generator(fixed_noise).detach()[:25],
                   f"outputs/epoch_{epoch+1}.png", nrow=5, normalize=True)

        if (epoch + 1) % 5 == 0:
            torch.save(generator.state_dict(), f"checkpoints/generator_epoch{epoch+1}.pth")
            torch.save(discriminator.state_dict(), f"checkpoints/discriminator_epoch{epoch+1}.pth")

        print(f"Epoch [{epoch+1}/{epochs}] "
              f"Avg D Loss: {d_loss_sum/len(train_loader):.4f}, "
              f"Avg G Loss: {g_loss_sum/len(train_loader):.4f}")


if __name__ == "__main__":
    train()
