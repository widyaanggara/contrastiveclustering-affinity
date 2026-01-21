import torch
import numpy as np
from torchvision import transforms
from torch.utils.data import DataLoader

from models.encoder import Encoder
from utils.dataset import UnlabeledImageDataset

from pathlib import Path

# DATASET_DIR = Path("E:/Dataset/Extraksi Feature")
DATASET_DIR = Path("G:/Shared drives/Nusaheritage.id/Dataset Patung/resized_256x256")

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

dataset = UnlabeledImageDataset(DATASET_DIR, transform)
loader = DataLoader(dataset, batch_size=32, shuffle=False)

encoder = Encoder().cuda()
encoder.load_state_dict(torch.load("encoder.pth"))
encoder.eval()

features = []

with torch.no_grad():
    for imgs in loader:
        imgs = imgs.cuda()
        feat = encoder(imgs)
        features.append(feat.cpu().numpy())

features = np.concatenate(features, axis=0)
np.save("features.npy", features)

print("Feature shape:", features.shape)
