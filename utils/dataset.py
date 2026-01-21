import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from pathlib import Path


class ContrastiveAugmentation:
    """
    SimCLR-style augmentation that returns two different augmented views
    of the same image for contrastive learning.
    """
    def __init__(self, size=224):
        # Strong augmentations for contrastive learning
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([
                transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
            ], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __call__(self, img):
        # Return two different augmented views of the same image
        return self.transform(img), self.transform(img)


class UnlabeledImageDataset(Dataset):
    """Dataset for unlabeled images with optional contrastive augmentation."""
    
    def __init__(self, img_dir, transform=None, contrastive=False):
        self.img_dir = Path(img_dir)
        self.img_paths = [
            p for p in self.img_dir.iterdir()
            if p.suffix.lower() in [".jpg", ".png", ".jpeg"]
        ]
        self.contrastive = contrastive
        
        if contrastive:
            self.transform = ContrastiveAugmentation()
        else:
            self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.img_paths[idx]).convert("RGB")
        except Exception as e:
            print(f"\n[ERROR] Loading image failed: {self.img_paths[idx]}")
            raise e
        
        if self.contrastive:
            # Return two augmented views for contrastive learning
            view1, view2 = self.transform(img)
            return view1, view2
        else:
            # Standard single transform for inference
            if self.transform:
                img = self.transform(img)
            return img
