import torch.nn as nn
from torchvision.models import resnet18

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = resnet18(pretrained=True)
        self.backbone.fc = nn.Identity()

    def forward(self, x):
        return self.backbone(x)
