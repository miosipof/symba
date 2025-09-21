import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import models


class MNIST_CNN(nn.Module):
    def __init__(self, projector=None, C=4):
        super().__init__()

        if projector is not None:
            self.proj1 = projector

        self.conv1 = nn.Conv2d(1, C//2, 5, padding=2)
        self.relu1 = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(C//2, C, 3, padding=1)
        self.relu2 = nn.ReLU(inplace=False)
        self.head  = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(C, 10))

    def forward(self, x):
        x = self.relu1(self.conv1(x))

        if self.proj1 is not None:
            x = self.proj1(x)

        x = self.relu2(self.conv2(x))

        # if self.proj1 is not None:
        #     x = self.proj1(x)

        return self.head(x)

     

class LinearMNIST(nn.Module):
    def __init__(self, projector=None, H=28, W=28, num_classes=10):
        super().__init__()
        self.fc = nn.Linear(H*W, num_classes)
        self.proj1 = projector

    def forward(self, x):
        if self.proj1 is not None:
            x = self.proj1(x)           # apply projector on image
        x = x.view(x.size(0), -1)       # flatten
        return self.fc(x)


class ResNetMNIST(nn.Module):
    def __init__(
        self,
        num_classes: int = 10,
        weights: str | None = "IMAGENET1K_V1",
        projector=None,
        grayscale_init: str = "rgb_avg",  # "rgb_avg" | "he"
    ):
        super().__init__()

        if projector is not None:
            self.proj1 = projector

        m = models.resnet18(weights=weights)

        # ----- 1) Replace conv1 to accept 1 channel -----
        old = m.conv1  # Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        m.conv1 = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size,
                            stride=old.stride, padding=old.padding, bias=False)

        # Initialize new conv1 sensibly
        if weights is not None and hasattr(old, "weight"):
            with torch.no_grad():
                # Option A: grayscale from RGB using luminance weights
                if grayscale_init == "rgb_avg":
                    w = old.weight  # [64, 3, 7, 7]
                    r, g, b = w[:, 0:1], w[:, 1:2], w[:, 2:3]
                    m.conv1.weight.copy_(0.2989 * r + 0.5870 * g + 0.1140 * b)  # [64,1,7,7]
                else:
                    nn.init.kaiming_normal_(m.conv1.weight, mode="fan_out", nonlinearity="relu")
        else:
            nn.init.kaiming_normal_(m.conv1.weight, mode="fan_out", nonlinearity="relu")

        # Replace the classification head for 10 classes
        m.fc = nn.Linear(m.fc.in_features, num_classes)

        self.backbone = m

    def forward(self, x):
        # stem
        x = self.backbone.conv1(x)   # (N,1,H,W) -> (N,64,H/2,W/2)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)

        if self.proj1 is not None:
            x = self.proj1(x)

        x = self.backbone.maxpool(x)

        # rest unchanged
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.backbone.fc(x)
        return x