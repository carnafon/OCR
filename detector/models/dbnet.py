
"""Plantilla DBNet simplificada (salida mapa de probabilidad de texto).
Reemplaza por implementación completa para entrenamiento serio.
"""
import torch, torch.nn as nn, torch.nn.functional as F

class SimpleDBNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(128, 256, 3, 2, 1), nn.ReLU(),
        )
        self.head = nn.Conv2d(256, 1, 1)
    def forward(self, x):
        f = self.backbone(x)
        p = torch.sigmoid(self.head(f))
        return p
