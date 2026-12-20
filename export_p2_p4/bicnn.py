import torch, torch.nn as nn, torch.nn.functional as F


class BiCNN(nn.Module):
    # Réseau purement convolutif : entrée (B, 2, m, n) -> (x_hat (B,m), y_hat (B,n)), chacun de somme 1.
    CHANNELS = (2, 32, 64, 64, 64, 32, 1)          # 6 convolutions 3x3, padding 1 (champ réceptif 13x13)

    def __init__(self, channels=CHANNELS):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv2d(a, b, 3, padding=1) for a, b in zip(channels[:-1], channels[1:]))

    def logits(self, x):
        for i, c in enumerate(self.convs):
            x = c(x)
            if i < len(self.convs) - 1:
                x = F.relu(x)                      # ReLU entre les couches, dernière couche linéaire, pas de BatchNorm
        z = x.squeeze(1)                           # (B, m, n)
        return z.mean(dim=2), z.mean(dim=1)        # moyenne sur les colonnes -> m logits ; sur les lignes -> n logits

    def forward(self, x):
        lx, ly = self.logits(x)
        return F.softmax(lx, dim=-1), F.softmax(ly, dim=-1)
