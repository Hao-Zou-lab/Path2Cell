# Adapted from CLAM, © Mahmood Lab, GPLv3. Modified 2026-12-22 by Path2Cell.
# See LICENSE-THIRD-PARTY and LICENSE-CLAM.md.
"""CLAM 门控注意力、切片分类与训练用图块分类器。"""

import torch
from torch import nn


class GatedAttention(nn.Module):
    def __init__(self, hidden_dim: int, branches: int, dropout: float):
        super().__init__()
        self.attention_a = nn.Sequential(nn.Linear(512, hidden_dim), nn.Tanh(), nn.Dropout(dropout))
        self.attention_b = nn.Sequential(nn.Linear(512, hidden_dim), nn.Sigmoid(), nn.Dropout(dropout))
        self.attention_c = nn.Linear(hidden_dim, branches)

    def forward(self, features):
        gated = self.attention_a(features) * self.attention_b(features)
        return self.attention_c(gated), features


class _CLAM(nn.Module):
    def __init__(self, embed_dim, size_arg, dropout, n_classes, branches):
        super().__init__()
        hidden_dim = {"small": 256, "big": 384}[size_arg]
        self.attention_net = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            GatedAttention(hidden_dim, branches, dropout),
        )
        self.instance_classifiers = nn.ModuleList(nn.Linear(512, 2) for _ in range(n_classes))

    def forward(self, features, *, return_projected=False):
        scores, projected = self.attention_net(features)
        attention = scores.transpose(0, 1)
        pooled = torch.mm(attention.softmax(dim=1), projected)
        logits = self._classify(pooled)
        if return_projected:
            return logits, attention, projected
        return logits, attention


class CLAM_SB(_CLAM):
    """所有类别共享一组图块注意力。"""

    def __init__(self, size_arg="small", dropout=0.0, n_classes=2, embed_dim=1024):
        super().__init__(embed_dim, size_arg, dropout, n_classes, branches=1)
        self.classifiers = nn.Linear(512, n_classes)

    def _classify(self, pooled):
        return self.classifiers(pooled)


class CLAM_MB(_CLAM):
    """每个类别使用独立的注意力和分类器。"""

    def __init__(self, size_arg="small", dropout=0.0, n_classes=2, embed_dim=1024):
        super().__init__(embed_dim, size_arg, dropout, n_classes, branches=n_classes)
        self.classifiers = nn.ModuleList(nn.Linear(512, 1) for _ in range(n_classes))

    def _classify(self, pooled):
        logits = [classifier(pooled[i]) for i, classifier in enumerate(self.classifiers)]
        return torch.stack(logits, dim=1)
