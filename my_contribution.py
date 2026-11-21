"""CGCNN readout that exposes one learned score per atom."""

import torch
from torch import nn

from my_cgcnn import CGConv_v5


class CGCNNContribution(nn.Module):
    """Predict a crystal property as the mean of its atom-level scores.

    The atom scores are learned only from crystal-level labels. They are not
    independently supervised measurements for individual atoms.
    """

    def __init__(self, orig_D_v=92, D_u=41, D_v=64, t_conv=3):
        super().__init__()
        self.embedding = nn.Linear(orig_D_v, D_v)
        self.convs = nn.ModuleList([CGConv_v5(D_v, D_u) for _ in range(t_conv)])
        self.atom_score = nn.Linear(D_v, 1)

    def forward(self, atom_fea, u_fea, edge_idx, crystal_atom_idx):
        x = self.embedding(atom_fea)
        for conv in self.convs:
            x = conv(x, u_fea, edge_idx)
        atom_scores = self.atom_score(x).squeeze(-1)
        crystal_scores = torch.stack(
            [atom_scores[idx].mean() for idx in crystal_atom_idx]
        ).unsqueeze(1)
        return crystal_scores, atom_scores
