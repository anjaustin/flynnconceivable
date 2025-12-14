"""Neural BRANCH Organ - Conditional branch classifier."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BranchOrgan(nn.Module):
    """Neural network for branch decision."""
    
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(12, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid(),
        )
    
    def forward(self, n, v, z, c, branch_type):
        batch = n.shape[0]
        flags = torch.stack([n.float(), v.float(), z.float(), c.float()], dim=1)
        branch_onehot = F.one_hot(branch_type.long(), 8).float()
        x = torch.cat([flags, branch_onehot], dim=1)
        return self.net(x)
    
    def predict(self, n: int, v: int, z: int, c: int, branch: str) -> bool:
        """Predict whether to take branch.
        
        branch: BPL, BMI, BVC, BVS, BCC, BCS, BNE, BEQ
        """
        branch_map = {'BPL': 0, 'BMI': 1, 'BVC': 2, 'BVS': 3,
                      'BCC': 4, 'BCS': 5, 'BNE': 6, 'BEQ': 7}
        self.eval()
        with torch.no_grad():
            out = self(torch.tensor([n]), torch.tensor([v]),
                      torch.tensor([z]), torch.tensor([c]),
                      torch.tensor([branch_map[branch]]))
            return out.item() > 0.5
