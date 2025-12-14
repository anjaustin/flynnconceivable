"""Neural COMPARE Organ - CMP, CPX, CPY operations."""

import torch
import torch.nn as nn


class CompareOrgan(nn.Module):
    """Neural network for compare operations."""
    
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(16, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 3), nn.Sigmoid(),
        )
    
    def forward(self, a, operand):
        batch = a.shape[0]
        a_bits = torch.zeros(batch, 8)
        op_bits = torch.zeros(batch, 8)
        for i in range(8):
            a_bits[:, i] = ((a >> i) & 1).float()
            op_bits[:, i] = ((operand >> i) & 1).float()
        x = torch.cat([a_bits, op_bits], dim=1)
        return self.net(x)
    
    def predict(self, reg: int, operand: int) -> dict:
        """Predict compare flags (N, Z, C)."""
        self.eval()
        with torch.no_grad():
            out = self(torch.tensor([reg]), torch.tensor([operand]))
            return {
                'n': int(out[0, 0].item() > 0.5),
                'z': int(out[0, 1].item() > 0.5),
                'c': int(out[0, 2].item() > 0.5),
            }
