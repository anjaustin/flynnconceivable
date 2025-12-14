"""Neural LOGIC Organ - AND, ORA, EOR, BIT operations."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LogicOrgan(nn.Module):
    """Neural network for logic operations."""
    
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(20, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 11), nn.Sigmoid(),
        )
    
    def forward(self, a, operand, op_type):
        batch = a.shape[0]
        a_bits = torch.zeros(batch, 8)
        op_bits = torch.zeros(batch, 8)
        for i in range(8):
            a_bits[:, i] = ((a >> i) & 1).float()
            op_bits[:, i] = ((operand >> i) & 1).float()
        op_onehot = F.one_hot(op_type.long(), 4).float()
        x = torch.cat([a_bits, op_bits, op_onehot], dim=1)
        return self.net(x)
    
    def predict(self, a: int, operand: int, op: str) -> dict:
        """Predict logic result. op: AND, ORA, EOR, BIT"""
        op_map = {'AND': 0, 'ORA': 1, 'EOR': 2, 'BIT': 3}
        self.eval()
        with torch.no_grad():
            out = self(torch.tensor([a]), torch.tensor([operand]),
                      torch.tensor([op_map[op]]))
            result = sum((1 << b) for b in range(8) if out[0, b].item() > 0.5)
            return {
                'result': result,
                'n': int(out[0, 8].item() > 0.5),
                'z': int(out[0, 9].item() > 0.5),
                'v': int(out[0, 10].item() > 0.5),
            }
