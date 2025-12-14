"""Neural SHIFT Organ - ASL, LSR, ROL, ROR operations."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ShiftOrgan(nn.Module):
    """Neural network for shift/rotate operations."""
    
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(13, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 11), nn.Sigmoid(),
        )
    
    def forward(self, val, c_in, op_type):
        batch = val.shape[0]
        val_bits = torch.zeros(batch, 8)
        for i in range(8):
            val_bits[:, i] = ((val >> i) & 1).float()
        op_onehot = F.one_hot(op_type.long(), 4).float()
        x = torch.cat([val_bits, c_in.float().unsqueeze(1), op_onehot], dim=1)
        return self.net(x)
    
    def predict(self, val: int, c_in: int, op: str) -> dict:
        """Predict shift result. op: ASL, LSR, ROL, ROR"""
        op_map = {'ASL': 0, 'LSR': 1, 'ROL': 2, 'ROR': 3}
        self.eval()
        with torch.no_grad():
            out = self(torch.tensor([val]), torch.tensor([c_in]), 
                      torch.tensor([op_map[op]]))
            result = sum((1 << b) for b in range(8) if out[0, b].item() > 0.5)
            return {
                'result': result,
                'n': int(out[0, 8].item() > 0.5),
                'z': int(out[0, 9].item() > 0.5),
                'c': int(out[0, 10].item() > 0.5),
            }
