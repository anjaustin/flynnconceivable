"""Neural INCDEC Organ - INC, DEC operations."""

import torch
import torch.nn as nn


class IncDecOrgan(nn.Module):
    """Neural network for increment/decrement."""
    
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 10), nn.Sigmoid(),
        )
    
    def forward(self, val, is_dec):
        batch = val.shape[0]
        val_bits = torch.zeros(batch, 8)
        for i in range(8):
            val_bits[:, i] = ((val >> i) & 1).float()
        x = torch.cat([val_bits, is_dec.float().unsqueeze(1)], dim=1)
        return self.net(x)
    
    def predict(self, val: int, is_dec: bool) -> dict:
        """Predict inc/dec result."""
        self.eval()
        with torch.no_grad():
            out = self(torch.tensor([val]), torch.tensor([int(is_dec)]))
            result = sum((1 << b) for b in range(8) if out[0, b].item() > 0.5)
            return {
                'result': result,
                'n': int(out[0, 8].item() > 0.5),
                'z': int(out[0, 9].item() > 0.5),
            }
