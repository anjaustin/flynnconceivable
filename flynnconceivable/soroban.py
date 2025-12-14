"""
Soroban Encoding - The Secret Weapon

Thermometer representation makes carry visible as spatial pattern.
127 -> 128 changes only 2 bits, not 8.
"""

import torch


def encode(x: torch.Tensor) -> torch.Tensor:
    """
    Encode byte tensor to 32-bit Soroban thermometer.
    
    Args:
        x: (batch,) values [0-255]
    Returns:
        (batch, 32) thermometer encoding
    """
    x = x.long()
    low = x & 0x0F
    high = (x >> 4) & 0x0F
    
    batch = x.shape[0]
    device = x.device
    
    pos = torch.arange(16, device=device).unsqueeze(0)
    low_therm = (pos < low.unsqueeze(1)).float()
    high_therm = (pos < high.unsqueeze(1)).float()
    
    return torch.cat([low_therm, high_therm], dim=1)


def decode(encoded: torch.Tensor) -> torch.Tensor:
    """
    Decode Soroban thermometer to byte values.
    
    Args:
        encoded: (batch, 32) thermometer (threshold at 0.5)
    Returns:
        (batch,) values [0-255]
    """
    bits = (encoded > 0.5).float()
    low = bits[:, :16].sum(dim=1)
    high = bits[:, 16:].sum(dim=1)
    return (high * 16 + low).clamp(0, 255).long()


def to_binary(x: torch.Tensor) -> torch.Tensor:
    """Convert byte to 8-bit binary representation."""
    bits = []
    for i in range(8):
        bits.append(((x >> i) & 1).float())
    return torch.stack(bits, dim=1)


def from_binary(bits: torch.Tensor) -> torch.Tensor:
    """Convert 8-bit binary back to byte."""
    result = torch.zeros(bits.shape[0], dtype=torch.long, device=bits.device)
    for i in range(8):
        result = result + ((bits[:, i] > 0.5).long() << i)
    return result
