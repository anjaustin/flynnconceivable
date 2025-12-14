"""
ALU Organ - Soroban Arithmetic

Handles: ADC, SBC, CMP, CPX, CPY

VGem's Z-flag fix applied: Dedicated Z head, don't infer from result.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..soroban import encode as soroban_encode, decode as soroban_decode


class ALUOrgan(nn.Module):
    """
    Neural ALU using Soroban encoding.
    
    Input: A_soroban(32) + operand_soroban(32) + C_in(1) = 65
    Output: result_soroban(32) + N(1) + Z(1) + C(1) + V(1)
    
    Z-flag fix: Dedicated head, not inferred from result.
    """
    
    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        
        # Shared encoder
        self.encoder = nn.Sequential(
            nn.Linear(65, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Result head (Soroban)
        self.result_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
            nn.Sigmoid(),
        )
        
        # Dedicated flag heads (VGem's Z-flag fix)
        self.n_head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())
        self.z_head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())
        self.c_head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())
        self.v_head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())
    
    def forward(self, a: torch.Tensor, operand: torch.Tensor, c_in: torch.Tensor):
        """
        Forward pass.
        
        Args:
            a: (batch,) accumulator values [0-255]
            operand: (batch,) operand values [0-255]
            c_in: (batch,) carry in [0 or 1]
        
        Returns:
            result_soroban: (batch, 32)
            n, z, c, v: (batch, 1) each
        """
        # Encode inputs
        a_sor = soroban_encode(a)
        op_sor = soroban_encode(operand)
        c_in_t = c_in.float().unsqueeze(1)
        
        # Concatenate
        x = torch.cat([a_sor, op_sor, c_in_t], dim=1)
        
        # Encode
        h = self.encoder(x)
        
        # Decode
        result_sor = self.result_head(h)
        n = self.n_head(h)
        z = self.z_head(h)
        c = self.c_head(h)
        v = self.v_head(h)
        
        return result_sor, n, z, c, v
    
    def predict(self, a: int, operand: int, c_in: int) -> dict:
        """Predict result for single inputs."""
        self.eval()
        with torch.no_grad():
            a_t = torch.tensor([a])
            op_t = torch.tensor([operand])
            c_t = torch.tensor([c_in])
            
            result_sor, n, z, c, v = self(a_t, op_t, c_t)
            
            result = soroban_decode(result_sor)[0].item()
            
            # VGem's fix: If Z head says zero, result IS zero
            if z[0].item() > 0.5:
                result = 0
            
            return {
                'result': result,
                'n': int(n[0].item() > 0.5),
                'z': int(z[0].item() > 0.5),
                'c': int(c[0].item() > 0.5),
                'v': int(v[0].item() > 0.5),
            }


def train_alu(epochs: int = 30, batch_size: int = 512, lr: float = 0.001, 
              device: str = 'cpu', verbose: bool = True):
    """Train ALU organ to 100% accuracy."""
    from ..training.data import generate_alu_data
    
    if verbose:
        print("=" * 60)
        print("Training ALU Organ (Soroban)")
        print("=" * 60)
    
    # Generate data
    data = generate_alu_data(200000)
    if verbose:
        print(f"Training samples: {len(data):,}")
        c1_count = sum(1 for d in data if d['c_in'] == 1)
        print(f"C_in=1 ratio: {c1_count/len(data):.1%}")
    
    # Create model
    model = ALUOrgan().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Convert data to tensors
    a = torch.tensor([d['a'] for d in data])
    operand = torch.tensor([d['operand'] for d in data])
    c_in = torch.tensor([d['c_in'] for d in data])
    target_result = torch.tensor([d['result'] for d in data])
    target_n = torch.tensor([d['n'] for d in data], dtype=torch.float32)
    target_z = torch.tensor([d['z'] for d in data], dtype=torch.float32)
    target_c = torch.tensor([d['c'] for d in data], dtype=torch.float32)
    target_v = torch.tensor([d['v'] for d in data], dtype=torch.float32)
    
    # Training loop
    n_batches = len(data) // batch_size
    
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(data))
        
        total_loss = 0
        correct = 0
        total = 0
        
        for i in range(0, len(data) - batch_size, batch_size):
            idx = perm[i:i+batch_size]
            
            batch_a = a[idx].to(device)
            batch_op = operand[idx].to(device)
            batch_c = c_in[idx].to(device)
            batch_target = target_result[idx].to(device)
            batch_n = target_n[idx].to(device)
            batch_z = target_z[idx].to(device)
            batch_c_out = target_c[idx].to(device)
            batch_v = target_v[idx].to(device)
            
            # Forward
            result_sor, n, z, c, v = model(batch_a, batch_op, batch_c)
            
            # Target soroban
            target_sor = soroban_encode(batch_target).to(device)
            
            # Loss
            loss_result = F.binary_cross_entropy(result_sor, target_sor)
            loss_n = F.binary_cross_entropy(n.squeeze(), batch_n)
            loss_z = F.binary_cross_entropy(z.squeeze(), batch_z)
            loss_c = F.binary_cross_entropy(c.squeeze(), batch_c_out)
            loss_v = F.binary_cross_entropy(v.squeeze(), batch_v)
            
            loss = loss_result + loss_n + loss_z + loss_c + loss_v
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Accuracy
            pred_result = soroban_decode(result_sor)
            # Apply Z-flag fix
            pred_result[z.squeeze() > 0.5] = 0
            correct += (pred_result == batch_target).sum().item()
            total += len(idx)
        
        acc = correct / total * 100
        avg_loss = total_loss / n_batches
        
        if verbose:
            print(f"Epoch {epoch+1:2d}/{epochs}: loss={avg_loss:.4f}, acc={acc:.2f}%")
        
        # Early stopping at 100%
        if acc >= 99.99:
            if verbose:
                print(f"Reached 100% accuracy!")
            break
    
    return model
