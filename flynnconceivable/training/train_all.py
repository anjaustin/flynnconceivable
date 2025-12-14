#!/usr/bin/env python3
"""
FLYNNCONCEIVABLE - Train All Organs

Master training script that trains each organ to 100% accuracy.

Usage:
    python -m flynnconceivable.training.train_all
    python -m flynnconceivable.training.train_all --organ alu
    python -m flynnconceivable.training.train_all --organ shift
    python -m flynnconceivable.training.train_all --verify

Author: FLYNNCOMM, LLC
Date: 2024-12-12
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

# Add parent to path for development
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from flynnconceivable.soroban import encode as soroban_encode, decode as soroban_decode
from flynnconceivable.training.data import (
    generate_alu_data,
    generate_shift_data,
    generate_logic_data,
    generate_transfer_data,
    generate_incdec_data,
    generate_flags_data,
    generate_branch_data,
)

# Weights directory (at repo root, not inside package)
WEIGHTS_DIR = Path(__file__).parent.parent.parent / "weights"


# =============================================================================
# ALU ORGAN (Soroban encoding)
# =============================================================================

class ALUOrgan(nn.Module):
    """Neural ALU - ADC, SBC, CMP operations."""
    
    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(65, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.result_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
            nn.Sigmoid(),
        )
        self.n_head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())
        self.z_head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())
        self.c_head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())
        self.v_head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())
    
    def forward(self, a, operand, c_in):
        a_sor = soroban_encode(a)
        op_sor = soroban_encode(operand)
        c_in_t = c_in.float().unsqueeze(1)
        x = torch.cat([a_sor, op_sor, c_in_t], dim=1)
        h = self.encoder(x)
        return self.result_head(h), self.n_head(h), self.z_head(h), self.c_head(h), self.v_head(h)
    
    def predict(self, a: int, operand: int, c_in: int) -> dict:
        self.eval()
        with torch.no_grad():
            result_sor, n, z, c, v = self(
                torch.tensor([a]), torch.tensor([operand]), torch.tensor([c_in])
            )
            result = soroban_decode(result_sor)[0].item()
            if z[0].item() > 0.5:
                result = 0
            return {
                'result': result,
                'n': int(n[0].item() > 0.5),
                'z': int(z[0].item() > 0.5),
                'c': int(c[0].item() > 0.5),
                'v': int(v[0].item() > 0.5),
            }


def train_alu(epochs: int = 50, target_acc: float = 100.0) -> ALUOrgan:
    """Train ALU organ to target accuracy."""
    print("=" * 60)
    print("TRAINING: ALU ORGAN (Soroban)")
    print("=" * 60)
    
    # Generate exhaustive dataset
    print("Generating exhaustive dataset (131,072 combinations)...")
    data = []
    for a in range(256):
        for op in range(256):
            for c in [0, 1]:
                result = (a + op + c) & 0xFF
                c_out = int((a + op + c) > 255)
                v = int(((a ^ result) & (op ^ result) & 0x80) != 0)
                n = (result >> 7) & 1
                z = int(result == 0)
                data.append({'a': a, 'operand': op, 'c_in': c,
                            'result': result, 'n': n, 'z': z, 'c': c_out, 'v': v})
    
    # Add zero oversampling (VGem's fix)
    zero_cases = [d for d in data if d['result'] == 0]
    data.extend(zero_cases * 9)  # 10x total
    
    print(f"Training samples: {len(data):,}")
    
    # Create model
    model = ALUOrgan(hidden_dim=512)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Tensors
    a_t = torch.tensor([d['a'] for d in data])
    op_t = torch.tensor([d['operand'] for d in data])
    c_t = torch.tensor([d['c_in'] for d in data])
    result_t = torch.tensor([d['result'] for d in data])
    n_t = torch.tensor([d['n'] for d in data], dtype=torch.float32)
    z_t = torch.tensor([d['z'] for d in data], dtype=torch.float32)
    co_t = torch.tensor([d['c'] for d in data], dtype=torch.float32)
    v_t = torch.tensor([d['v'] for d in data], dtype=torch.float32)
    
    batch_size = 2048
    best_acc = 0
    
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(data))
        total_loss = 0
        correct = 0
        
        for i in range(0, len(data) - batch_size, batch_size):
            idx = perm[i:i+batch_size]
            result_sor, n, z, c, v = model(a_t[idx], op_t[idx], c_t[idx])
            target_sor = soroban_encode(result_t[idx])
            
            loss = (F.binary_cross_entropy(result_sor, target_sor) +
                    F.binary_cross_entropy(n.squeeze(), n_t[idx]) +
                    F.binary_cross_entropy(z.squeeze(), z_t[idx]) * 3.0 +
                    F.binary_cross_entropy(c.squeeze(), co_t[idx]) +
                    F.binary_cross_entropy(v.squeeze(), v_t[idx]))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            pred = soroban_decode(result_sor)
            pred[z.squeeze() > 0.5] = 0
            correct += (pred == result_t[idx]).sum().item()
        
        acc = correct / len(data) * 100
        best_acc = max(best_acc, acc)
        print(f"Epoch {epoch+1:2d}/{epochs}: loss={total_loss/(len(data)//batch_size):.5f}, acc={acc:.4f}%")
        
        if acc >= target_acc:
            print(f"Target accuracy {target_acc}% reached!")
            break
    
    # Verify
    print("\nVerifying on exhaustive test set...")
    model.eval()
    errors = 0
    with torch.no_grad():
        for a in range(256):
            for op in range(256):
                for c_in in [0, 1]:
                    expected = (a + op + c_in) & 0xFF
                    pred = model.predict(a, op, c_in)
                    if pred['result'] != expected:
                        errors += 1
    
    print(f"Verification: {errors}/131072 errors")
    
    if errors == 0:
        print("✅ 100% ACCURACY ACHIEVED")
        # Save
        WEIGHTS_DIR.mkdir(exist_ok=True)
        torch.save(model.state_dict(), WEIGHTS_DIR / "alu.pt")
        print(f"Saved: {WEIGHTS_DIR / 'alu.pt'}")
    
    return model


# =============================================================================
# SHIFT ORGAN (Binary encoding)
# =============================================================================

class ShiftOrgan(nn.Module):
    """Neural SHIFT - ASL, LSR, ROL, ROR operations."""
    
    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        # Input: value(8) + c_in(1) + op_type(4) = 13
        self.net = nn.Sequential(
            nn.Linear(13, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 11),  # result(8) + n + z + c
            nn.Sigmoid(),
        )
    
    def forward(self, val, c_in, op_type):
        """
        val: (batch,) values [0-255]
        c_in: (batch,) carry in [0-1]
        op_type: (batch,) 0=ASL, 1=LSR, 2=ROL, 3=ROR
        """
        # Binary encode value
        val_bits = torch.zeros(val.shape[0], 8)
        for i in range(8):
            val_bits[:, i] = ((val >> i) & 1).float()
        
        # One-hot encode operation
        op_onehot = F.one_hot(op_type.long(), num_classes=4).float()
        
        x = torch.cat([val_bits, c_in.float().unsqueeze(1), op_onehot], dim=1)
        out = self.net(x)
        
        result_bits = out[:, :8]
        n = out[:, 8:9]
        z = out[:, 9:10]
        c = out[:, 10:11]
        
        return result_bits, n, z, c
    
    def predict(self, val: int, c_in: int, op: str) -> dict:
        op_map = {'ASL': 0, 'LSR': 1, 'ROL': 2, 'ROR': 3}
        self.eval()
        with torch.no_grad():
            result_bits, n, z, c = self(
                torch.tensor([val]), torch.tensor([c_in]), torch.tensor([op_map[op]])
            )
            # Decode result
            result = 0
            for i in range(8):
                if result_bits[0, i].item() > 0.5:
                    result |= (1 << i)
            return {
                'result': result,
                'n': int(n[0].item() > 0.5),
                'z': int(z[0].item() > 0.5),
                'c': int(c[0].item() > 0.5),
            }


def train_shift(epochs: int = 30) -> ShiftOrgan:
    """Train SHIFT organ."""
    print("=" * 60)
    print("TRAINING: SHIFT ORGAN (Binary)")
    print("=" * 60)
    
    # Generate exhaustive data
    data = generate_shift_data()
    print(f"Training samples: {len(data):,}")
    
    model = ShiftOrgan(hidden_dim=128)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Prepare data
    op_map = {'ASL': 0, 'LSR': 1, 'ROL': 2, 'ROR': 3}
    
    val_t = torch.tensor([d['val'] for d in data])
    c_in_t = torch.tensor([d.get('c_in', 0) for d in data])
    op_t = torch.tensor([op_map[d['op']] for d in data])
    result_t = torch.tensor([d['result'] for d in data])
    n_t = torch.tensor([d['n'] for d in data], dtype=torch.float32)
    z_t = torch.tensor([d['z'] for d in data], dtype=torch.float32)
    c_out_t = torch.tensor([d['c'] for d in data], dtype=torch.float32)
    
    # Target bits
    result_bits_t = torch.zeros(len(data), 8)
    for i, r in enumerate(result_t):
        for b in range(8):
            result_bits_t[i, b] = ((r >> b) & 1).float()
    
    batch_size = 256
    
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(data))
        total_loss = 0
        correct = 0
        
        for i in range(0, len(data) - batch_size, batch_size):
            idx = perm[i:i+batch_size]
            
            result_bits, n, z, c = model(val_t[idx], c_in_t[idx], op_t[idx])
            
            loss = (F.binary_cross_entropy(result_bits, result_bits_t[idx]) +
                    F.binary_cross_entropy(n.squeeze(), n_t[idx]) +
                    F.binary_cross_entropy(z.squeeze(), z_t[idx]) * 2.0 +
                    F.binary_cross_entropy(c.squeeze(), c_out_t[idx]))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            # Accuracy
            pred_result = torch.zeros(len(idx), dtype=torch.long)
            for b in range(8):
                pred_result += ((result_bits[:, b] > 0.5).long() << b)
            correct += (pred_result == result_t[idx]).sum().item()
        
        acc = correct / len(data) * 100
        print(f"Epoch {epoch+1:2d}/{epochs}: loss={total_loss/(len(data)//batch_size):.5f}, acc={acc:.2f}%")
        
        if acc >= 99.99:
            break
    
    # Verify
    print("\nVerifying...")
    model.eval()
    errors = 0
    for d in data:
        pred = model.predict(d['val'], d.get('c_in', 0), d['op'])
        if pred['result'] != d['result']:
            errors += 1
    
    print(f"Verification: {errors}/{len(data)} errors")
    
    if errors == 0:
        print("✅ 100% ACCURACY ACHIEVED")
        WEIGHTS_DIR.mkdir(exist_ok=True)
        torch.save(model.state_dict(), WEIGHTS_DIR / "shift.pt")
        print(f"Saved: {WEIGHTS_DIR / 'shift.pt'}")
    
    return model


# =============================================================================
# LOGIC ORGAN (Binary encoding)
# =============================================================================

class LogicOrgan(nn.Module):
    """Neural LOGIC - AND, ORA, EOR, BIT operations."""
    
    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        # Input: a(8) + operand(8) + op_type(4) = 20
        self.net = nn.Sequential(
            nn.Linear(20, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 11),  # result(8) + n + z + v
            nn.Sigmoid(),
        )
    
    def forward(self, a, operand, op_type):
        # Binary encode
        a_bits = torch.zeros(a.shape[0], 8)
        op_bits = torch.zeros(operand.shape[0], 8)
        for i in range(8):
            a_bits[:, i] = ((a >> i) & 1).float()
            op_bits[:, i] = ((operand >> i) & 1).float()
        
        op_onehot = F.one_hot(op_type.long(), num_classes=4).float()
        x = torch.cat([a_bits, op_bits, op_onehot], dim=1)
        out = self.net(x)
        
        return out[:, :8], out[:, 8:9], out[:, 9:10], out[:, 10:11]
    
    def predict(self, a: int, operand: int, op: str) -> dict:
        op_map = {'AND': 0, 'ORA': 1, 'EOR': 2, 'BIT': 3}
        self.eval()
        with torch.no_grad():
            result_bits, n, z, v = self(
                torch.tensor([a]), torch.tensor([operand]), torch.tensor([op_map[op]])
            )
            result = 0
            for i in range(8):
                if result_bits[0, i].item() > 0.5:
                    result |= (1 << i)
            return {
                'result': result,
                'n': int(n[0].item() > 0.5),
                'z': int(z[0].item() > 0.5),
                'v': int(v[0].item() > 0.5),
            }


def train_logic(epochs: int = 30) -> LogicOrgan:
    """Train LOGIC organ."""
    print("=" * 60)
    print("TRAINING: LOGIC ORGAN (Binary)")
    print("=" * 60)
    
    data = generate_logic_data(50000)
    print(f"Training samples: {len(data):,}")
    
    model = LogicOrgan(hidden_dim=128)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    op_map = {'AND': 0, 'ORA': 1, 'EOR': 2, 'BIT': 3}
    
    a_t = torch.tensor([d['a'] for d in data])
    op_t = torch.tensor([d['operand'] for d in data])
    type_t = torch.tensor([op_map[d['op']] for d in data])
    result_t = torch.tensor([d['result'] for d in data])
    n_t = torch.tensor([d['n'] for d in data], dtype=torch.float32)
    z_t = torch.tensor([d['z'] for d in data], dtype=torch.float32)
    v_t = torch.tensor([d.get('v', 0) for d in data], dtype=torch.float32)
    
    result_bits_t = torch.zeros(len(data), 8)
    for i, r in enumerate(result_t):
        for b in range(8):
            result_bits_t[i, b] = ((r >> b) & 1).float()
    
    batch_size = 512
    
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(data))
        total_loss = 0
        correct = 0
        
        for i in range(0, len(data) - batch_size, batch_size):
            idx = perm[i:i+batch_size]
            result_bits, n, z, v = model(a_t[idx], op_t[idx], type_t[idx])
            
            loss = (F.binary_cross_entropy(result_bits, result_bits_t[idx]) +
                    F.binary_cross_entropy(n.squeeze(), n_t[idx]) +
                    F.binary_cross_entropy(z.squeeze(), z_t[idx]) * 2.0 +
                    F.binary_cross_entropy(v.squeeze(), v_t[idx]))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            pred_result = torch.zeros(len(idx), dtype=torch.long)
            for b in range(8):
                pred_result += ((result_bits[:, b] > 0.5).long() << b)
            correct += (pred_result == result_t[idx]).sum().item()
        
        acc = correct / len(data) * 100
        print(f"Epoch {epoch+1:2d}/{epochs}: loss={total_loss/(len(data)//batch_size):.5f}, acc={acc:.2f}%")
        
        if acc >= 99.99:
            break
    
    # Save
    WEIGHTS_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_DIR / "logic.pt")
    print(f"Saved: {WEIGHTS_DIR / 'logic.pt'}")
    
    return model


# =============================================================================
# MAIN
# =============================================================================

def verify_all():
    """Verify all trained organs."""
    print("=" * 60)
    print("VERIFYING ALL ORGANS")
    print("=" * 60)
    
    results = {}
    
    # ALU
    if (WEIGHTS_DIR / "alu.pt").exists():
        print("\nALU:")
        model = ALUOrgan(hidden_dim=512)
        model.load_state_dict(torch.load(WEIGHTS_DIR / "alu.pt"))
        model.eval()
        
        errors = 0
        for a in range(256):
            for op in range(256):
                for c in [0, 1]:
                    expected = (a + op + c) & 0xFF
                    pred = model.predict(a, op, c)
                    if pred['result'] != expected:
                        errors += 1
        
        acc = (131072 - errors) / 131072 * 100
        results['ALU'] = acc
        print(f"  Accuracy: {acc:.4f}% ({errors} errors)")
    
    # Add other organs here as they're trained
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for organ, acc in results.items():
        status = "✅" if acc >= 99.99 else "❌"
        print(f"  {organ}: {acc:.2f}% {status}")


def main():
    parser = argparse.ArgumentParser(description="Train Neural 6502 Organs")
    parser.add_argument("--organ", type=str, choices=["alu", "shift", "logic", "all"],
                       default="all", help="Which organ to train")
    parser.add_argument("--verify", action="store_true", help="Verify trained organs")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    
    args = parser.parse_args()
    
    if args.verify:
        verify_all()
        return
    
    if args.organ in ["alu", "all"]:
        train_alu(epochs=args.epochs)
    
    if args.organ in ["shift", "all"]:
        train_shift(epochs=args.epochs)
    
    if args.organ in ["logic", "all"]:
        train_logic(epochs=args.epochs)
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    verify_all()


if __name__ == "__main__":
    main()
