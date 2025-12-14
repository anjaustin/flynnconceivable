"""
Training Data Generation - Ground Truth Functions

VGem's fixes applied:
- 50% C_in=1 for ALU (not random)
- Edge case oversampling: 0x00, 0xFF, wraparounds
- Dedicated flag outputs (Z flag trap fix)
"""

import torch
import random
from typing import Dict, List, Tuple


# =============================================================================
# ALU Ground Truth (ADC, SBC, CMP)
# =============================================================================

def adc_truth(a: int, operand: int, c_in: int) -> Dict:
    """ADC: A + operand + C -> result, NVZC"""
    result_full = a + operand + c_in
    result = result_full & 0xFF
    c_out = int(result_full > 255)
    
    # Overflow: sign of inputs same, sign of result different
    v = int(((a ^ result) & (operand ^ result) & 0x80) != 0)
    n = (result >> 7) & 1
    z = int(result == 0)
    
    return {
        'a': a, 'operand': operand, 'c_in': c_in,
        'result': result, 'n': n, 'z': z, 'c': c_out, 'v': v
    }


def sbc_truth(a: int, operand: int, c_in: int) -> Dict:
    """SBC: A - operand - (1-C) = A + ~operand + C"""
    return adc_truth(a, operand ^ 0xFF, c_in)


def cmp_truth(reg: int, operand: int) -> Dict:
    """CMP/CPX/CPY: reg - operand (don't store result)"""
    result = (reg - operand) & 0xFF
    c = int(reg >= operand)
    n = (result >> 7) & 1
    z = int(reg == operand)
    return {'n': n, 'z': z, 'c': c}


def generate_alu_data(n_samples: int = 200000) -> List[Dict]:
    """
    Generate ALU training data with VGem's fixes:
    - 50% C_in=1 (not random)
    - Edge case oversampling
    """
    data = []
    
    # Edge cases first (oversample)
    edge_values = [0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF]
    for a in edge_values:
        for op in edge_values:
            for c in [0, 1]:
                data.append(adc_truth(a, op, c))
    
    # Wraparound cases
    for a in range(256):
        # a + op + c = 256 (exact wraparound)
        for c in [0, 1]:
            op = (256 - a - c) & 0xFF
            data.append(adc_truth(a, op, c))
    
    # Random samples with 50% C_in=1
    remaining = n_samples - len(data)
    for i in range(remaining):
        a = random.randint(0, 255)
        op = random.randint(0, 255)
        c = i % 2  # Alternating ensures exactly 50%
        data.append(adc_truth(a, op, c))
    
    random.shuffle(data)
    return data


# =============================================================================
# SHIFT Ground Truth (ASL, LSR, ROL, ROR)
# =============================================================================

def asl_truth(val: int) -> Dict:
    """ASL: Shift left, bit 7 -> C"""
    c = (val >> 7) & 1
    result = (val << 1) & 0xFF
    n = (result >> 7) & 1
    z = int(result == 0)
    return {'val': val, 'result': result, 'n': n, 'z': z, 'c': c, 'op': 'ASL'}


def lsr_truth(val: int) -> Dict:
    """LSR: Shift right, bit 0 -> C"""
    c = val & 1
    result = val >> 1
    n = 0  # Always 0 after right shift
    z = int(result == 0)
    return {'val': val, 'result': result, 'n': n, 'z': z, 'c': c, 'op': 'LSR'}


def rol_truth(val: int, c_in: int) -> Dict:
    """ROL: Rotate left through carry"""
    c_out = (val >> 7) & 1
    result = ((val << 1) | c_in) & 0xFF
    n = (result >> 7) & 1
    z = int(result == 0)
    return {'val': val, 'c_in': c_in, 'result': result, 'n': n, 'z': z, 'c': c_out, 'op': 'ROL'}


def ror_truth(val: int, c_in: int) -> Dict:
    """ROR: Rotate right through carry"""
    c_out = val & 1
    result = (val >> 1) | (c_in << 7)
    n = (result >> 7) & 1
    z = int(result == 0)
    return {'val': val, 'c_in': c_in, 'result': result, 'n': n, 'z': z, 'c': c_out, 'op': 'ROR'}


def generate_shift_data() -> List[Dict]:
    """Generate all possible shift operations (exhaustive)."""
    data = []
    
    for val in range(256):
        data.append(asl_truth(val))
        data.append(lsr_truth(val))
        for c in [0, 1]:
            data.append(rol_truth(val, c))
            data.append(ror_truth(val, c))
    
    return data  # 256 + 256 + 512 + 512 = 1536 samples (exhaustive)


# =============================================================================
# LOGIC Ground Truth (AND, ORA, EOR, BIT)
# =============================================================================

def and_truth(a: int, operand: int) -> Dict:
    result = a & operand
    n = (result >> 7) & 1
    z = int(result == 0)
    return {'a': a, 'operand': operand, 'result': result, 'n': n, 'z': z, 'op': 'AND'}


def ora_truth(a: int, operand: int) -> Dict:
    result = a | operand
    n = (result >> 7) & 1
    z = int(result == 0)
    return {'a': a, 'operand': operand, 'result': result, 'n': n, 'z': z, 'op': 'ORA'}


def eor_truth(a: int, operand: int) -> Dict:
    result = a ^ operand
    n = (result >> 7) & 1
    z = int(result == 0)
    return {'a': a, 'operand': operand, 'result': result, 'n': n, 'z': z, 'op': 'EOR'}


def bit_truth(a: int, operand: int) -> Dict:
    """BIT: A & operand (don't store), N=op[7], V=op[6], Z=(A&op)==0"""
    result = a & operand
    n = (operand >> 7) & 1  # From operand, not result!
    v = (operand >> 6) & 1  # From operand
    z = int(result == 0)
    return {'a': a, 'operand': operand, 'n': n, 'z': z, 'v': v, 'op': 'BIT'}


def generate_logic_data(n_samples: int = 50000) -> List[Dict]:
    """Generate logic operation training data."""
    data = []
    
    # Exhaustive for small sample (all 65536 combinations per op)
    for a in range(256):
        for op in range(256):
            data.append(and_truth(a, op))
            data.append(ora_truth(a, op))
            data.append(eor_truth(a, op))
    
    # Subsample if too large
    if len(data) > n_samples:
        data = random.sample(data, n_samples)
    
    return data


# =============================================================================
# TRANSFER Ground Truth (TAX, TXA, TAY, TYA, TSX, TXS)
# =============================================================================

def transfer_truth(src: int, affects_flags: bool = True) -> Dict:
    """Transfer: dst = src, update N/Z (except TXS)"""
    n = (src >> 7) & 1 if affects_flags else None
    z = int(src == 0) if affects_flags else None
    return {'src': src, 'dst': src, 'n': n, 'z': z}


def generate_transfer_data() -> List[Dict]:
    """Generate transfer training data (exhaustive)."""
    data = []
    for val in range(256):
        # TAX, TXA, TAY, TYA, TSX affect flags
        data.append({**transfer_truth(val, True), 'op': 'TAX'})
        data.append({**transfer_truth(val, True), 'op': 'TXA'})
        data.append({**transfer_truth(val, True), 'op': 'TAY'})
        data.append({**transfer_truth(val, True), 'op': 'TYA'})
        data.append({**transfer_truth(val, True), 'op': 'TSX'})
        # TXS does NOT affect flags
        data.append({**transfer_truth(val, False), 'op': 'TXS'})
    return data


# =============================================================================
# INCDEC Ground Truth (INX, DEX, INY, DEY, INC, DEC)
# =============================================================================

def inc_truth(val: int) -> Dict:
    result = (val + 1) & 0xFF
    n = (result >> 7) & 1
    z = int(result == 0)
    return {'val': val, 'result': result, 'n': n, 'z': z}


def dec_truth(val: int) -> Dict:
    result = (val - 1) & 0xFF
    n = (result >> 7) & 1
    z = int(result == 0)
    return {'val': val, 'result': result, 'n': n, 'z': z}


def generate_incdec_data() -> List[Dict]:
    """Generate inc/dec training data (exhaustive)."""
    data = []
    for val in range(256):
        data.append({**inc_truth(val), 'op': 'INC'})
        data.append({**dec_truth(val), 'op': 'DEC'})
    return data


# =============================================================================
# FLAGS Ground Truth (CLC, SEC, CLI, SEI, CLV, CLD, SED)
# =============================================================================

FLAG_OPS = {
    'CLC': lambda p: p & 0xFE,  # Clear C (bit 0)
    'SEC': lambda p: p | 0x01,  # Set C
    'CLI': lambda p: p & 0xFB,  # Clear I (bit 2)
    'SEI': lambda p: p | 0x04,  # Set I
    'CLV': lambda p: p & 0xBF,  # Clear V (bit 6)
    'CLD': lambda p: p & 0xF7,  # Clear D (bit 3)
    'SED': lambda p: p | 0x08,  # Set D
}


def generate_flags_data() -> List[Dict]:
    """Generate flag manipulation training data (exhaustive)."""
    data = []
    for p in range(256):
        for op_name, op_fn in FLAG_OPS.items():
            data.append({'p_in': p, 'p_out': op_fn(p), 'op': op_name})
    return data


# =============================================================================
# BRANCH Ground Truth (BEQ, BNE, BCS, BCC, BMI, BPL, BVS, BVC)
# =============================================================================

BRANCH_CONDITIONS = {
    'BEQ': lambda p: (p >> 1) & 1,      # Z == 1
    'BNE': lambda p: 1 - ((p >> 1) & 1), # Z == 0
    'BCS': lambda p: p & 1,              # C == 1
    'BCC': lambda p: 1 - (p & 1),        # C == 0
    'BMI': lambda p: (p >> 7) & 1,       # N == 1
    'BPL': lambda p: 1 - ((p >> 7) & 1), # N == 0
    'BVS': lambda p: (p >> 6) & 1,       # V == 1
    'BVC': lambda p: 1 - ((p >> 6) & 1), # V == 0
}


def generate_branch_data() -> List[Dict]:
    """Generate branch training data (exhaustive)."""
    data = []
    for p in range(256):
        for op_name, condition_fn in BRANCH_CONDITIONS.items():
            taken = condition_fn(p)
            data.append({'p': p, 'taken': taken, 'op': op_name})
    return data


# =============================================================================
# LOAD Ground Truth (LDA, LDX, LDY)
# =============================================================================

def generate_load_data() -> List[Dict]:
    """Generate load training data (exhaustive)."""
    data = []
    for val in range(256):
        n = (val >> 7) & 1
        z = int(val == 0)
        data.append({'val': val, 'n': n, 'z': z})
    return data
