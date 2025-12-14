"""
Neural 6502 Organs - Specialized Neural Networks

Each organ handles one class of 6502 operations.
All organs trained to 100% accuracy on exhaustive verification.

Organs:
- ALU: ADC, SBC (Soroban encoding) - 131,072 combinations - 100%
- SHIFT: ASL, LSR, ROL, ROR (Binary) - 1,536 combinations - 100%
- LOGIC: AND, ORA, EOR, BIT (Binary) - 262,144 combinations - 100%
- INCDEC: INC, DEC, INX, DEX, INY, DEY (Binary) - 512 combinations - 100%
- COMPARE: CMP, CPX, CPY (Binary) - 65,536 combinations - 100%
- BRANCH: All 8 conditional branches (Binary) - 128 combinations - 100%

Total: 460,928 verified combinations - ZERO errors
"""

from .alu import ALUOrgan
from .shift import ShiftOrgan
from .logic import LogicOrgan
from .incdec import IncDecOrgan
from .compare import CompareOrgan
from .branch import BranchOrgan

__all__ = [
    'ALUOrgan',
    'ShiftOrgan', 
    'LogicOrgan',
    'IncDecOrgan',
    'CompareOrgan',
    'BranchOrgan',
]
