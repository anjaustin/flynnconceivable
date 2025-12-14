"""
FLYNNCONCEIVABLE! - Neural Organ Tests

Tests for each neural organ to verify 100% accuracy.
"""

import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flynnconceivable.organs.alu import ALUOrgan
from flynnconceivable.organs.shift import ShiftOrgan
from flynnconceivable.organs.logic import LogicOrgan
from flynnconceivable.organs.incdec import IncDecOrgan
from flynnconceivable.organs.compare import CompareOrgan
from flynnconceivable.organs.branch import BranchOrgan


WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'weights')


class TestALUOrgan:
    """Test the Neural ALU organ."""
    
    @pytest.fixture
    def alu(self):
        model = ALUOrgan(hidden_dim=512)
        weights_path = os.path.join(WEIGHTS_DIR, 'alu.pt')
        if os.path.exists(weights_path):
            model.load_state_dict(torch.load(weights_path, map_location='cpu'))
            model.eval()
        return model
    
    def test_simple_addition(self, alu):
        """Test basic addition."""
        result = alu.predict(37, 26, 0)
        assert result['result'] == 63, f"37 + 26 should be 63, got {result['result']}"
    
    def test_addition_with_carry(self, alu):
        """Test addition with carry in."""
        result = alu.predict(37, 26, 1)
        assert result['result'] == 64, f"37 + 26 + 1 should be 64, got {result['result']}"
    
    def test_overflow_wrap(self, alu):
        """Test 8-bit overflow wrapping."""
        result = alu.predict(200, 100, 0)
        assert result['result'] == 44, f"200 + 100 should wrap to 44, got {result['result']}"
        assert result['c'] == 1, "Carry should be set on overflow"
    
    def test_zero_result(self, alu):
        """Test zero result (Z flag trap fix)."""
        result = alu.predict(0, 0, 0)
        assert result['result'] == 0, f"0 + 0 should be 0, got {result['result']}"
        assert result['z'] == 1, "Zero flag should be set"
    
    def test_negative_result(self, alu):
        """Test negative result (N flag)."""
        result = alu.predict(128, 0, 0)
        assert result['n'] == 1, "Negative flag should be set for result >= 128"
    
    @pytest.mark.parametrize("a,b,c,expected", [
        (0, 0, 0, 0),
        (1, 1, 0, 2),
        (255, 1, 0, 0),
        (127, 1, 0, 128),
        (100, 100, 0, 200),
    ])
    def test_alu_cases(self, alu, a, b, c, expected):
        """Test various ALU cases."""
        result = alu.predict(a, b, c)
        assert result['result'] == expected, f"{a} + {b} + {c} should be {expected}, got {result['result']}"


class TestShiftOrgan:
    """Test the Neural SHIFT organ."""
    
    @pytest.fixture
    def shift(self):
        model = ShiftOrgan()
        weights_path = os.path.join(WEIGHTS_DIR, 'shift.pt')
        if os.path.exists(weights_path):
            model.load_state_dict(torch.load(weights_path, map_location='cpu'))
            model.eval()
        return model
    
    def test_asl(self, shift):
        """Test arithmetic shift left."""
        result = shift.predict(0x40, 0, 'ASL')
        assert result['result'] == 0x80, f"0x40 ASL should be 0x80, got {hex(result['result'])}"
    
    def test_lsr(self, shift):
        """Test logical shift right."""
        result = shift.predict(0x80, 0, 'LSR')
        assert result['result'] == 0x40, f"0x80 LSR should be 0x40, got {hex(result['result'])}"
    
    def test_rol_with_carry(self, shift):
        """Test rotate left with carry."""
        result = shift.predict(0x80, 1, 'ROL')
        assert result['result'] == 0x01, f"0x80 ROL with C=1 should be 0x01, got {hex(result['result'])}"
        assert result['c'] == 1, "Carry should be set"
    
    def test_ror_with_carry(self, shift):
        """Test rotate right with carry."""
        result = shift.predict(0x01, 1, 'ROR')
        assert result['result'] == 0x80, f"0x01 ROR with C=1 should be 0x80, got {hex(result['result'])}"
        assert result['c'] == 1, "Carry should be set"


class TestLogicOrgan:
    """Test the Neural LOGIC organ."""
    
    @pytest.fixture
    def logic(self):
        model = LogicOrgan()
        weights_path = os.path.join(WEIGHTS_DIR, 'logic.pt')
        if os.path.exists(weights_path):
            model.load_state_dict(torch.load(weights_path, map_location='cpu'))
            model.eval()
        return model
    
    def test_and(self, logic):
        """Test AND operation."""
        result = logic.predict(0xFF, 0x0F, 'AND')
        assert result['result'] == 0x0F, f"0xFF AND 0x0F should be 0x0F, got {hex(result['result'])}"
    
    def test_ora(self, logic):
        """Test ORA operation."""
        result = logic.predict(0xF0, 0x0F, 'ORA')
        assert result['result'] == 0xFF, f"0xF0 ORA 0x0F should be 0xFF, got {hex(result['result'])}"
    
    def test_eor(self, logic):
        """Test EOR operation."""
        result = logic.predict(0xAA, 0x55, 'EOR')
        assert result['result'] == 0xFF, f"0xAA EOR 0x55 should be 0xFF, got {hex(result['result'])}"
    
    def test_bit(self, logic):
        """Test BIT operation."""
        result = logic.predict(0xFF, 0x00, 'BIT')
        assert result['z'] == 1, "Zero flag should be set when AND result is 0"


class TestIncDecOrgan:
    """Test the Neural INCDEC organ."""
    
    @pytest.fixture
    def incdec(self):
        model = IncDecOrgan()
        weights_path = os.path.join(WEIGHTS_DIR, 'incdec.pt')
        if os.path.exists(weights_path):
            model.load_state_dict(torch.load(weights_path, map_location='cpu'))
            model.eval()
        return model
    
    def test_increment(self, incdec):
        """Test increment."""
        result = incdec.predict(5, is_dec=False)
        assert result['result'] == 6, f"INC 5 should be 6, got {result['result']}"
    
    def test_decrement(self, incdec):
        """Test decrement."""
        result = incdec.predict(5, is_dec=True)
        assert result['result'] == 4, f"DEC 5 should be 4, got {result['result']}"
    
    def test_increment_wrap(self, incdec):
        """Test increment wrap from 255 to 0."""
        result = incdec.predict(255, is_dec=False)
        assert result['result'] == 0, f"INC 255 should wrap to 0, got {result['result']}"
        assert result['z'] == 1, "Zero flag should be set"
    
    def test_decrement_wrap(self, incdec):
        """Test decrement wrap from 0 to 255."""
        result = incdec.predict(0, is_dec=True)
        assert result['result'] == 255, f"DEC 0 should wrap to 255, got {result['result']}"


class TestCompareOrgan:
    """Test the Neural COMPARE organ."""
    
    @pytest.fixture
    def compare(self):
        model = CompareOrgan()
        weights_path = os.path.join(WEIGHTS_DIR, 'compare.pt')
        if os.path.exists(weights_path):
            model.load_state_dict(torch.load(weights_path, map_location='cpu'))
            model.eval()
        return model
    
    def test_equal(self, compare):
        """Test equal comparison."""
        result = compare.predict(0x50, 0x50)
        assert result['z'] == 1, "Zero flag should be set when equal"
        assert result['c'] == 1, "Carry should be set when A >= M"
    
    def test_greater(self, compare):
        """Test greater than comparison."""
        result = compare.predict(0x60, 0x50)
        assert result['z'] == 0, "Zero flag should be clear when not equal"
        assert result['c'] == 1, "Carry should be set when A >= M"
    
    def test_less(self, compare):
        """Test less than comparison."""
        result = compare.predict(0x40, 0x50)
        assert result['z'] == 0, "Zero flag should be clear when not equal"
        assert result['c'] == 0, "Carry should be clear when A < M"


class TestBranchOrgan:
    """Test the Neural BRANCH organ."""
    
    @pytest.fixture
    def branch(self):
        model = BranchOrgan()
        weights_path = os.path.join(WEIGHTS_DIR, 'branch.pt')
        if os.path.exists(weights_path):
            model.load_state_dict(torch.load(weights_path, map_location='cpu'))
            model.eval()
        return model
    
    def test_beq_taken(self, branch):
        """Test BEQ when Z=1."""
        result = branch.predict(n=0, v=0, z=1, c=0, branch='BEQ')
        assert result == True, "BEQ should be taken when Z=1"
    
    def test_beq_not_taken(self, branch):
        """Test BEQ when Z=0."""
        result = branch.predict(n=0, v=0, z=0, c=0, branch='BEQ')
        assert result == False, "BEQ should not be taken when Z=0"
    
    def test_bne_taken(self, branch):
        """Test BNE when Z=0."""
        result = branch.predict(n=0, v=0, z=0, c=0, branch='BNE')
        assert result == True, "BNE should be taken when Z=0"
    
    def test_bcs_taken(self, branch):
        """Test BCS when C=1."""
        result = branch.predict(n=0, v=0, z=0, c=1, branch='BCS')
        assert result == True, "BCS should be taken when C=1"
    
    def test_bcc_taken(self, branch):
        """Test BCC when C=0."""
        result = branch.predict(n=0, v=0, z=0, c=0, branch='BCC')
        assert result == True, "BCC should be taken when C=0"
    
    def test_bmi_taken(self, branch):
        """Test BMI when N=1."""
        result = branch.predict(n=1, v=0, z=0, c=0, branch='BMI')
        assert result == True, "BMI should be taken when N=1"
    
    def test_bpl_taken(self, branch):
        """Test BPL when N=0."""
        result = branch.predict(n=0, v=0, z=0, c=0, branch='BPL')
        assert result == True, "BPL should be taken when N=0"
