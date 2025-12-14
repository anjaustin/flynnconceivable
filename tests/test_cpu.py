"""
FLYNNCONCEIVABLE! - CPU Integration Tests

Tests for the full Neural 6502 CPU.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flynnconceivable.cpu import CPU


WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'weights')


class TestCPUBasic:
    """Basic CPU functionality tests."""
    
    @pytest.fixture
    def cpu(self):
        return CPU(weights_dir=WEIGHTS_DIR)
    
    def test_load_program(self, cpu):
        """Test loading a program."""
        program = [0xA9, 0x42, 0x00]  # LDA #$42, BRK
        cpu.load(program)
        assert cpu.PC == 0x0200, "PC should be at load address"
        assert cpu.memory.read(0x0200) == 0xA9, "Program should be in memory"
    
    def test_lda_immediate(self, cpu):
        """Test LDA immediate."""
        cpu.load([0xA9, 0x42, 0x00])
        cpu.run()
        assert cpu.A == 0x42, f"A should be 0x42, got {hex(cpu.A)}"
    
    def test_ldx_immediate(self, cpu):
        """Test LDX immediate."""
        cpu.load([0xA2, 0x10, 0x00])
        cpu.run()
        assert cpu.X == 0x10, f"X should be 0x10, got {hex(cpu.X)}"
    
    def test_ldy_immediate(self, cpu):
        """Test LDY immediate."""
        cpu.load([0xA0, 0x20, 0x00])
        cpu.run()
        assert cpu.Y == 0x20, f"Y should be 0x20, got {hex(cpu.Y)}"


class TestCPUArithmetic:
    """CPU arithmetic tests (Neural ALU)."""
    
    @pytest.fixture
    def cpu(self):
        return CPU(weights_dir=WEIGHTS_DIR)
    
    def test_adc_simple(self, cpu):
        """Test simple addition."""
        cpu.load([0xA9, 0x25, 0x18, 0x69, 0x1A, 0x00])  # LDA #$25, CLC, ADC #$1A
        cpu.run()
        assert cpu.A == 63, f"37 + 26 should be 63, got {cpu.A}"
    
    def test_adc_with_carry(self, cpu):
        """Test addition with carry."""
        cpu.load([0xA9, 0x25, 0x38, 0x69, 0x1A, 0x00])  # LDA #$25, SEC, ADC #$1A
        cpu.run()
        assert cpu.A == 64, f"37 + 26 + 1 should be 64, got {cpu.A}"
    
    def test_adc_overflow(self, cpu):
        """Test addition with overflow."""
        cpu.load([0xA9, 0xC8, 0x18, 0x69, 0x64, 0x00])  # LDA #200, CLC, ADC #100
        cpu.run()
        assert cpu.A == 44, f"200 + 100 should wrap to 44, got {cpu.A}"
        assert cpu.get_flag('C') == 1, "Carry should be set"
    
    def test_sbc_simple(self, cpu):
        """Test simple subtraction."""
        cpu.load([0xA9, 0x3F, 0x38, 0xE9, 0x1A, 0x00])  # LDA #63, SEC, SBC #26
        cpu.run()
        assert cpu.A == 37, f"63 - 26 should be 37, got {cpu.A}"


class TestCPULogic:
    """CPU logic tests (Neural LOGIC)."""
    
    @pytest.fixture
    def cpu(self):
        return CPU(weights_dir=WEIGHTS_DIR)
    
    def test_and(self, cpu):
        """Test AND operation."""
        cpu.load([0xA9, 0xFF, 0x29, 0x0F, 0x00])  # LDA #$FF, AND #$0F
        cpu.run()
        assert cpu.A == 0x0F, f"0xFF AND 0x0F should be 0x0F, got {hex(cpu.A)}"
    
    def test_ora(self, cpu):
        """Test ORA operation."""
        cpu.load([0xA9, 0xF0, 0x09, 0x0F, 0x00])  # LDA #$F0, ORA #$0F
        cpu.run()
        assert cpu.A == 0xFF, f"0xF0 ORA 0x0F should be 0xFF, got {hex(cpu.A)}"
    
    def test_eor(self, cpu):
        """Test EOR operation."""
        cpu.load([0xA9, 0xAA, 0x49, 0x55, 0x00])  # LDA #$AA, EOR #$55
        cpu.run()
        assert cpu.A == 0xFF, f"0xAA EOR 0x55 should be 0xFF, got {hex(cpu.A)}"


class TestCPUShift:
    """CPU shift tests (Neural SHIFT)."""
    
    @pytest.fixture
    def cpu(self):
        return CPU(weights_dir=WEIGHTS_DIR)
    
    def test_asl_accumulator(self, cpu):
        """Test ASL accumulator."""
        cpu.load([0xA9, 0x40, 0x0A, 0x00])  # LDA #$40, ASL A
        cpu.run()
        assert cpu.A == 0x80, f"0x40 ASL should be 0x80, got {hex(cpu.A)}"
    
    def test_lsr_accumulator(self, cpu):
        """Test LSR accumulator."""
        cpu.load([0xA9, 0x80, 0x4A, 0x00])  # LDA #$80, LSR A
        cpu.run()
        assert cpu.A == 0x40, f"0x80 LSR should be 0x40, got {hex(cpu.A)}"
    
    def test_multiple_shifts(self, cpu):
        """Test multiple shifts (multiply by 8)."""
        cpu.load([0xA9, 0x01, 0x0A, 0x0A, 0x0A, 0x00])  # LDA #1, ASL, ASL, ASL
        cpu.run()
        assert cpu.A == 8, f"1 << 3 should be 8, got {cpu.A}"


class TestCPUIncDec:
    """CPU increment/decrement tests (Neural INCDEC)."""
    
    @pytest.fixture
    def cpu(self):
        return CPU(weights_dir=WEIGHTS_DIR)
    
    def test_inx(self, cpu):
        """Test INX."""
        cpu.load([0xA2, 0x05, 0xE8, 0xE8, 0x00])  # LDX #5, INX, INX
        cpu.run()
        assert cpu.X == 7, f"5 + 2 should be 7, got {cpu.X}"
    
    def test_dex(self, cpu):
        """Test DEX."""
        cpu.load([0xA2, 0x05, 0xCA, 0xCA, 0x00])  # LDX #5, DEX, DEX
        cpu.run()
        assert cpu.X == 3, f"5 - 2 should be 3, got {cpu.X}"
    
    def test_iny(self, cpu):
        """Test INY."""
        cpu.load([0xA0, 0x10, 0xC8, 0x00])  # LDY #16, INY
        cpu.run()
        assert cpu.Y == 17, f"16 + 1 should be 17, got {cpu.Y}"
    
    def test_dey(self, cpu):
        """Test DEY."""
        cpu.load([0xA0, 0x10, 0x88, 0x88, 0x88, 0x00])  # LDY #16, DEY, DEY, DEY
        cpu.run()
        assert cpu.Y == 13, f"16 - 3 should be 13, got {cpu.Y}"
    
    def test_inc_memory(self, cpu):
        """Test INC memory."""
        cpu.load([0xA9, 0x42, 0x85, 0x50, 0xE6, 0x50, 0xE6, 0x50, 0x00])
        cpu.run()
        assert cpu.memory.read(0x50) == 0x44, f"0x42 + 2 should be 0x44"


class TestCPUBranch:
    """CPU branch tests (Neural BRANCH + COMPARE)."""
    
    @pytest.fixture
    def cpu(self):
        return CPU(weights_dir=WEIGHTS_DIR)
    
    def test_bne_taken(self, cpu):
        """Test BNE taken."""
        # LDX #3, DEX, BNE -3 (loop until X=0)
        cpu.load([0xA2, 0x03, 0xCA, 0xD0, 0xFD, 0x00])
        cpu.run()
        assert cpu.X == 0, f"X should be 0 after loop, got {cpu.X}"
    
    def test_beq_taken(self, cpu):
        """Test BEQ taken."""
        # LDA #0, BEQ +2, LDA #$FF, BRK
        cpu.load([0xA9, 0x00, 0xF0, 0x02, 0xA9, 0xFF, 0x00])
        cpu.run()
        assert cpu.A == 0, "BEQ should skip LDA #$FF"
    
    def test_cmp_equal(self, cpu):
        """Test CMP equal."""
        cpu.load([0xA9, 0x50, 0xC9, 0x50, 0x00])  # LDA #$50, CMP #$50
        cpu.run()
        assert cpu.get_flag('Z') == 1, "Z flag should be set when equal"
        assert cpu.get_flag('C') == 1, "C flag should be set when A >= M"


class TestCPUIntegration:
    """Full integration tests."""
    
    @pytest.fixture
    def cpu(self):
        return CPU(weights_dir=WEIGHTS_DIR)
    
    def test_fibonacci(self, cpu):
        """Test Fibonacci sequence computation."""
        program = [
            0xA9, 0x01,  # LDA #1
            0x85, 0x00,  # STA $00
            0x85, 0x01,  # STA $01
            0xA2, 0x0A,  # LDX #10
            # LOOP:
            0x18,        # CLC
            0xA5, 0x00,  # LDA $00
            0x65, 0x01,  # ADC $01
            0xA8,        # TAY
            0xA5, 0x01,  # LDA $01
            0x85, 0x00,  # STA $00
            0x84, 0x01,  # STY $01
            0xCA,        # DEX
            0xD0, 0xF2,  # BNE LOOP
            0x00,        # BRK
        ]
        cpu.load(program)
        cpu.run()
        result = cpu.memory.read(0x01)
        assert result == 144, f"Fibonacci(10) should be 144, got {result}"
    
    def test_multiply_7x13(self, cpu):
        """Test multiplication via shift-and-add."""
        program = [
            0xA9, 0x07,  # LDA #7
            0x85, 0x00,  # STA $00 (7×1)
            0x0A,        # ASL A (14)
            0x0A,        # ASL A (28 = 7×4)
            0x85, 0x01,  # STA $01
            0x0A,        # ASL A (56 = 7×8)
            0x18,        # CLC
            0x65, 0x00,  # ADC $00 (56+7=63)
            0x65, 0x01,  # ADC $01 (63+28=91)
            0x00,        # BRK
        ]
        cpu.load(program)
        cpu.run()
        assert cpu.A == 91, f"7 × 13 should be 91, got {cpu.A}"
    
    def test_count_to_10(self, cpu):
        """Test counting loop."""
        program = [
            0xA2, 0x00,  # LDX #0
            # LOOP:
            0xE8,        # INX
            0xE0, 0x0A,  # CPX #10
            0xD0, 0xFB,  # BNE LOOP
            0x00,        # BRK
        ]
        cpu.load(program)
        cpu.run()
        assert cpu.X == 10, f"X should be 10 after counting, got {cpu.X}"


class TestCPUFlags:
    """Test flag operations."""
    
    @pytest.fixture
    def cpu(self):
        return CPU(weights_dir=WEIGHTS_DIR)
    
    def test_clc_sec(self, cpu):
        """Test CLC and SEC."""
        cpu.load([0x38, 0x00])  # SEC, BRK
        cpu.run()
        assert cpu.get_flag('C') == 1, "C should be set"
        
        cpu = CPU(weights_dir=WEIGHTS_DIR)
        cpu.load([0x38, 0x18, 0x00])  # SEC, CLC, BRK
        cpu.run()
        assert cpu.get_flag('C') == 0, "C should be clear"
    
    def test_zero_flag(self, cpu):
        """Test Z flag on zero result."""
        cpu.load([0xA9, 0x01, 0x18, 0x69, 0xFF, 0x00])  # LDA #1, CLC, ADC #$FF -> 0
        cpu.run()
        assert cpu.A == 0, "Result should be 0"
        assert cpu.get_flag('Z') == 1, "Z flag should be set"
    
    def test_negative_flag(self, cpu):
        """Test N flag on negative result."""
        cpu.load([0xA9, 0x80, 0x00])  # LDA #$80
        cpu.run()
        assert cpu.get_flag('N') == 1, "N flag should be set for values >= 128"
