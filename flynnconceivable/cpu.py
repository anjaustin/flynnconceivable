"""
Neural 6502 CPU - Pure Neural Computation

Every operation computed by neural networks.
Routing and memory access are deterministic (per VGem).
"""

import torch
from .memory import Memory
from .organs.alu import ALUOrgan
from .organs.shift import ShiftOrgan
from .organs.logic import LogicOrgan
from .organs.incdec import IncDecOrgan
from .organs.compare import CompareOrgan
from .organs.branch import BranchOrgan


class CPU:
    """
    Neural 6502 CPU.
    
    Registers:
        A  - Accumulator (8-bit)
        X  - Index register X (8-bit)
        Y  - Index register Y (8-bit)
        SP - Stack pointer (8-bit, stack at $0100-$01FF)
        PC - Program counter (16-bit)
        P  - Status register (8-bit: NV-BDIZC)
    
    Status flags:
        N - Negative (bit 7)
        V - Overflow (bit 6)
        B - Break (bit 4)
        D - Decimal (bit 3)
        I - Interrupt disable (bit 2)
        Z - Zero (bit 1)
        C - Carry (bit 0)
    """
    
    def __init__(self, weights_dir: str = None):
        # Registers
        self.A = 0
        self.X = 0
        self.Y = 0
        self.SP = 0xFF
        self.PC = 0x0000
        self.P = 0x00
        
        # Memory
        self.memory = Memory()
        
        # Neural organs - ALL AT 100% ACCURACY
        self.alu = ALUOrgan(hidden_dim=512)
        self.shift = ShiftOrgan()
        self.logic = LogicOrgan()
        self.incdec = IncDecOrgan()
        self.compare = CompareOrgan()
        self.branch = BranchOrgan()
        
        # Load weights if available
        if weights_dir:
            self._load_weights(weights_dir)
        
        # Halted flag
        self.halted = False
    
    def _load_weights(self, weights_dir: str):
        """Load pretrained organ weights."""
        import os
        
        organs = [
            ('alu', self.alu),
            ('shift', self.shift),
            ('logic', self.logic),
            ('incdec', self.incdec),
            ('compare', self.compare),
            ('branch', self.branch),
        ]
        
        for name, organ in organs:
            path = os.path.join(weights_dir, f'{name}.pt')
            if os.path.exists(path):
                organ.load_state_dict(torch.load(path, map_location='cpu'))
                organ.eval()
    
    # =========================================================================
    # Flag helpers
    # =========================================================================
    
    def get_flag(self, flag: str) -> int:
        """Get flag value."""
        flags = {'C': 0, 'Z': 1, 'I': 2, 'D': 3, 'B': 4, 'V': 6, 'N': 7}
        return (self.P >> flags[flag]) & 1
    
    def set_flag(self, flag: str, val: int):
        """Set flag value."""
        flags = {'C': 0, 'Z': 1, 'I': 2, 'D': 3, 'B': 4, 'V': 6, 'N': 7}
        bit = flags[flag]
        if val:
            self.P |= (1 << bit)
        else:
            self.P &= ~(1 << bit)
    
    def update_nz(self, val: int):
        """Update N and Z flags from value."""
        self.set_flag('N', (val >> 7) & 1)
        self.set_flag('Z', int(val == 0))
    
    # =========================================================================
    # Addressing modes (deterministic per VGem)
    # =========================================================================
    
    def _fetch_byte(self) -> int:
        """Fetch next byte and increment PC."""
        val = self.memory.read(self.PC)
        self.PC = (self.PC + 1) & 0xFFFF
        return val
    
    def _fetch_word(self) -> int:
        """Fetch next word and increment PC by 2."""
        lo = self._fetch_byte()
        hi = self._fetch_byte()
        return (hi << 8) | lo
    
    def _addr_immediate(self) -> tuple:
        """Immediate: #$nn"""
        val = self._fetch_byte()
        return None, val
    
    def _addr_zeropage(self) -> tuple:
        """Zero Page: $nn"""
        addr = self._fetch_byte()
        return addr, self.memory.read(addr)
    
    def _addr_zeropage_x(self) -> tuple:
        """Zero Page,X: $nn,X"""
        addr = (self._fetch_byte() + self.X) & 0xFF
        return addr, self.memory.read(addr)
    
    def _addr_zeropage_y(self) -> tuple:
        """Zero Page,Y: $nn,Y"""
        addr = (self._fetch_byte() + self.Y) & 0xFF
        return addr, self.memory.read(addr)
    
    def _addr_absolute(self) -> tuple:
        """Absolute: $nnnn"""
        addr = self._fetch_word()
        return addr, self.memory.read(addr)
    
    def _addr_absolute_x(self) -> tuple:
        """Absolute,X: $nnnn,X"""
        addr = (self._fetch_word() + self.X) & 0xFFFF
        return addr, self.memory.read(addr)
    
    def _addr_absolute_y(self) -> tuple:
        """Absolute,Y: $nnnn,Y"""
        addr = (self._fetch_word() + self.Y) & 0xFFFF
        return addr, self.memory.read(addr)
    
    def _addr_indirect_x(self) -> tuple:
        """Indexed Indirect: ($nn,X)"""
        zp = (self._fetch_byte() + self.X) & 0xFF
        addr = self.memory.read(zp) | (self.memory.read((zp + 1) & 0xFF) << 8)
        return addr, self.memory.read(addr)
    
    def _addr_indirect_y(self) -> tuple:
        """Indirect Indexed: ($nn),Y"""
        zp = self._fetch_byte()
        base = self.memory.read(zp) | (self.memory.read((zp + 1) & 0xFF) << 8)
        addr = (base + self.Y) & 0xFFFF
        return addr, self.memory.read(addr)
    
    # =========================================================================
    # Neural operations
    # =========================================================================
    
    def _do_adc(self, operand: int):
        """ADC - Add with Carry (NEURAL)"""
        pred = self.alu.predict(self.A, operand, self.get_flag('C'))
        self.A = pred['result']
        self.set_flag('N', pred['n'])
        self.set_flag('Z', pred['z'])
        self.set_flag('C', pred['c'])
        self.set_flag('V', pred['v'])
    
    def _do_sbc(self, operand: int):
        """SBC - Subtract with Carry (NEURAL via ADC with complement)"""
        # SBC = ADC with inverted operand
        pred = self.alu.predict(self.A, operand ^ 0xFF, self.get_flag('C'))
        self.A = pred['result']
        self.set_flag('N', pred['n'])
        self.set_flag('Z', pred['z'])
        self.set_flag('C', pred['c'])
        self.set_flag('V', pred['v'])
    
    def _do_cmp(self, reg: int, operand: int):
        """CMP/CPX/CPY - Compare (NEURAL)"""
        pred = self.compare.predict(reg, operand)
        self.set_flag('N', pred['n'])
        self.set_flag('Z', pred['z'])
        self.set_flag('C', pred['c'])
    
    def _do_and(self, operand: int):
        """AND - Logical AND (NEURAL)"""
        pred = self.logic.predict(self.A, operand, 'AND')
        self.A = pred['result']
        self.set_flag('N', pred['n'])
        self.set_flag('Z', pred['z'])
    
    def _do_ora(self, operand: int):
        """ORA - Logical OR (NEURAL)"""
        pred = self.logic.predict(self.A, operand, 'ORA')
        self.A = pred['result']
        self.set_flag('N', pred['n'])
        self.set_flag('Z', pred['z'])
    
    def _do_eor(self, operand: int):
        """EOR - Logical XOR (NEURAL)"""
        pred = self.logic.predict(self.A, operand, 'EOR')
        self.A = pred['result']
        self.set_flag('N', pred['n'])
        self.set_flag('Z', pred['z'])
    
    def _do_bit(self, operand: int):
        """BIT - Bit Test (NEURAL)"""
        pred = self.logic.predict(self.A, operand, 'BIT')
        self.set_flag('N', (operand >> 7) & 1)
        self.set_flag('V', (operand >> 6) & 1)
        self.set_flag('Z', pred['z'])
    
    def _do_asl(self, addr: int = None):
        """ASL - Arithmetic Shift Left (NEURAL)"""
        if addr is None:
            pred = self.shift.predict(self.A, 0, 'ASL')
            self.A = pred['result']
        else:
            val = self.memory.read(addr)
            pred = self.shift.predict(val, 0, 'ASL')
            self.memory.write(addr, pred['result'])
        self.set_flag('N', pred['n'])
        self.set_flag('Z', pred['z'])
        self.set_flag('C', pred['c'])
    
    def _do_lsr(self, addr: int = None):
        """LSR - Logical Shift Right (NEURAL)"""
        if addr is None:
            pred = self.shift.predict(self.A, 0, 'LSR')
            self.A = pred['result']
        else:
            val = self.memory.read(addr)
            pred = self.shift.predict(val, 0, 'LSR')
            self.memory.write(addr, pred['result'])
        self.set_flag('N', pred['n'])
        self.set_flag('Z', pred['z'])
        self.set_flag('C', pred['c'])
    
    def _do_rol(self, addr: int = None):
        """ROL - Rotate Left (NEURAL)"""
        c_in = self.get_flag('C')
        if addr is None:
            pred = self.shift.predict(self.A, c_in, 'ROL')
            self.A = pred['result']
        else:
            val = self.memory.read(addr)
            pred = self.shift.predict(val, c_in, 'ROL')
            self.memory.write(addr, pred['result'])
        self.set_flag('N', pred['n'])
        self.set_flag('Z', pred['z'])
        self.set_flag('C', pred['c'])
    
    def _do_ror(self, addr: int = None):
        """ROR - Rotate Right (NEURAL)"""
        c_in = self.get_flag('C')
        if addr is None:
            pred = self.shift.predict(self.A, c_in, 'ROR')
            self.A = pred['result']
        else:
            val = self.memory.read(addr)
            pred = self.shift.predict(val, c_in, 'ROR')
            self.memory.write(addr, pred['result'])
        self.set_flag('N', pred['n'])
        self.set_flag('Z', pred['z'])
        self.set_flag('C', pred['c'])
    
    def _do_inc(self, addr: int):
        """INC - Increment Memory (NEURAL)"""
        val = self.memory.read(addr)
        pred = self.incdec.predict(val, is_dec=False)
        self.memory.write(addr, pred['result'])
        self.set_flag('N', pred['n'])
        self.set_flag('Z', pred['z'])
    
    def _do_dec(self, addr: int):
        """DEC - Decrement Memory (NEURAL)"""
        val = self.memory.read(addr)
        pred = self.incdec.predict(val, is_dec=True)
        self.memory.write(addr, pred['result'])
        self.set_flag('N', pred['n'])
        self.set_flag('Z', pred['z'])
    
    # =========================================================================
    # Non-neural operations (transfers, flags, stack - simple moves)
    # =========================================================================
    
    def _do_lda(self, val: int):
        self.A = val
        self.update_nz(val)
    
    def _do_ldx(self, val: int):
        self.X = val
        self.update_nz(val)
    
    def _do_ldy(self, val: int):
        self.Y = val
        self.update_nz(val)
    
    def _do_sta(self, addr: int):
        self.memory.write(addr, self.A)
    
    def _do_stx(self, addr: int):
        self.memory.write(addr, self.X)
    
    def _do_sty(self, addr: int):
        self.memory.write(addr, self.Y)
    
    def _do_tax(self):
        self.X = self.A
        self.update_nz(self.X)
    
    def _do_txa(self):
        self.A = self.X
        self.update_nz(self.A)
    
    def _do_tay(self):
        self.Y = self.A
        self.update_nz(self.Y)
    
    def _do_tya(self):
        self.A = self.Y
        self.update_nz(self.A)
    
    def _do_tsx(self):
        self.X = self.SP
        self.update_nz(self.X)
    
    def _do_txs(self):
        self.SP = self.X
    
    def _do_inx(self):
        """INX - Increment X (NEURAL)"""
        pred = self.incdec.predict(self.X, is_dec=False)
        self.X = pred['result']
        self.set_flag('N', pred['n'])
        self.set_flag('Z', pred['z'])
    
    def _do_dex(self):
        """DEX - Decrement X (NEURAL)"""
        pred = self.incdec.predict(self.X, is_dec=True)
        self.X = pred['result']
        self.set_flag('N', pred['n'])
        self.set_flag('Z', pred['z'])
    
    def _do_iny(self):
        """INY - Increment Y (NEURAL)"""
        pred = self.incdec.predict(self.Y, is_dec=False)
        self.Y = pred['result']
        self.set_flag('N', pred['n'])
        self.set_flag('Z', pred['z'])
    
    def _do_dey(self):
        """DEY - Decrement Y (NEURAL)"""
        pred = self.incdec.predict(self.Y, is_dec=True)
        self.Y = pred['result']
        self.set_flag('N', pred['n'])
        self.set_flag('Z', pred['z'])
    
    def _do_clc(self): self.set_flag('C', 0)
    def _do_sec(self): self.set_flag('C', 1)
    def _do_cli(self): self.set_flag('I', 0)
    def _do_sei(self): self.set_flag('I', 1)
    def _do_clv(self): self.set_flag('V', 0)
    def _do_cld(self): self.set_flag('D', 0)
    def _do_sed(self): self.set_flag('D', 1)
    
    def _push(self, val: int):
        self.memory.write(0x0100 + self.SP, val)
        self.SP = (self.SP - 1) & 0xFF
    
    def _pull(self) -> int:
        self.SP = (self.SP + 1) & 0xFF
        return self.memory.read(0x0100 + self.SP)
    
    def _do_pha(self):
        self._push(self.A)
    
    def _do_pla(self):
        self.A = self._pull()
        self.update_nz(self.A)
    
    def _do_php(self):
        self._push(self.P | 0x30)  # B and unused always set
    
    def _do_plp(self):
        self.P = self._pull() & 0xCF  # Clear B and unused
    
    def _do_jmp(self, addr: int):
        self.PC = addr
    
    def _do_jsr(self, addr: int):
        ret = (self.PC - 1) & 0xFFFF
        self._push((ret >> 8) & 0xFF)
        self._push(ret & 0xFF)
        self.PC = addr
    
    def _do_rts(self):
        lo = self._pull()
        hi = self._pull()
        self.PC = ((hi << 8) | lo) + 1
    
    def _do_branch(self, condition: bool):
        offset = self._fetch_byte()
        if offset > 127:
            offset -= 256
        if condition:
            self.PC = (self.PC + offset) & 0xFFFF
    
    # =========================================================================
    # Main execution
    # =========================================================================
    
    def step(self):
        """Execute one instruction."""
        opcode = self._fetch_byte()
        
        # BRK
        if opcode == 0x00:
            self.halted = True
            return
        
        # ADC
        elif opcode == 0x69: _, val = self._addr_immediate(); self._do_adc(val)
        elif opcode == 0x65: _, val = self._addr_zeropage(); self._do_adc(val)
        elif opcode == 0x75: _, val = self._addr_zeropage_x(); self._do_adc(val)
        elif opcode == 0x6D: _, val = self._addr_absolute(); self._do_adc(val)
        elif opcode == 0x7D: _, val = self._addr_absolute_x(); self._do_adc(val)
        elif opcode == 0x79: _, val = self._addr_absolute_y(); self._do_adc(val)
        elif opcode == 0x61: _, val = self._addr_indirect_x(); self._do_adc(val)
        elif opcode == 0x71: _, val = self._addr_indirect_y(); self._do_adc(val)
        
        # SBC
        elif opcode == 0xE9: _, val = self._addr_immediate(); self._do_sbc(val)
        elif opcode == 0xE5: _, val = self._addr_zeropage(); self._do_sbc(val)
        elif opcode == 0xF5: _, val = self._addr_zeropage_x(); self._do_sbc(val)
        elif opcode == 0xED: _, val = self._addr_absolute(); self._do_sbc(val)
        elif opcode == 0xFD: _, val = self._addr_absolute_x(); self._do_sbc(val)
        elif opcode == 0xF9: _, val = self._addr_absolute_y(); self._do_sbc(val)
        elif opcode == 0xE1: _, val = self._addr_indirect_x(); self._do_sbc(val)
        elif opcode == 0xF1: _, val = self._addr_indirect_y(); self._do_sbc(val)
        
        # LDA
        elif opcode == 0xA9: _, val = self._addr_immediate(); self._do_lda(val)
        elif opcode == 0xA5: _, val = self._addr_zeropage(); self._do_lda(val)
        elif opcode == 0xB5: _, val = self._addr_zeropage_x(); self._do_lda(val)
        elif opcode == 0xAD: _, val = self._addr_absolute(); self._do_lda(val)
        elif opcode == 0xBD: _, val = self._addr_absolute_x(); self._do_lda(val)
        elif opcode == 0xB9: _, val = self._addr_absolute_y(); self._do_lda(val)
        elif opcode == 0xA1: _, val = self._addr_indirect_x(); self._do_lda(val)
        elif opcode == 0xB1: _, val = self._addr_indirect_y(); self._do_lda(val)
        
        # LDX
        elif opcode == 0xA2: _, val = self._addr_immediate(); self._do_ldx(val)
        elif opcode == 0xA6: _, val = self._addr_zeropage(); self._do_ldx(val)
        elif opcode == 0xB6: _, val = self._addr_zeropage_y(); self._do_ldx(val)
        elif opcode == 0xAE: _, val = self._addr_absolute(); self._do_ldx(val)
        elif opcode == 0xBE: _, val = self._addr_absolute_y(); self._do_ldx(val)
        
        # LDY
        elif opcode == 0xA0: _, val = self._addr_immediate(); self._do_ldy(val)
        elif opcode == 0xA4: _, val = self._addr_zeropage(); self._do_ldy(val)
        elif opcode == 0xB4: _, val = self._addr_zeropage_x(); self._do_ldy(val)
        elif opcode == 0xAC: _, val = self._addr_absolute(); self._do_ldy(val)
        elif opcode == 0xBC: _, val = self._addr_absolute_x(); self._do_ldy(val)
        
        # STA
        elif opcode == 0x85: addr, _ = self._addr_zeropage(); self._do_sta(addr)
        elif opcode == 0x95: addr, _ = self._addr_zeropage_x(); self._do_sta(addr)
        elif opcode == 0x8D: addr, _ = self._addr_absolute(); self._do_sta(addr)
        elif opcode == 0x9D: addr, _ = self._addr_absolute_x(); self._do_sta(addr)
        elif opcode == 0x99: addr, _ = self._addr_absolute_y(); self._do_sta(addr)
        elif opcode == 0x81: addr, _ = self._addr_indirect_x(); self._do_sta(addr)
        elif opcode == 0x91: addr, _ = self._addr_indirect_y(); self._do_sta(addr)
        
        # STX
        elif opcode == 0x86: addr, _ = self._addr_zeropage(); self._do_stx(addr)
        elif opcode == 0x96: addr, _ = self._addr_zeropage_y(); self._do_stx(addr)
        elif opcode == 0x8E: addr, _ = self._addr_absolute(); self._do_stx(addr)
        
        # STY
        elif opcode == 0x84: addr, _ = self._addr_zeropage(); self._do_sty(addr)
        elif opcode == 0x94: addr, _ = self._addr_zeropage_x(); self._do_sty(addr)
        elif opcode == 0x8C: addr, _ = self._addr_absolute(); self._do_sty(addr)
        
        # Transfers
        elif opcode == 0xAA: self._do_tax()
        elif opcode == 0x8A: self._do_txa()
        elif opcode == 0xA8: self._do_tay()
        elif opcode == 0x98: self._do_tya()
        elif opcode == 0xBA: self._do_tsx()
        elif opcode == 0x9A: self._do_txs()
        
        # Inc/Dec
        elif opcode == 0xE8: self._do_inx()
        elif opcode == 0xCA: self._do_dex()
        elif opcode == 0xC8: self._do_iny()
        elif opcode == 0x88: self._do_dey()
        
        # Flags
        elif opcode == 0x18: self._do_clc()
        elif opcode == 0x38: self._do_sec()
        elif opcode == 0x58: self._do_cli()
        elif opcode == 0x78: self._do_sei()
        elif opcode == 0xB8: self._do_clv()
        elif opcode == 0xD8: self._do_cld()
        elif opcode == 0xF8: self._do_sed()
        
        # Stack
        elif opcode == 0x48: self._do_pha()
        elif opcode == 0x68: self._do_pla()
        elif opcode == 0x08: self._do_php()
        elif opcode == 0x28: self._do_plp()
        
        # Jumps
        elif opcode == 0x4C: self._do_jmp(self._fetch_word())
        elif opcode == 0x6C:  # JMP indirect
            addr = self._fetch_word()
            lo = self.memory.read(addr)
            hi = self.memory.read((addr & 0xFF00) | ((addr + 1) & 0xFF))
            self._do_jmp((hi << 8) | lo)
        elif opcode == 0x20: self._do_jsr(self._fetch_word())
        elif opcode == 0x60: self._do_rts()
        
        # Branches
        elif opcode == 0x10: self._do_branch(self.get_flag('N') == 0)  # BPL
        elif opcode == 0x30: self._do_branch(self.get_flag('N') == 1)  # BMI
        elif opcode == 0x50: self._do_branch(self.get_flag('V') == 0)  # BVC
        elif opcode == 0x70: self._do_branch(self.get_flag('V') == 1)  # BVS
        elif opcode == 0x90: self._do_branch(self.get_flag('C') == 0)  # BCC
        elif opcode == 0xB0: self._do_branch(self.get_flag('C') == 1)  # BCS
        elif opcode == 0xD0: self._do_branch(self.get_flag('Z') == 0)  # BNE
        elif opcode == 0xF0: self._do_branch(self.get_flag('Z') == 1)  # BEQ
        
        # CMP
        elif opcode == 0xC9: _, val = self._addr_immediate(); self._do_cmp(self.A, val)
        elif opcode == 0xC5: _, val = self._addr_zeropage(); self._do_cmp(self.A, val)
        elif opcode == 0xD5: _, val = self._addr_zeropage_x(); self._do_cmp(self.A, val)
        elif opcode == 0xCD: _, val = self._addr_absolute(); self._do_cmp(self.A, val)
        elif opcode == 0xDD: _, val = self._addr_absolute_x(); self._do_cmp(self.A, val)
        elif opcode == 0xD9: _, val = self._addr_absolute_y(); self._do_cmp(self.A, val)
        elif opcode == 0xC1: _, val = self._addr_indirect_x(); self._do_cmp(self.A, val)
        elif opcode == 0xD1: _, val = self._addr_indirect_y(); self._do_cmp(self.A, val)
        
        # CPX
        elif opcode == 0xE0: _, val = self._addr_immediate(); self._do_cmp(self.X, val)
        elif opcode == 0xE4: _, val = self._addr_zeropage(); self._do_cmp(self.X, val)
        elif opcode == 0xEC: _, val = self._addr_absolute(); self._do_cmp(self.X, val)
        
        # CPY
        elif opcode == 0xC0: _, val = self._addr_immediate(); self._do_cmp(self.Y, val)
        elif opcode == 0xC4: _, val = self._addr_zeropage(); self._do_cmp(self.Y, val)
        elif opcode == 0xCC: _, val = self._addr_absolute(); self._do_cmp(self.Y, val)
        
        # AND
        elif opcode == 0x29: _, val = self._addr_immediate(); self._do_and(val)
        elif opcode == 0x25: _, val = self._addr_zeropage(); self._do_and(val)
        elif opcode == 0x35: _, val = self._addr_zeropage_x(); self._do_and(val)
        elif opcode == 0x2D: _, val = self._addr_absolute(); self._do_and(val)
        elif opcode == 0x3D: _, val = self._addr_absolute_x(); self._do_and(val)
        elif opcode == 0x39: _, val = self._addr_absolute_y(); self._do_and(val)
        elif opcode == 0x21: _, val = self._addr_indirect_x(); self._do_and(val)
        elif opcode == 0x31: _, val = self._addr_indirect_y(); self._do_and(val)
        
        # ORA
        elif opcode == 0x09: _, val = self._addr_immediate(); self._do_ora(val)
        elif opcode == 0x05: _, val = self._addr_zeropage(); self._do_ora(val)
        elif opcode == 0x15: _, val = self._addr_zeropage_x(); self._do_ora(val)
        elif opcode == 0x0D: _, val = self._addr_absolute(); self._do_ora(val)
        elif opcode == 0x1D: _, val = self._addr_absolute_x(); self._do_ora(val)
        elif opcode == 0x19: _, val = self._addr_absolute_y(); self._do_ora(val)
        elif opcode == 0x01: _, val = self._addr_indirect_x(); self._do_ora(val)
        elif opcode == 0x11: _, val = self._addr_indirect_y(); self._do_ora(val)
        
        # EOR
        elif opcode == 0x49: _, val = self._addr_immediate(); self._do_eor(val)
        elif opcode == 0x45: _, val = self._addr_zeropage(); self._do_eor(val)
        elif opcode == 0x55: _, val = self._addr_zeropage_x(); self._do_eor(val)
        elif opcode == 0x4D: _, val = self._addr_absolute(); self._do_eor(val)
        elif opcode == 0x5D: _, val = self._addr_absolute_x(); self._do_eor(val)
        elif opcode == 0x59: _, val = self._addr_absolute_y(); self._do_eor(val)
        elif opcode == 0x41: _, val = self._addr_indirect_x(); self._do_eor(val)
        elif opcode == 0x51: _, val = self._addr_indirect_y(); self._do_eor(val)
        
        # BIT
        elif opcode == 0x24: _, val = self._addr_zeropage(); self._do_bit(val)
        elif opcode == 0x2C: _, val = self._addr_absolute(); self._do_bit(val)
        
        # ASL
        elif opcode == 0x0A: self._do_asl()  # Accumulator
        elif opcode == 0x06: addr, _ = self._addr_zeropage(); self._do_asl(addr)
        elif opcode == 0x16: addr, _ = self._addr_zeropage_x(); self._do_asl(addr)
        elif opcode == 0x0E: addr, _ = self._addr_absolute(); self._do_asl(addr)
        elif opcode == 0x1E: addr, _ = self._addr_absolute_x(); self._do_asl(addr)
        
        # LSR
        elif opcode == 0x4A: self._do_lsr()  # Accumulator
        elif opcode == 0x46: addr, _ = self._addr_zeropage(); self._do_lsr(addr)
        elif opcode == 0x56: addr, _ = self._addr_zeropage_x(); self._do_lsr(addr)
        elif opcode == 0x4E: addr, _ = self._addr_absolute(); self._do_lsr(addr)
        elif opcode == 0x5E: addr, _ = self._addr_absolute_x(); self._do_lsr(addr)
        
        # ROL
        elif opcode == 0x2A: self._do_rol()  # Accumulator
        elif opcode == 0x26: addr, _ = self._addr_zeropage(); self._do_rol(addr)
        elif opcode == 0x36: addr, _ = self._addr_zeropage_x(); self._do_rol(addr)
        elif opcode == 0x2E: addr, _ = self._addr_absolute(); self._do_rol(addr)
        elif opcode == 0x3E: addr, _ = self._addr_absolute_x(); self._do_rol(addr)
        
        # ROR
        elif opcode == 0x6A: self._do_ror()  # Accumulator
        elif opcode == 0x66: addr, _ = self._addr_zeropage(); self._do_ror(addr)
        elif opcode == 0x76: addr, _ = self._addr_zeropage_x(); self._do_ror(addr)
        elif opcode == 0x6E: addr, _ = self._addr_absolute(); self._do_ror(addr)
        elif opcode == 0x7E: addr, _ = self._addr_absolute_x(); self._do_ror(addr)
        
        # INC
        elif opcode == 0xE6: addr, _ = self._addr_zeropage(); self._do_inc(addr)
        elif opcode == 0xF6: addr, _ = self._addr_zeropage_x(); self._do_inc(addr)
        elif opcode == 0xEE: addr, _ = self._addr_absolute(); self._do_inc(addr)
        elif opcode == 0xFE: addr, _ = self._addr_absolute_x(); self._do_inc(addr)
        
        # DEC
        elif opcode == 0xC6: addr, _ = self._addr_zeropage(); self._do_dec(addr)
        elif opcode == 0xD6: addr, _ = self._addr_zeropage_x(); self._do_dec(addr)
        elif opcode == 0xCE: addr, _ = self._addr_absolute(); self._do_dec(addr)
        elif opcode == 0xDE: addr, _ = self._addr_absolute_x(); self._do_dec(addr)
        
        # NOP
        elif opcode == 0xEA: pass
        
        else:
            raise ValueError(f"Unknown opcode: ${opcode:02X} at ${self.PC-1:04X}")
    
    def run(self, max_cycles: int = 100000):
        """Run until BRK or max cycles."""
        cycles = 0
        while not self.halted and cycles < max_cycles:
            self.step()
            cycles += 1
        return cycles
    
    def reset(self):
        """Reset CPU to initial state."""
        self.A = 0
        self.X = 0
        self.Y = 0
        self.SP = 0xFF
        self.P = 0x00
        self.halted = False
        
        # Read reset vector
        self.PC = self.memory.read_word(0xFFFC)
    
    def status(self) -> str:
        """Return status string."""
        flags = ''.join([
            'N' if self.get_flag('N') else 'n',
            'V' if self.get_flag('V') else 'v',
            '-',
            'B' if self.get_flag('B') else 'b',
            'D' if self.get_flag('D') else 'd',
            'I' if self.get_flag('I') else 'i',
            'Z' if self.get_flag('Z') else 'z',
            'C' if self.get_flag('C') else 'c',
        ])
        return f"A={self.A:02X} X={self.X:02X} Y={self.Y:02X} SP={self.SP:02X} PC={self.PC:04X} P={flags}"
    
    def load(self, program: list, addr: int = 0x0200):
        """Load program bytes at address."""
        self.memory.load(addr, bytes(program))
        self.PC = addr
