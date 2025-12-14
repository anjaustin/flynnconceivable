"""
Memory System - 64KB RAM + I/O

The "World" is physical. The "Brain" (CPU) is neural.
Per VGem: Deterministic memory, not neural.
"""


class Memory:
    """64KB Memory with memory-mapped I/O."""
    
    def __init__(self):
        self.ram = bytearray(65536)
        self._input_buffer = []
        self._output_buffer = []
    
    def read(self, addr: int) -> int:
        """Read byte from address."""
        addr = addr & 0xFFFF
        
        # Memory-mapped I/O
        if addr == 0xF000:  # GETCHAR
            if self._input_buffer:
                return self._input_buffer.pop(0)
            return 0
        
        return self.ram[addr]
    
    def write(self, addr: int, val: int):
        """Write byte to address."""
        addr = addr & 0xFFFF
        val = val & 0xFF
        
        # Memory-mapped I/O
        if addr == 0xF001:  # PUTCHAR
            self._output_buffer.append(chr(val))
            return
        
        self.ram[addr] = val
    
    def read_word(self, addr: int) -> int:
        """Read 16-bit word (little-endian)."""
        lo = self.read(addr)
        hi = self.read(addr + 1)
        return (hi << 8) | lo
    
    def write_word(self, addr: int, val: int):
        """Write 16-bit word (little-endian)."""
        self.write(addr, val & 0xFF)
        self.write(addr + 1, (val >> 8) & 0xFF)
    
    def load(self, addr: int, data: bytes):
        """Load bytes into memory at address."""
        for i, b in enumerate(data):
            self.ram[(addr + i) & 0xFFFF] = b
    
    def load_dict(self, mapping: dict):
        """Load from address->byte dictionary."""
        for addr, val in mapping.items():
            self.ram[addr & 0xFFFF] = val & 0xFF
    
    def get_output(self) -> str:
        """Get and clear output buffer."""
        result = ''.join(self._output_buffer)
        self._output_buffer = []
        return result
    
    def set_input(self, text: str):
        """Set input buffer."""
        self._input_buffer = list(ord(c) for c in text)
    
    def dump(self, start: int, length: int = 16) -> str:
        """Hex dump of memory region."""
        lines = []
        for i in range(0, length, 16):
            addr = start + i
            hex_bytes = ' '.join(f'{self.ram[(addr + j) & 0xFFFF]:02X}' for j in range(min(16, length - i)))
            lines.append(f'{addr:04X}: {hex_bytes}')
        return '\n'.join(lines)
