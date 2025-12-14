"""
╔═══════════════════════════════════════════════════════════════════════════════╗
║                                                                               ║
║   ███████╗██╗  ██╗   ██╗███╗   ██╗███╗   ██╗ ██████╗ ██████╗ ███╗   ██╗      ║
║   ██╔════╝██║  ╚██╗ ██╔╝████╗  ██║████╗  ██║██╔════╝██╔═══██╗████╗  ██║      ║
║   █████╗  ██║   ╚████╔╝ ██╔██╗ ██║██╔██╗ ██║██║     ██║   ██║██╔██╗ ██║      ║
║   ██╔══╝  ██║    ╚██╔╝  ██║╚██╗██║██║╚██╗██║██║     ██║   ██║██║╚██╗██║      ║
║   ██║     ███████╗██║   ██║ ╚████║██║ ╚████║╚██████╗╚██████╔╝██║ ╚████║      ║
║   ╚═╝     ╚══════╝╚═╝   ╚═╝  ╚═══╝╚═╝  ╚═══╝ ╚═════╝ ╚═════╝ ╚═╝  ╚═══╝      ║
║                                                                               ║
║    ██████╗███████╗██╗██╗   ██╗ █████╗ ██████╗ ██╗     ███████╗██╗            ║
║   ██╔════╝██╔════╝██║██║   ██║██╔══██╗██╔══██╗██║     ██╔════╝██║            ║
║   ██║     █████╗  ██║██║   ██║███████║██████╔╝██║     █████╗  ██║            ║
║   ██║     ██╔══╝  ██║╚██╗ ██╔╝██╔══██║██╔══██╗██║     ██╔══╝  ╚═╝            ║
║   ╚██████╗███████╗██║ ╚████╔╝ ██║  ██║██████╔╝███████╗███████╗██╗            ║
║    ╚═════╝╚══════╝╚═╝  ╚═══╝  ╚═╝  ╚═╝╚═════╝ ╚══════╝╚══════╝╚═╝            ║
║                                                                               ║
╚═══════════════════════════════════════════════════════════════════════════════╝

FLYNNCONCEIVABLE! - The Neural Network That Became a CPU
A FLYNNCOMM, LLC Production

A complete 6502 CPU where every computation is performed by neural networks
trained to 100% accuracy. 460,928 input combinations verified. Zero errors.

"You keep using that transformer. I do not think it computes what you think it computes."

Yeah, it computes EXACTLY what we think it computes.
460,928 combinations. Zero errors. 100% accuracy.

Usage:
    from flynnconceivable import CPU
    
    cpu = CPU(weights_dir='flynnconceivable/weights')
    cpu.load([0xA9, 0x25, 0x18, 0x69, 0x1A, 0x00])  # LDA #37, CLC, ADC #26
    cpu.run()
    print(cpu.A)  # 63 - computed by neural networks!

Neural Organs:
    - ALU: 131,072 combinations (ADC, SBC) - 100%
    - SHIFT: 1,536 combinations (ASL, LSR, ROL, ROR) - 100%
    - LOGIC: 262,144 combinations (AND, ORA, EOR, BIT) - 100%
    - INCDEC: 512 combinations (INC, DEC) - 100%
    - COMPARE: 65,536 combinations (CMP, CPX, CPY) - 100%
    - BRANCH: 128 combinations (all conditionals) - 100%

The neural network IS the CPU. Not simulating. Computing.

Copyright (c) 2024 FLYNNCOMM, LLC
"""

__version__ = '1.0.0'
__author__ = 'FLYNNCOMM, LLC'
__project__ = 'FLYNNCONCEIVABLE!'
__tagline__ = 'The neural network that became a CPU'

# Lazy imports to avoid circular dependencies
def __getattr__(name):
    if name == 'CPU':
        from .cpu import CPU
        return CPU
    if name == 'Memory':
        from .memory import Memory
        return Memory
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
