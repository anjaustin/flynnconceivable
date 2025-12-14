#!/usr/bin/env python3
"""
FLYNNCONCEIVABLE! Benchmark Runner

Measure neural 6502 performance on your hardware.
"""

import sys
import os
import time
import platform

# Ensure we can import flynnconceivable
sys.path.insert(0, '/app')
sys.path.insert(0, os.getcwd())

from flynnconceivable import CPU


def main():
    # System info
    print()
    print("╔═══════════════════════════════════════════════════════════════════════════════╗")
    print("║                                                                               ║")
    print("║   FLYNNCONCEIVABLE! Benchmark                                                 ║")
    print("║   The Neural Network That Became a CPU                                        ║")
    print("║                                                                               ║")
    print("╚═══════════════════════════════════════════════════════════════════════════════╝")
    print()

    # Hardware info
    print("═══════════════════════════════════════════════════════════════════════════════")
    print("SYSTEM INFO")
    print("═══════════════════════════════════════════════════════════════════════════════")
    print(f"  Platform:    {platform.system()} {platform.machine()}")
    print(f"  Processor:   {platform.processor() or 'Unknown'}")
    print(f"  Python:      {platform.python_version()}")

    import torch
    print(f"  PyTorch:     {torch.__version__}")
    print(f"  CUDA:        {'Yes - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No (CPU mode)'}")
    print()

    # Detect architecture
    arch = platform.machine().lower()
    if 'arm' in arch or 'aarch64' in arch:
        print("  Architecture: ARM64 (Raspberry Pi, Apple Silicon, Jetson, etc.)")
    elif 'x86' in arch or 'amd64' in arch:
        print("  Architecture: x86_64 (Intel/AMD)")
    print()

    # Find weights
    weights_paths = [
        'flynnconceivable/weights',
        '/app/flynnconceivable/weights',
        'weights',
    ]
    weights_dir = None
    for p in weights_paths:
        if os.path.exists(p):
            weights_dir = p
            break
    
    if not weights_dir:
        print("ERROR: Could not find weights directory!")
        sys.exit(1)

    # Create CPU
    print("Loading neural organs...")
    cpu = CPU(weights_dir=weights_dir)
    print("Ready!")
    print()

    results = {}

    # Benchmark 1: Raw ALU operations
    print("═══════════════════════════════════════════════════════════════════════════════")
    print("BENCHMARK 1: Raw Neural ALU Operations")
    print("═══════════════════════════════════════════════════════════════════════════════")

    iterations = 10000
    print(f"  Running {iterations:,} ADC operations...")

    start = time.perf_counter()
    for i in range(iterations):
        result = cpu.alu.predict(i % 256, (i * 7) % 256, i % 2)
    elapsed = time.perf_counter() - start

    ops_per_sec = iterations / elapsed
    results['alu_ops'] = ops_per_sec
    print(f"  Time:        {elapsed:.3f}s")
    print(f"  Operations:  {ops_per_sec:,.0f} ops/sec")
    print(f"  Latency:     {(elapsed/iterations)*1000000:.2f} µs/op")
    print()

    # Benchmark 2: Full instruction execution
    print("═══════════════════════════════════════════════════════════════════════════════")
    print("BENCHMARK 2: Full CPU Instructions")
    print("═══════════════════════════════════════════════════════════════════════════════")

    program = [0xA9, 0x25, 0x18, 0x69, 0x1A, 0x00]
    iterations = 1000

    print(f"  Running {iterations:,} program executions (LDA, CLC, ADC, BRK)...")

    start = time.perf_counter()
    for _ in range(iterations):
        cpu.reset()
        cpu.load(program)
        cpu.run()
    elapsed = time.perf_counter() - start

    programs_per_sec = iterations / elapsed
    instructions_per_sec = (iterations * 4) / elapsed
    results['instructions'] = instructions_per_sec
    print(f"  Time:        {elapsed:.3f}s")
    print(f"  Programs:    {programs_per_sec:,.0f} programs/sec")
    print(f"  Instructions:{instructions_per_sec:,.0f} inst/sec")
    print()

    # Benchmark 3: Fibonacci
    print("═══════════════════════════════════════════════════════════════════════════════")
    print("BENCHMARK 3: Fibonacci Computation (Real Workload)")
    print("═══════════════════════════════════════════════════════════════════════════════")

    fib_program = [
        0xA9, 0x01, 0x85, 0x00, 0x85, 0x01, 0xA2, 0x0A,
        0x18, 0xA5, 0x00, 0x65, 0x01, 0xA8, 0xA5, 0x01,
        0x85, 0x00, 0x84, 0x01, 0xCA, 0xD0, 0xF2, 0x00,
    ]

    iterations = 500
    print(f"  Running {iterations:,} Fibonacci(10) computations...")

    start = time.perf_counter()
    for _ in range(iterations):
        cpu.reset()
        cpu.load(fib_program)
        cpu.run()
    elapsed = time.perf_counter() - start

    fib_per_sec = iterations / elapsed
    total_instructions = iterations * 126
    results['fibonacci'] = fib_per_sec
    print(f"  Time:        {elapsed:.3f}s")
    print(f"  Computations:{fib_per_sec:,.0f} Fib(10)/sec")
    print(f"  Instructions:{total_instructions / elapsed:,.0f} inst/sec")
    print(f"  Result:      {cpu.memory.read(0x01)} (should be 144)")
    print()

    # Benchmark 4: Multiply
    print("═══════════════════════════════════════════════════════════════════════════════")
    print("BENCHMARK 4: Multiplication via Shift-and-Add")
    print("═══════════════════════════════════════════════════════════════════════════════")

    mul_program = [
        0xA9, 0x07, 0x85, 0x00, 0x0A, 0x0A, 0x85, 0x01,
        0x0A, 0x18, 0x65, 0x00, 0x65, 0x01, 0x00,
    ]

    iterations = 1000
    print(f"  Running {iterations:,} multiplications (7 × 13)...")

    start = time.perf_counter()
    for _ in range(iterations):
        cpu.reset()
        cpu.load(mul_program)
        cpu.run()
    elapsed = time.perf_counter() - start

    mul_per_sec = iterations / elapsed
    results['multiply'] = mul_per_sec
    print(f"  Time:        {elapsed:.3f}s")
    print(f"  Operations:  {mul_per_sec:,.0f} multiplies/sec")
    print(f"  Result:      {cpu.A} (should be 91)")
    print()

    # Summary
    print("═══════════════════════════════════════════════════════════════════════════════")
    print("SUMMARY")
    print("═══════════════════════════════════════════════════════════════════════════════")
    print()
    print(f"  Raw ALU ops:     {results['alu_ops']:>12,.0f} ops/sec")
    print(f"  Instructions:    {results['instructions']:>12,.0f} inst/sec")
    print(f"  Fibonacci(10):   {results['fibonacci']:>12,.0f} /sec")
    print(f"  Multiplications: {results['multiply']:>12,.0f} /sec")
    print()
    print("  This is a NEURAL NETWORK computing like a 6502!")
    print("  Every operation is actual neural network inference.")
    print()
    print("═══════════════════════════════════════════════════════════════════════════════")
    print()


if __name__ == '__main__':
    main()
