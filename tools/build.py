# Created by hanjunyi
"""Standalone Demo build: consumes its own exported backend.build headers only."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    if not (ROOT / 'generated/runtime_bindings.h').exists():
        raise FileNotFoundError('Export compiler output into Demo/generated before deployment')
    build = ROOT / 'build'
    build.mkdir(exist_ok=True)
    subprocess.run(['g++', '-O2', '-std=c++17', '-shared', '-fPIC',
                    str(ROOT / 'runtime/fpga_hal.cpp'), '-o', str(build / 'fpga_hal.so')], check=True)
    print('Built independent Demo from local backend.build headers; no compiler project used.')


if __name__ == '__main__':
    main()
