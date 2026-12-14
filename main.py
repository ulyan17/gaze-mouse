"""Точка входа для запуска из исходников и для сборки PyInstaller: ``python main.py``."""
import sys

from gazemouse.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
