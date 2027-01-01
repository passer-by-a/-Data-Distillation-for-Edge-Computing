"""实验入口包。

包含因果流训练主引擎（engine）、统一 CLI（cli）以及 IID、Image upload、
Label Shift、Covariate Shift 等实验入口脚本。
"""
from .cli import build_parser, run_cli
from .engine import run_method

__all__ = [
    "build_parser",
    "run_cli",
    "run_method",
]
