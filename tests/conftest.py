"""Cho phép nhập mô-đun của đề án khi chạy pytest từ gốc kho mã."""

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
