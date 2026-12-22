"""テストと Mock 生成用の最小 PNG 出力。"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path


def write_solid_png(path: Path, width: int = 64, height: int = 64) -> None:
    """単色 PNG を書き出す。実モデルがなくても保存経路を検証できる。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = b"".join(b"\x00" + (b"\x40\x80\xc0" * width) for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"".join(
        [
            b"\x89PNG\r\n\x1a\n",
            _chunk(b"IHDR", ihdr),
            _chunk(b"IDAT", zlib.compress(raw, 9)),
            _chunk(b"IEND", b""),
        ]
    )
    path.write_bytes(png)


def _chunk(tag: bytes, data: bytes) -> bytes:
    """PNG チャンクを組み立てる。"""
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)
