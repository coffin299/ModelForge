"""テストと Mock 生成用の最小 PNG 出力。"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path


def write_solid_png(
    path: Path,
    width: int = 64,
    height: int = 64,
    color: tuple[int, int, int] = (0x40, 0x80, 0xC0),
) -> None:
    """単色 PNG を書き出す。実モデルがなくても保存経路を検証できる。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    pixel = bytes(color)
    raw = b"".join(b"\x00" + (pixel * width) for _ in range(height))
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


def inspect_png(data: bytes) -> dict[str, int | bool | None]:
    """PNG の全チャンクと IEND、CRC を確認する。"""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return {"ok": False, "width": None, "height": None}
    offset = 8
    width = None
    height = None
    saw_ihdr = False
    saw_idat = False
    saw_iend = False
    # チャンクを末尾まで歩き、途中切断を拒否する。
    while offset + 12 <= len(data):
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        tag = data[offset + 4:offset + 8]
        start = offset + 8
        end = start + length
        crc_end = end + 4
        # 宣言長が実データより長い場合は切断とみなす。
        if crc_end > len(data):
            return {"ok": False, "width": width, "height": height}
        payload = data[start:end]
        expected = struct.unpack(">I", data[end:crc_end])[0]
        actual = zlib.crc32(tag + payload) & 0xFFFFFFFF
        # CRC 不一致は破損として扱う。
        if actual != expected:
            return {"ok": False, "width": width, "height": height}
        if tag == b"IHDR":
            # IHDR は先頭かつ 13 バイトでなければならない。
            if saw_ihdr or length != 13:
                return {"ok": False, "width": None, "height": None}
            width, height = struct.unpack(">II", payload[:8])
            saw_ihdr = True
        elif tag == b"IDAT":
            saw_idat = True
        elif tag == b"IEND":
            saw_iend = True
            offset = crc_end
            break
        offset = crc_end
    ok = bool(
        saw_ihdr
        and saw_idat
        and saw_iend
        and width
        and height
        and offset == len(data)
    )
    return {"ok": ok, "width": width, "height": height}
