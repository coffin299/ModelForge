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
    bit_depth = None
    color_type = None
    idat = bytearray()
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
            width, height, bit_depth, color_type = struct.unpack(">IIBB", payload[:10])
            saw_ihdr = True
        elif tag == b"IDAT":
            saw_idat = True
            idat.extend(payload)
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
    if not ok:
        return {"ok": False, "width": width, "height": height}
    try:
        # CRC だけでは IDAT の中身が画像かを確認できない。
        raw = zlib.decompress(bytes(idat))
    except zlib.error:
        return {"ok": False, "width": width, "height": height}
    expected_len = _expected_raw_length(width, height, bit_depth, color_type)
    # 展開後の長さが寸法と合わなければ破損とみなす。
    if expected_len is not None and len(raw) != expected_len:
        return {"ok": False, "width": width, "height": height}
    if not raw:
        return {"ok": False, "width": width, "height": height}
    return {"ok": True, "width": width, "height": height}


def _expected_raw_length(
    width: int | None,
    height: int | None,
    bit_depth: int | None,
    color_type: int | None,
) -> int | None:
    """既知の色形式だけ、展開後の生データ長を返す。"""
    if not width or not height or bit_depth != 8 or color_type is None:
        return None
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type)
    if channels is None:
        return None
    # 各行の先頭にフィルタバイトが 1 つ付く。
    return height * (1 + width * channels)
