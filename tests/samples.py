"""テストで使う最小の PNG / GLB / FBX を書き出す。"""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from typing import Any

from modelforge.threed.meshutil import inspect_mesh

# GLB の識別子。
_GLB_MAGIC = 0x46546C67
_JSON_CHUNK = 0x4E4F534A
_BIN_CHUNK = 0x004E4942


def write_trainer_script(path: Path) -> Path:
    """学習 Worker の代わりに、出力ファイルを書くだけのスクリプトを作る。"""
    # 保存先が無ければ作る。
    path.parent.mkdir(parents=True, exist_ok=True)
    # --output で渡されたパスへ、テスト用の中身を書く。
    path.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        'target = Path(sys.argv[sys.argv.index("--output") + 1])\n'
        'target.write_bytes(b"TEST_LORA")\n',
        encoding="utf-8",
    )
    return path


def write_solid_png(
    path: Path,
    width: int = 64,
    height: int = 64,
    color: tuple[int, int, int] = (0x40, 0x80, 0xC0),
) -> None:
    """単色 PNG を書き出す。実モデルがなくても保存経路を検証できる。"""
    # 保存先が無ければ作る。
    path.parent.mkdir(parents=True, exist_ok=True)
    # 1 画素分の RGB。
    pixel = bytes(color)
    # 各行の先頭はフィルタ無しを示す 0。
    raw = b"".join(b"\x00" + (pixel * width) for _ in range(height))
    # 8bit RGB のヘッダ。
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    # 署名と必須チャンクを順に並べる。
    png = b"".join(
        [
            b"\x89PNG\r\n\x1a\n",
            _chunk(b"IHDR", ihdr),
            _chunk(b"IDAT", zlib.compress(raw, 9)),
            _chunk(b"IEND", b""),
        ]
    )
    # 完成した PNG を保存する。
    path.write_bytes(png)


def _chunk(tag: bytes, data: bytes) -> bytes:
    """PNG チャンクを組み立てる。"""
    # CRC は種別と本体から計算する。
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def write_cube_glb(path: Path, name: str = "SampleCube") -> dict[str, Any]:
    """プレビュー可能な最小 GLB を書き、検査結果を返す。"""
    # 保存先が無ければ作る。
    path.parent.mkdir(parents=True, exist_ok=True)
    # 立方体の頂点。単位は任意で、スケールを偽装しない。
    positions = [
        -0.5, -0.5, -0.5,
        0.5, -0.5, -0.5,
        0.5, 0.5, -0.5,
        -0.5, 0.5, -0.5,
        -0.5, -0.5, 0.5,
        0.5, -0.5, 0.5,
        0.5, 0.5, 0.5,
        -0.5, 0.5, 0.5,
    ]
    # 6 面を三角形 12 枚で構成する。
    indices = [
        0, 1, 2, 0, 2, 3,
        4, 6, 5, 4, 7, 6,
        0, 4, 5, 0, 5, 1,
        3, 2, 6, 3, 6, 7,
        0, 3, 7, 0, 7, 4,
        1, 5, 6, 1, 6, 2,
    ]
    # 頂点は float32、index は uint16 で詰める。
    pos_bytes = b"".join(struct.pack("<f", value) for value in positions)
    idx_bytes = b"".join(struct.pack("<H", value) for value in indices)
    # BIN チャンクは 4 バイト境界へ揃える。
    blob = pos_bytes + idx_bytes
    pad = (4 - (len(blob) % 4)) % 4
    blob += b"\x00" * pad
    # 1 メッシュだけのシーンを記述する。
    gltf = {
        "asset": {"version": "2.0", "generator": "ModelForge"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [
            {
                "name": name,
                "primitives": [{"attributes": {"POSITION": 0}, "indices": 1}],
            }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 8,
                "type": "VEC3",
                "max": [0.5, 0.5, 0.5],
                "min": [-0.5, -0.5, -0.5],
            },
            {
                "bufferView": 1,
                "componentType": 5123,
                "count": 36,
                "type": "SCALAR",
            },
        ],
        "bufferViews": [
            {
                "buffer": 0,
                "byteOffset": 0,
                "byteLength": len(pos_bytes),
                "target": 34962,
            },
            {
                "buffer": 0,
                "byteOffset": len(pos_bytes),
                "byteLength": len(idx_bytes),
                "target": 34963,
            },
        ],
        "buffers": [{"byteLength": len(blob)}],
    }
    # JSON チャンクも 4 バイト境界へ空白で揃える。
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * json_pad
    # ヘッダと 2 チャンクの合計長。
    total = 12 + 8 + len(json_bytes) + 8 + len(blob)
    header = struct.pack("<III", _GLB_MAGIC, 2, total)
    json_chunk = struct.pack("<II", len(json_bytes), _JSON_CHUNK) + json_bytes
    bin_chunk = struct.pack("<II", len(blob), _BIN_CHUNK) + blob
    # GLB を保存し、本番の検査を通した結果を返す。
    path.write_bytes(header + json_chunk + bin_chunk)
    return inspect_mesh(path)


def write_cube_fbx(path: Path, name: str = "SampleCube") -> dict[str, Any]:
    """Blender が読める ASCII FBX の立方体を書き、検査結果を返す。"""
    # 保存先が無ければ作る。
    path.parent.mkdir(parents=True, exist_ok=True)
    # 立方体の 8 頂点。
    vertices = [
        -50, -50, -50, 50, -50, -50, 50, 50, -50, -50, 50, -50,
        -50, -50, 50, 50, -50, 50, 50, 50, 50, -50, 50, 50,
    ]
    # 負数は各面の終端を示す。
    polygons = [
        0, 1, 2, -4,
        4, 7, 6, -6,
        0, 4, 5, -2,
        3, 2, 6, -8,
        0, 3, 7, -5,
        1, 5, 6, -3,
    ]
    # FBX の配列はカンマ区切り。
    vertex_text = ",".join(str(item) for item in vertices)
    polygon_text = ",".join(str(item) for item in polygons)
    text = f"""; FBX 7.4.0 project file
FBXHeaderExtension:  {{
    FBXHeaderVersion: 1003
    FBXVersion: 7400
}}
Definitions:  {{
    Version: 100
    Count: 2
}}
Objects:  {{
    Geometry: 1000, "Geometry::{name}", "Mesh" {{
        Vertices: *{len(vertices)} {{
            a: {vertex_text}
        }}
        PolygonVertexIndex: *{len(polygons)} {{
            a: {polygon_text}
        }}
        GeometryVersion: 124
    }}
    Model: 1001, "Model::{name}", "Mesh" {{
        Version: 232
        Properties70:  {{
        }}
    }}
}}
Connections:  {{
    C: "OO",1000,1001
    C: "OO",1001,0
}}
"""
    # FBX を保存し、本番の検査を通した結果を返す。
    path.write_text(text, encoding="utf-8")
    return inspect_mesh(path)
