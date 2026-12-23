"""GLB / FBX の最小書き出しと検査。存在しない情報は作らない。"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

from modelforge.errors import ThreeDError

# GLB の識別子。
_GLB_MAGIC = 0x46546C67
_JSON_CHUNK = 0x4E4F534A
_BIN_CHUNK = 0x004E4942


def write_cube_glb(path: Path, name: str = "MockCube") -> dict[str, Any]:
    """プレビュー可能な最小 GLB を書く。Mock とテスト用。"""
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
    indices = [
        0, 1, 2, 0, 2, 3,
        4, 6, 5, 4, 7, 6,
        0, 4, 5, 0, 5, 1,
        3, 2, 6, 3, 6, 7,
        0, 3, 7, 0, 7, 4,
        1, 5, 6, 1, 6, 2,
    ]
    pos_bytes = b"".join(struct.pack("<f", value) for value in positions)
    idx_bytes = b"".join(struct.pack("<H", value) for value in indices)
    # BIN チャンクは 4 バイト境界へ揃える。
    blob = pos_bytes + idx_bytes
    pad = (4 - (len(blob) % 4)) % 4
    blob += b"\x00" * pad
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
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * json_pad
    total = 12 + 8 + len(json_bytes) + 8 + len(blob)
    header = struct.pack("<III", _GLB_MAGIC, 2, total)
    json_chunk = struct.pack("<II", len(json_bytes), _JSON_CHUNK) + json_bytes
    bin_chunk = struct.pack("<II", len(blob), _BIN_CHUNK) + blob
    path.write_bytes(header + json_chunk + bin_chunk)
    return inspect_mesh(path)


def write_cube_fbx(path: Path, name: str = "MockCube") -> dict[str, Any]:
    """Blender が読める ASCII FBX の立方体を書く。Mock とテスト用。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = [
        -50, -50, -50, 50, -50, -50, 50, 50, -50, -50, 50, -50,
        -50, -50, 50, 50, -50, 50, 50, 50, 50, -50, 50, 50,
    ]
    polygons = [
        0, 1, 2, -4,
        4, 7, 6, -6,
        0, 4, 5, -2,
        3, 2, 6, -8,
        0, 3, 7, -5,
        1, 5, 6, -3,
    ]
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
    path.write_text(text, encoding="utf-8")
    return inspect_mesh(path)


def inspect_mesh(path: Path) -> dict[str, Any]:
    """存在する範囲のメッシュ統計を返す。形状の完全比較はしない。"""
    if not path.is_file():
        raise ThreeDError(f"メッシュが見つかりません: {path}")
    suffix = path.suffix.lower()
    stats = {
        "file_path": str(path),
        "file_size": path.stat().st_size,
        "modified_at": path.stat().st_mtime,
        "format": suffix.lstrip("."),
        "vertex_count": None,
        "face_count": None,
        "object_count": None,
        "material_count": None,
        "texture_count": None,
        "uv_set_count": None,
        "has_mesh": False,
        "warnings": [],
    }
    if suffix == ".glb":
        stats.update(_inspect_glb(path))
    elif suffix == ".gltf":
        stats.update(_inspect_gltf(path))
    elif suffix == ".fbx":
        stats.update(_inspect_fbx(path))
    elif suffix == ".blend":
        stats["has_mesh"] = False
        stats["warnings"].append("Blend の内部統計は Blender なしでは確定しません。")
    elif suffix == ".obj":
        stats.update(_inspect_obj(path))
    else:
        raise ThreeDError(f"未対応のメッシュ形式です: {suffix}")
    return stats


def _inspect_glb(path: Path) -> dict[str, Any]:
    """GLB ヘッダと JSON チャンクを読む。"""
    data = path.read_bytes()
    if len(data) < 20:
        raise ThreeDError("GLB が短すぎます。")
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != _GLB_MAGIC or version != 2:
        raise ThreeDError("GLB ヘッダが不正です。")
    if length > len(data):
        raise ThreeDError("GLB の長さが壊れています。")
    chunk_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != _JSON_CHUNK:
        raise ThreeDError("GLB の JSON チャンクがありません。")
    json_end = 20 + chunk_len
    if json_end > len(data):
        raise ThreeDError("GLB の JSON チャンクが壊れています。")
    payload = json.loads(data[20:json_end].decode("utf-8"))
    bin_length = 0
    # JSON の後ろに BIN チャンクがあれば長さを取る。
    if json_end + 8 <= len(data):
        bin_len, bin_type = struct.unpack_from("<II", data, json_end)
        if bin_type == _BIN_CHUNK:
            bin_length = bin_len
            if json_end + 8 + bin_len > len(data):
                raise ThreeDError("GLB の BIN チャンクが壊れています。")
    stats = _stats_from_gltf(payload)
    buffers = payload.get("buffers") or []
    # 埋め込み buffer は BIN 長と byteLength を突き合わせる。
    if buffers:
        declared = int(buffers[0].get("byteLength") or 0)
        uri = str(buffers[0].get("uri") or "")
        if not uri and (bin_length <= 0 or declared > bin_length):
            stats["has_mesh"] = False
            stats.setdefault("warnings", []).append(
                "GLB の BIN 長または buffer.byteLength が不正です。"
            )
    return stats


def _inspect_gltf(path: Path) -> dict[str, Any]:
    """JSON glTF を読む。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    stats = _stats_from_gltf(payload)
    missing = _missing_gltf_refs(path, payload)
    if missing:
        stats["has_mesh"] = False
        stats.setdefault("warnings", []).append(
            "外部参照が見つかりません: " + ", ".join(missing)
        )
    return stats


def _missing_gltf_refs(path: Path, payload: dict[str, Any]) -> list[str]:
    """glTF の外部 buffer / image 参照が実在するか確認する。"""
    missing: list[str] = []
    root = path.parent
    for item in list(payload.get("buffers") or []) + list(payload.get("images") or []):
        uri = str(item.get("uri") or "")
        if not uri or uri.startswith("data:"):
            continue
        target = (root / uri).resolve()
        if not target.is_file():
            missing.append(uri)
    return missing


def _stats_from_gltf(payload: dict[str, Any]) -> dict[str, Any]:
    """glTF JSON から数えられる項目だけ返す。"""
    meshes = payload.get("meshes") or []
    accessors = payload.get("accessors") or []
    vertex_count = 0
    face_count = 0
    uv_sets = 0
    for mesh in meshes:
        for primitive in mesh.get("primitives") or []:
            attrs = primitive.get("attributes") or {}
            pos = attrs.get("POSITION")
            if isinstance(pos, int) and pos < len(accessors):
                vertex_count += int(accessors[pos].get("count") or 0)
            if "TEXCOORD_0" in attrs:
                uv_sets += 1
            indices = primitive.get("indices")
            if isinstance(indices, int) and indices < len(accessors):
                face_count += int(accessors[indices].get("count") or 0) // 3
    images = payload.get("images") or []
    materials = payload.get("materials") or []
    nodes = payload.get("nodes") or []
    return {
        "vertex_count": vertex_count,
        "face_count": face_count,
        "object_count": len(nodes) or len(meshes),
        "material_count": len(materials),
        "texture_count": len(images),
        "uv_set_count": uv_sets,
        "has_mesh": bool(meshes) and vertex_count > 0,
        "warnings": [],
    }


def _inspect_fbx(path: Path) -> dict[str, Any]:
    """FBX の形式と、ASCII なら頂点数を確認する。"""
    raw = path.read_bytes()
    warnings: list[str] = []
    if raw.startswith(b"Kaydara FBX Binary"):
        return {
            "has_mesh": False,
            "warnings": ["バイナリ FBX の詳細統計は Blender なしでは確定しません。"],
        }
    text = raw.decode("utf-8", errors="replace")
    if "FBXHeaderExtension" not in text and "FBXVersion" not in text:
        raise ThreeDError("FBX として読めません。")
    vertex_count = None
    face_count = None
    if "Vertices:" in text:
        vertex_count = _fbx_array_count(text, "Vertices:")
        if vertex_count is not None:
            vertex_count //= 3
    if "PolygonVertexIndex:" in text:
        # 面数は PolygonVertexIndex 内の負の終端だけを数える。
        face_count = _fbx_polygon_count(text)
    has_uv = "LayerElementUV" in text
    has_material = "Material:" in text
    has_faces = bool(face_count) and face_count > 0
    if vertex_count and not has_faces:
        warnings.append("FBX に面がありません。")
    return {
        "vertex_count": vertex_count,
        "face_count": face_count,
        "object_count": text.count("Model:"),
        "material_count": text.count("Material:") if has_material else 0,
        "texture_count": text.count("Texture:"),
        "uv_set_count": 1 if has_uv else 0,
        "has_mesh": bool(vertex_count) and vertex_count > 0 and has_faces,
        "warnings": warnings,
    }


def _fbx_array_count(text: str, marker: str) -> int | None:
    """Vertices: *N 形式の件数を返す。"""
    index = text.find(marker)
    if index < 0:
        return None
    star = text.find("*", index)
    brace = text.find("{", index)
    if star < 0 or brace < 0 or star > brace:
        return None
    digits = text[star + 1:brace].strip()
    return int(digits) if digits.isdigit() else None


def _fbx_polygon_count(text: str) -> int | None:
    """PolygonVertexIndex 配列の面数を返す。"""
    marker = "PolygonVertexIndex:"
    index = text.find(marker)
    if index < 0:
        return None
    start = text.find("{", index)
    end = text.find("}", start)
    if start < 0 or end < 0:
        return None
    body = text[start:end]
    # FBX は各面の最終インデックスを負数で閉じる。
    count = 0
    for token in body.replace(",", " ").split():
        # 負の終端だけを 1 面として数える。
        if token.startswith("-") and token[1:].isdigit():
            count += 1
    return count


def _inspect_obj(path: Path) -> dict[str, Any]:
    """OBJ の頂点と面を数える。"""
    vertices = 0
    faces = 0
    uvs = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("v "):
            vertices += 1
        elif line.startswith("f "):
            faces += 1
        elif line.startswith("vt "):
            uvs += 1
    return {
        "vertex_count": vertices,
        "face_count": faces,
        "object_count": 1 if vertices else 0,
        "material_count": 0,
        "texture_count": 0,
        "uv_set_count": 1 if uvs else 0,
        "has_mesh": vertices > 0 and faces > 0,
        "warnings": [],
    }


def compare_stats(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """統計の差分だけを返す。形状一致は主張しない。"""
    keys = (
        "vertex_count",
        "face_count",
        "object_count",
        "material_count",
        "texture_count",
        "uv_set_count",
        "file_size",
    )
    diff = {}
    for key in keys:
        diff[key] = {"before": before.get(key), "after": after.get(key)}
    return {
        "fields": diff,
        "note": "頂点数などの統計比較であり、形状の完全一致を意味しません。",
    }
