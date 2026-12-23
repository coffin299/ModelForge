"""Diffusers 推論 Worker。torch / diffusers は Worker 環境にだけ必要。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def main(argv: list[str] | None = None) -> int:
    """status または generate を処理する。"""
    args = argv if argv is not None else sys.argv[1:]
    command = args[0] if args else "status"
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        print("diffusers worker dependencies are not installed", file=sys.stderr)
        return 2

    if command == "status":
        print("available")
        return 0
    if command == "generate":
        try:
            payload = json.loads(sys.stdin.read() or "{}")
            result = generate_image(payload)
        except Exception as exc:
            # 失敗理由は成功したふりをせず stderr へ出す。
            print(str(exc), file=sys.stderr)
            return 3
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if command == "unload":
        # 常駐しない Worker なので、キャッシュ解放だけ試みる。
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        print("unloaded")
        return 0
    print(f"unknown command: {command}", file=sys.stderr)
    return 1


def generate_image(payload: dict[str, Any]) -> dict[str, Any]:
    """単一ファイル Checkpoint から画像を 1 枚書く。"""
    checkpoint = Path(str(payload.get("checkpoint") or ""))
    # 実ファイルが無い Checkpoint では生成しない。
    if not checkpoint.is_file():
        raise RuntimeError("Diffusers 用の Checkpoint ファイルがありません。")
    output_path = Path(str(payload.get("output_path") or ""))
    if not output_path:
        raise RuntimeError("出力パスがありません。")
    import torch
    from diffusers import (
        AutoencoderKL,
        StableDiffusionPipeline,
        StableDiffusionXLPipeline,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    device = "cuda" if use_cuda else "cpu"
    pipe = _load_pipeline(
        checkpoint,
        dtype,
        StableDiffusionXLPipeline,
        StableDiffusionPipeline,
    )
    vae_path = str(payload.get("vae") or "").strip()
    # VAE 指定があるときだけ差し替え、失敗は隠さない。
    if vae_path:
        vae_file = Path(vae_path)
        if not vae_file.is_file():
            raise RuntimeError("指定された VAE ファイルがありません。")
        pipe.vae = AutoencoderKL.from_single_file(str(vae_file), torch_dtype=dtype)
    for item in payload.get("lora_stack") or []:
        lora_path = Path(str(item.get("path") or item.get("file_path") or ""))
        if not lora_path.is_file():
            raise RuntimeError(f"LoRA ファイルがありません: {lora_path}")
        pipe.load_lora_weights(str(lora_path.parent), weight_name=lora_path.name)
        weight = float(item.get("weight") or 1.0)
        # 適用できた重みだけを後段へ残す。
        if hasattr(pipe, "fuse_lora"):
            pipe.fuse_lora(lora_scale=weight)
    pipe = pipe.to(device)
    seed = int(payload.get("seed") or 1)
    generator = torch.Generator(device=device).manual_seed(seed)
    image = pipe(
        prompt=str(payload.get("positive_prompt") or ""),
        negative_prompt=str(payload.get("negative_prompt") or ""),
        width=int(payload.get("width") or 512),
        height=int(payload.get("height") or 512),
        num_inference_steps=int(payload.get("steps") or 20),
        guidance_scale=float(payload.get("cfg") or 7),
        generator=generator,
    ).images[0]
    image.save(output_path)
    return {
        "job_id": payload.get("job_id"),
        "status": "completed",
        "progress": 1.0,
        "image_path": str(output_path),
        "seed": seed,
        "provider_id": "diffusers",
    }


def _load_pipeline(
    checkpoint: Path,
    dtype: Any,
    sdxl_cls: Any,
    sd_cls: Any,
) -> Any:
    """SDXL を先に試し、駄目なら SD1.5 系として読む。"""
    try:
        return sdxl_cls.from_single_file(
            str(checkpoint),
            torch_dtype=dtype,
            safety_checker=None,
        )
    except Exception:
        # SDXL として読めないファイルは通常の Stable Diffusion として読む。
        return sd_cls.from_single_file(
            str(checkpoint),
            torch_dtype=dtype,
            safety_checker=None,
        )


if __name__ == "__main__":
    raise SystemExit(main())
