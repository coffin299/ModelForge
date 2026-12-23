"""Diffusers 推論 Worker。torch / diffusers は Worker 環境にだけ必要。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# 単体推論で受け付ける上限。VRAM 枯渇や暴走を防ぐ。
_MAX_SIDE = 2048
_MAX_STEPS = 150
_MAX_CFG = 30
_MAX_LORAS = 8


def main(argv: list[str] | None = None) -> int:
    """status、generate、mirror などを処理する。"""
    args = argv if argv is not None else sys.argv[1:]
    command = args[0] if args else "status"
    # 左右反転は画像処理だけなので、時間のかかる torch を読み込まない。
    if command == "mirror":
        try:
            # 元画像と出力先は標準入力の JSON で受け取る。
            payload = json.loads(sys.stdin.read() or "{}")
            mirror_image(Path(payload["source"]), Path(payload["output_path"]))
        except Exception as exc:
            # 失敗理由は成功したふりをせず stderr へ出す。
            print(str(exc), file=sys.stderr)
            return 3
        # 呼び出し元は終了コードで成否を判断する。
        print("mirrored")
        return 0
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
    settings = validate_generation_settings(payload)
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
    apply_loras(pipe, settings["loras"])
    # 参照画像の指定があるときだけ、IP-Adapter を読み込む。
    extra = load_reference(
        pipe,
        payload,
        settings["reference_scale"],
        isinstance(pipe, StableDiffusionXLPipeline),
    )
    pipe = pipe.to(device)
    seed = settings["seed"]
    generator = torch.Generator(device=device).manual_seed(seed)
    image = pipe(
        prompt=str(payload.get("positive_prompt") or ""),
        negative_prompt=str(payload.get("negative_prompt") or ""),
        width=settings["width"],
        height=settings["height"],
        num_inference_steps=settings["steps"],
        guidance_scale=settings["cfg"],
        generator=generator,
        **extra,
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


def validate_generation_settings(payload: dict[str, Any]) -> dict[str, Any]:
    """範囲外の指定は丸めずに失敗させる。0 は指定値として扱う。"""
    width = int(_number(payload, "width", 512))
    height = int(_number(payload, "height", 512))
    for name, value in (("width", width), ("height", height)):
        # VAE の都合で 8 の倍数だけを受ける。
        if not 64 <= value <= _MAX_SIDE or value % 8:
            raise RuntimeError(f"{name} は 64〜{_MAX_SIDE} の 8 の倍数にしてください。")
    steps = int(_number(payload, "steps", 20))
    if not 1 <= steps <= _MAX_STEPS:
        raise RuntimeError(f"steps は 1〜{_MAX_STEPS} にしてください。")
    cfg = float(_number(payload, "cfg", 7))
    if not 0 <= cfg <= _MAX_CFG:
        raise RuntimeError(f"cfg は 0〜{_MAX_CFG} にしてください。")
    loras = list(payload.get("lora_stack") or [])
    if len(loras) > _MAX_LORAS:
        raise RuntimeError(f"LoRA は {_MAX_LORAS} 個までです。")
    reference_scale = float(_number(payload, "reference_scale", 0.5))
    if not 0 <= reference_scale <= 1:
        raise RuntimeError("参照画像の強さは 0〜1 にしてください。")
    return {
        "reference_scale": reference_scale,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg": cfg,
        "seed": int(_number(payload, "seed", 1)),
        "loras": loras,
    }


def load_reference(
    pipe: Any,
    payload: dict[str, Any],
    scale: float,
    is_sdxl: bool,
) -> dict[str, Any]:
    """参照画像があれば IP-Adapter を読み込み、生成へ渡す引数を返す。"""
    references = list(payload.get("reference_images") or [])
    if not references:
        return {}
    reference = Path(str(references[0]))
    if not reference.is_file():
        raise RuntimeError(f"参照画像がありません: {reference}")
    adapter_dir = Path(str(payload.get("ip_adapter_dir") or ""))
    # Checkpoint の種類に合うアダプタを使う。
    subfolder, weight = (
        ("sdxl_models", "ip-adapter-plus_sdxl_vit-h.safetensors")
        if is_sdxl
        else ("models", "ip-adapter-plus_sd15.safetensors")
    )
    if not (adapter_dir / subfolder / weight).is_file():
        raise RuntimeError("この Checkpoint 用の IP-Adapter がありません。取得し直してください。")
    pipe.load_ip_adapter(
        str(adapter_dir),
        subfolder=subfolder,
        weight_name=weight,
        image_encoder_folder="models/image_encoder",
        local_files_only=True,
    )
    pipe.set_ip_adapter_scale(scale)
    return {"ip_adapter_image": square_reference(reference)}


def square_reference(path: Path) -> Any:
    """白い余白で正方形にする。縦長の立ち絵の頭と足が切り落とされないようにする。"""
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGBA")
    side = max(image.size)
    canvas = Image.new("RGBA", (side, side), (255, 255, 255, 255))
    offset = ((side - image.width) // 2, (side - image.height) // 2)
    # 透過部分は白の背景を残す。
    canvas.paste(image, offset, image)
    return canvas.convert("RGB")


def mirror_image(source: Path, destination: Path) -> None:
    """左右反転した画像を別ファイルへ書く。元画像は変更しない。"""
    from PIL import Image, ImageOps

    # 元画像を開き、反転結果だけを出力先へ保存する。
    with Image.open(source) as image:
        destination.parent.mkdir(parents=True, exist_ok=True)
        ImageOps.mirror(image).save(destination)


def apply_loras(pipe: Any, loras: list[dict[str, Any]]) -> None:
    """LoRA ごとの重みで適用する。適用できないものは黙って飛ばさない。"""
    if not loras:
        return
    if not hasattr(pipe, "set_adapters"):
        raise RuntimeError("この Diffusers 環境は LoRA の重み指定に対応していません。")
    names: list[str] = []
    weights: list[float] = []
    for index, item in enumerate(loras):
        lora_path = Path(str(item.get("path") or item.get("file_path") or ""))
        if not lora_path.is_file():
            raise RuntimeError(f"LoRA ファイルがありません: {lora_path}")
        name = f"lora_{index}"
        pipe.load_lora_weights(
            str(lora_path.parent),
            weight_name=lora_path.name,
            adapter_name=name,
        )
        names.append(name)
        weight = item.get("weight")
        weights.append(1.0 if weight is None else float(weight))
    loaded = pipe.get_list_adapters()
    present = {name for group in loaded.values() for name in group}
    missing = [name for name in names if name not in present]
    # 重みが 1 つも当たらなかった LoRA を成功扱いにしない。
    if missing:
        raise RuntimeError("Checkpoint に適用できない LoRA があります。")
    pipe.set_adapters(names, adapter_weights=weights)


def _number(payload: dict[str, Any], key: str, default: float) -> float:
    """未指定だけ既定値にする。"""
    value = payload.get(key)
    return default if value is None or value == "" else float(value)


def _load_pipeline(
    checkpoint: Path,
    dtype: Any,
    sdxl_cls: Any,
    sd_cls: Any,
) -> Any:
    """SDXL を先に試し、駄目なら SD1.5 系として読む。"""
    try:
        pipe = sdxl_cls.from_single_file(
            str(checkpoint),
            torch_dtype=dtype,
            safety_checker=None,
        )
        # SD1.5 も SDXL 用クラスで例外なく読めてしまうので、第 2 エンコーダの有無で見分ける。
        if getattr(pipe, "text_encoder_2", None) is not None:
            return pipe
    except Exception:
        # SDXL として読めないファイルは通常の Stable Diffusion として読む。
        pass
    return sd_cls.from_single_file(
        str(checkpoint),
        torch_dtype=dtype,
        safety_checker=None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
