"""Encoder visual OpenAI ViT-B/32, dengan bobot teks tidak dimuat ke RAM."""
from pathlib import Path
import os
import open_clip
from open_clip.model import CLIPVisionCfg, _build_vision_tower
from open_clip.transform import PreprocessCfg, image_transform_v2
import torch

MODEL = "ViT-B-32"
DIGEST = "9ecdaef325b20e7283dc6a32f92aa638d100899e4f084c2462d3832eeea0b26e"
URL = "https://huggingface.co/timm/vit_base_patch32_clip_224.openai/resolve/main/open_clip_pytorch_model.bin?download=true"

def load_visual():
    folder = Path(os.environ.get("CIFAKE_CACHE", Path.home()/".cache"/"ruang-citra"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "open_clip_pytorch_model.bin"
    if not path.is_file():
        torch.hub.download_url_to_file(URL, str(path), hash_prefix=DIGEST, progress=False)
    cfg = open_clip.get_model_config(MODEL)
    weights = open_clip.get_pretrained_cfg(MODEL, "openai")
    with torch.device("meta"):
        visual = _build_vision_tower(cfg["embed_dim"], CLIPVisionCfg(**cfg["vision_cfg"]), quick_gelu=True)
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    visual.load_state_dict({k.removeprefix("visual."): v for k,v in state.items()
                            if k.startswith("visual.")}, strict=True, assign=True)
    preprocess = PreprocessCfg(size=visual.image_size, **{
        k: weights[k] for k in ("mean","std","interpolation","resize_mode")
    })
    return visual.eval(), image_transform_v2(preprocess, is_train=False)
