# precalc text saliency
import phase2_viz_V2 as V
import sys
sys.path.insert(0, ".")
import pickle as pkl
import torch
import numpy as np
from datasets import load_from_disk
from open_clip import create_model_and_transforms, get_tokenizer
from open_clip.factory import HF_HUB_PREFIX, _MODEL_CONFIGS
from open_clip.tokenizer import HFTokenizer
from open_clip.model import CLIP
import json
from torchvision.transforms.transforms import Compose
from typing import cast, Callable
from PIL.Image import Image
from tqdm import tqdm

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# loading the dataset ROCOv2 from local backup
ds_roco = load_from_disk("./datasets/roco/test")
with open("./datasets/roco/test/image_embeddings.pkl", "rb") as f:
    roco_image_embeddings: torch.Tensor = pkl.load(f).to(device)

# loading the model from local backup
model_name = "biomedclip_local"
with open("model/biomedclip/open_clip_config.json", "r") as f:
    config = json.load(f)
    model_cfg = config["model_cfg"]
    preprocess_cfg = config["preprocess_cfg"]


if (not model_name.startswith(HF_HUB_PREFIX)
    and model_name not in _MODEL_CONFIGS
    and config is not None):
    _MODEL_CONFIGS[model_name] = model_cfg

tokenizer: HFTokenizer = cast(
    HFTokenizer,
    get_tokenizer("local-dir:model/biomedclip"),
)

model, _, preprocess = cast(
    tuple[CLIP, None, Callable[[Image], torch.Tensor]],
    create_model_and_transforms(
    model_name=model_name,
    pretrained="model/biomedclip/open_clip_pytorch_model.bin",
    **{f"image_{k}": v for k, v in preprocess_cfg.items()},
))
model.to(device)

if not isinstance(preprocess, Compose):
    raise ValueError(f"Expected Compose, got {type(preprocess)}")
if not isinstance(tokenizer, HFTokenizer):
    raise ValueError(f"Expected HFTokenizer, got {type(tokenizer)}")

model.eval()

"""
with open("./datasets/roco/test/text_saliency_ig.pkl", "rb") as f:
    text_saliency = pkl.load(f)
for id in tqdm(range(len(text_saliency), len(ds_roco)), desc="Calculating text saliency (ig)"):
    try:
        saliency = V.calc_token_attribution(roco_image_embeddings[id], ds_roco[id]["caption"], model, tokenizer, preprocess, saliency_method="ig", ig_steps=24)
    except Exception as e:
        print(f"Error calculating saliency for id {id}: {e}")
        saliency = ([], np.array([]), np.array([]))
    text_saliency.append(saliency)
    if id % 100 == 0:
        with open("./datasets/roco/test/text_saliency_ig.pkl", "wb") as f:
            pkl.dump(text_saliency, f)
with open("./datasets/roco/test/text_saliency_ig.pkl", "wb") as f:
    pkl.dump(text_saliency, f)"""

with open("./datasets/roco/test/text_saliency_occlusion.pkl", "rb") as f:
    text_saliency = pkl.load(f)
for id in tqdm(range(len(text_saliency)), desc="Calculating text saliency (occlusion)"):
    if len(text_saliency[id][0]) > 0:
        continue
    try:
        saliency = V.calc_token_attribution(roco_image_embeddings[id], ds_roco[id]["caption"], model, tokenizer, preprocess, saliency_method="occlusion", ig_steps=24)
    except Exception as e:
        print(f"Error calculating saliency for id {id}: {e}")
        saliency = ([], np.array([]), np.array([]))
    text_saliency[id] = saliency
    print(f"Calculated saliency for id {id}")
#with open("./datasets/roco/test/text_saliency_occlusion.pkl", "wb") as f:
#    pkl.dump(text_saliency, f)
t = 0
for i, x in enumerate(text_saliency):
    if len(x[0]) == 0:
        print(f"Index {i}: Empty saliency")
        t += 1
print(f'Empty saliency: {t}')

# failed at ig:4431