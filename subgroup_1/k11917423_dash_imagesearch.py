import base64
import io
import json
import pickle as pkl
import plotly.express as px
import torch
from dash import Dash, Input, Output, State, dcc, html
from datasets import load_from_disk
from open_clip import create_model_and_transforms, get_tokenizer
from open_clip.factory import HF_HUB_PREFIX, _MODEL_CONFIGS
from open_clip.model import CLIP
from open_clip.tokenizer import HFTokenizer
from PIL.Image import Image
from torchvision.transforms.transforms import Compose
from typing import Callable, cast

# Load the ROCOv2 test set and precomputed image embeddings.
ds_roco = load_from_disk("./datasets/roco/test")
with open("./datasets/roco/test/cui.pkl", "rb") as f:
    ds_roco_cui: list[str] = pkl.load(f)
with open("./datasets/roco/test/image_embeddings.pkl", "rb") as f:
    roco_image_embeddings: torch.Tensor = pkl.load(f)

device = "cpu"
roco_image_embeddings = roco_image_embeddings.to(device)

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
logit_scale = 85.2322769165039 # taken from model output, seems to be fixed for any model input

if not isinstance(preprocess, Compose):
    raise ValueError(f"Expected Compose, got {type(preprocess)}")
if not isinstance(tokenizer, HFTokenizer):
    raise ValueError(f"Expected HFTokenizer, got {type(tokenizer)}")

model.eval()

def image_to_data_uri(image: Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

app = Dash(__name__)
app.layout = html.Div(
    [
        html.Div(
            [
                dcc.Input(
                    id="search-input",
                    type="text",
                    placeholder="Search radiology images...",
                    debounce=False,
                    style={
                        "flex": "1",
                        "minWidth": "0",
                        "boxSizing": "border-box",
                        "height": "48px",
                        "padding": "12px",
                        "fontSize": "16px",
                        "lineHeight": "normal",
                    },
                ),
                html.Button(
                    "Search",
                    id="search-button",
                    n_clicks=0,
                    style={"padding": "12px 24px", "fontSize": "16px"},
                ),
            ],
            style={
                "display": "flex",
                "gap": "8px",
                "maxWidth": "1240px",
                "margin": "24px auto",
            },
        ),
        html.Div(
            "Enter a search term and click Search.",
            id="search-status",
            style={"maxWidth": "1240px", "margin": "0 auto 16px"},
        ),
        html.Div(id="search-results"),
    ],
    style={"padding": "0 16px"},
)

nresult = 32
@app.callback(
    Output("search-results", "children"),
    Output("search-status", "children"),
    Input("search-button", "n_clicks"),
    Input("search-input", "n_submit"),
    State("search-input", "value"),
    prevent_initial_call=True,
)
def search_images(n_clicks: int, n_submit: int, search_text: str | None):
    if not search_text or not search_text.strip():
        return None, "Enter a search term before searching."

    texts = tokenizer([search_text.strip()], context_length=256).to(device)
    with torch.no_grad():
        _, text_embedding, _ = model(None, texts)

    image_similarities = (roco_image_embeddings @ text_embedding.T).squeeze(1)
    best_similarities, best_indices = torch.topk(
        image_similarities, k=min(nresult, image_similarities.numel())
    )

    result_cells = []
    for image_index, similarity_tensor in zip(best_indices, best_similarities):
        image_index = int(image_index.item())
        similarity = (float(similarity_tensor.item()) + 1)/2
        result_cells.append(
            html.Td(
                [
                    html.Div(
                        html.Img(
                            src=image_to_data_uri(ds_roco[image_index]["image"]),
                            alt=f"Search result {image_index + 1}",
                            title=f"{ds_roco[image_index]["caption"]}\n{ds_roco[image_index]["id"]}\n"
                                f"{", ".join([ds_roco_cui[c] for c in ds_roco[image_index]["concepts"]])}",
                            style={
                                "width": "300px",
                                "height": "300px",
                                "objectFit": "contain",
                            },
                        ),
                        style={
                            "width": "300px",
                            "height": "300px",
                            "display": "flex",
                            "alignItems": "center",
                            "justifyContent": "center",
                        },
                    ),
                    html.Div(
                        [
                            html.Span(f"{similarity * 100:.1f}%"),
                            html.Div(
                                style={
                                    "display": "inline-block",
                                    "marginLeft": "8px",
                                    "width": f"{200 * similarity:.1f}px",
                                    "height": "12px",
                                    "backgroundColor": px.colors.sample_colorscale(
                                        "Magma", [similarity]
                                    )[0],
                                }
                            ),
                        ],
                        style={"marginTop": "8px"},
                    ),
                ],
                style={"padding": "12px", "verticalAlign": "top"},
            )
        )

    result_rows = [
        html.Tr(result_cells[start : start + 4])
        for start in range(0, len(result_cells), 4)
    ]
    return (
        html.Table(
            html.Tbody(result_rows),
            style={
                "tableLayout": "fixed",
                "margin": "0 auto",
                "borderCollapse": "collapse",
            },
        ),
        f'Top {len(result_cells)} matches for "{search_text.strip()}"',
    )


if __name__ == "__main__":
    app.run(port=8051)