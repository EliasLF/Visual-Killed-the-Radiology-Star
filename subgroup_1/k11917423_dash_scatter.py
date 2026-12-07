import torch
from datasets import load_from_disk
import pickle as pkl
import numpy as np
from collections import Counter
from math import floor, ceil
import phase2_viz_V2 as V
from dash import Dash, dcc, html, Input, Output, State, no_update, Patch
import plotly.express as px
import numpy as np
import plotly.graph_objects as go
from io import BytesIO
import base64
from distinctipy.distinctipy import get_colors

slider_precision = 0.01
samples = 4000#len(ds_roco)

#device = "cuda" if torch.cuda.is_available() else "cpu"
device = "cpu"

# loading the dataset ROCOv2 from local backup
ds_roco = load_from_disk("./datasets/roco/test")
with open("./datasets/roco/test/cui.pkl", "rb") as f:
    ds_roco_cui: list[str] = pkl.load(f)

# loading pre-computed embeddings (i.e. the model applied to images, captions, and concepts of the datasets)
with open("./datasets/roco/test/image_embeddings.pkl", "rb") as f:
    roco_image_embeddings: torch.Tensor = pkl.load(f)
with open("./datasets/roco/test/caption_embeddings.pkl", "rb") as f:
    roco_caption_embeddings: torch.Tensor = pkl.load(f)
with open("./datasets/roco/test/concept_embeddings.pkl", "rb") as f:
    roco_concept_embeddings: torch.Tensor = pkl.load(f)
with open("./datasets/roco/test/caption_concept_embeddings.pkl", "rb") as f:
    roco_caption_concept_embeddings: torch.Tensor = pkl.load(f)
with open("./datasets/roco/test/cui_embeddings.pkl", "rb") as f:
    roco_cui_embeddings: torch.Tensor = pkl.load(f)
with open("./datasets/roco/test/cui_counts.pkl", "rb") as f:
    roco_cui_counts: list[int] = pkl.load(f)
with open("./datasets/roco/test/umap_image.pkl", "rb") as f:
    umap_roco_image = pkl.load(f)
with open("./datasets/roco/test/umap_caption.pkl", "rb") as f:
    umap_roco_caption = pkl.load(f)
with open("./datasets/roco/test/tsne_image.pkl", "rb") as f:
    tsne_roco_image = pkl.load(f)
with open("./datasets/roco/test/tsne_caption.pkl", "rb") as f:
    tsne_roco_caption = pkl.load(f)
with open("./datasets/roco/test/pca_image.pkl", "rb") as f:
    pca_roco_image = pkl.load(f)
with open("./datasets/roco/test/pca_caption.pkl", "rb") as f:
    pca_roco_caption = pkl.load(f)
logit_scale = 85.2322769165039 # taken from model output, seems to be fixed for any model input
with open("./datasets/roco/test/images_preprocessed.pkl", "rb") as f:
    roco_images_preprocessed = pkl.load(f)
with open("./datasets/roco/test/saliency_maps.pkl", "rb") as f:
    roco_saliency_maps = pkl.load(f)
with open("./datasets/roco/test/umap_roco_pairwise_sim_concepts_cosine.pkl", "rb") as f:
    umap_roco_pairwise_sim_concepts_cosine = pkl.load(f)
with open("./datasets/roco/test/umap_roco_pairwise_sim_concepts_jaccard.pkl", "rb") as f:
    umap_roco_pairwise_sim_concepts_jaccard = pkl.load(f)
with open("./datasets/roco/test/umap_roco_pairwise_sim_image.pkl", "rb") as f:
    umap_roco_pairwise_sim_image = pkl.load(f)
with open("./datasets/roco/test/umap_roco_pairwise_sim_caption.pkl", "rb") as f:
    umap_roco_pairwise_sim_caption = pkl.load(f)
with open("./datasets/roco/test/tsne_pairwise_sim_concepts_cosine.pkl", "rb") as f:
    tsne_roco_pairwise_sim_concepts_cosine = pkl.load(f)
with open("./datasets/roco/test/tsne_pairwise_sim_concepts_jaccard.pkl", "rb") as f:
    tsne_roco_pairwise_sim_concepts_jaccard = pkl.load(f)
with open("./datasets/roco/test/tsne_pairwise_sim_image.pkl", "rb") as f:
    tsne_roco_pairwise_sim_image = pkl.load(f)
with open("./datasets/roco/test/tsne_pairwise_sim_caption.pkl", "rb") as f:
    tsne_roco_pairwise_sim_caption = pkl.load(f)
roco_caption_saliency = {}
with open("./datasets/roco/test/text_saliency_ig.pkl", "rb") as f:
    roco_caption_saliency['ig'] = pkl.load(f)
with open("./datasets/roco/test/text_saliency_occlusion.pkl", "rb") as f:
    roco_caption_saliency['occlusion'] = pkl.load(f)


image_embeddings = roco_image_embeddings[:samples].cpu().numpy()
caption_embeddings = roco_caption_embeddings[:samples].cpu().numpy()
concepts_embeddings = roco_concept_embeddings[:samples].cpu().numpy()
caption_concept_embeddings = roco_caption_concept_embeddings[:samples].cpu().numpy()
indices = np.arange(image_embeddings.shape[0])

image_caption_similarities = np.sum(image_embeddings * caption_embeddings, axis=1)
image_caption_similarities_range = (image_caption_similarities.min(), image_caption_similarities.max())
image_concepts_similarities = np.sum(image_embeddings * concepts_embeddings, axis=1)
image_concepts_similarities_range = (image_concepts_similarities.min(), image_concepts_similarities.max())
image_captionconcepts_similarities = np.sum(image_embeddings * caption_concept_embeddings, axis=1)
image_captionconcepts_similarities_range = (image_captionconcepts_similarities.min(), image_captionconcepts_similarities.max())
simdiff_caption = image_captionconcepts_similarities - image_caption_similarities
simdiff_concepts = image_captionconcepts_similarities - image_concepts_similarities

concepts: list[list[int]] = ds_roco[:samples]["concepts_manual"]
concepts_flattened = [c for row in concepts for c in row]
ds_roco_cui_counts_dict = dict(Counter(concepts_flattened))
ds_roco_cui_counts = np.array([ds_roco_cui_counts_dict.get(i, 0) for i in range(np.array(list(ds_roco_cui_counts_dict.keys())).max() + 1)])
unique_concepts = sorted(list(ds_roco_cui_counts_dict.keys()), key=lambda x: ds_roco_cui_counts_dict[x], reverse=True)

def pil_to_base64(image):
    """Convert a PIL image to a base64 string."""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

def matplotlib_fig_to_base64(fig):
    """Convert a Matplotlib figure to a base64 string."""
    buffer = BytesIO()
    fig.savefig(buffer, format="png")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

app = Dash()

app.layout = html.Div(
    [
        dcc.Store(id="selected-point", data=None),
        dcc.Store(id="selected-point-info", data=None),
        dcc.Store(id="selected-point-saliency-image", data=None),
        dcc.Store(id="selected-point-saliency-caption", data=None),
        dcc.Store(id="selected-point-predicted-concepts", data=None),
        html.Div(
            [
                html.Label("Projection:", htmlFor="projection-mode"),
                dcc.Dropdown(
                    id="projection-mode",
                    options=[
                        {"label": "UMAP image similarities", "value": "umap_image_pairwise_sim"},
                        {"label": "t-SNE image similarities", "value": "tsne_image_pairwise_sim"},
                        {"label": "UMAP caption similarities", "value": "umap_caption_pairwise_sim"},
                        {"label": "t-SNE caption similarities", "value": "tsne_caption_pairwise_sim"},
                        {"label": "UMAP concepts jaccard similarities", "value": "umap_concepts_pairwise_sim_jaccard"},
                        {"label": "t-SNE concepts jaccard similarities", "value": "tsne_concepts_pairwise_sim_jaccard"},
                        {"label": "UMAP concepts cosine similarities", "value": "umap_concepts_pairwise_sim_cosine"},
                        {"label": "t-SNE concepts cosine similarities", "value": "tsne_concepts_pairwise_sim_cosine"},
                        {"label": "UMAP image embeddings", "value": "umap_image"},
                        {"label": "t-SNE image embeddings", "value": "tsne_image"},
                        {"label": "PCA image embeddings", "value": "pca_image"},
                        {"label": "UMAP caption embeddings", "value": "umap_caption"},
                        {"label": "t-SNE caption embeddings", "value": "tsne_caption"},
                        {"label": "PCA caption embeddings", "value": "pca_caption"},
                    ],
                    value="umap_image",
                    multi=False,
                    searchable=False,
                    style={"width": "350px"},
                ),
                html.Label("Color by:", htmlFor="color-mode"),
                dcc.Dropdown(
                    id="color-mode",
                    options=[
                        {"label": "Image-Caption Similarity", "value": "similarity_image_caption"},
                        {"label": "Image-Concepts Similarity", "value": "similarity_image_concepts"},
                        {"label": "Image-(Caption+Concepts) Similarity", "value": "similarity_image_captionconcepts"},
                        {"label": "Diff Image-(Caption+Concepts) Similarity to Image-Caption", "value": "simdiff_caption"},
                        {"label": "Diff Image-(Caption+Concepts) Similarity to Image-Concepts", "value": "simdiff_concepts"},
                        {"label": "Concept (most common)", "value": "concept_most_common"},
                        {"label": "Concept (least common)", "value": "concept_least_common"},
                    ],
                    value="similarity_image_caption",
                    multi=False,
                    searchable=False,
                    style={"width": "350px"},
                ),
                html.Label("Concepts:", htmlFor="concepts-filter"),
                dcc.Dropdown(
                    id="concepts-filter",
                    options=[
                        {"label": ds_roco_cui[c], "value": c}
                        for c in unique_concepts
                    ],
                    value=list(unique_concepts),
                    multi=True,
                    searchable=True,
                    style={"width": "350px"},
                ),
            ],
            style={
                "display": "flex",
                "alignItems": "center",
                "gap": "12px",
                "padding": "12px",
            },
        ),
        html.Div(
            [
                html.Label("Filter Image-Caption Similarity:", htmlFor="similarity-range-image-caption"),
                dcc.RangeSlider(
                    id="similarity-range-image-caption",
                    min=float(floor(image_caption_similarities.min()/slider_precision)*slider_precision),
                    max=float(ceil(image_caption_similarities.max()/slider_precision)*slider_precision),
                    step=0.01,
                    value=[
                        float(floor(image_caption_similarities.min()/slider_precision)*slider_precision), 
                        float(ceil(image_caption_similarities.max()/slider_precision)*slider_precision)
                    ],
                    marks={
                        float(floor(image_caption_similarities.min()/slider_precision)*slider_precision): 
                            f"{float(floor(image_caption_similarities.min()/slider_precision)*slider_precision):.2f}",
                        float(ceil(image_caption_similarities.max()/slider_precision)*slider_precision): 
                            f"{float(ceil(image_caption_similarities.max()/slider_precision)*slider_precision):.2f}",
                    },
                )
            ],
            style={
                "display": "flex",
                "alignItems": "center",
                "gap": "12px",
                "padding": "12px",
            },
        ),
        html.Div(
            [   

                html.Label("Filter Image-Concepts Similarity:", htmlFor="similarity-range-image-concepts"),
                dcc.RangeSlider(
                    id="similarity-range-image-concepts",
                    min=float(floor(image_concepts_similarities.min()/slider_precision)*slider_precision),
                    max=float(ceil(image_concepts_similarities.max()/slider_precision)*slider_precision),
                    step=0.01,
                    value=[
                        float(floor(image_concepts_similarities.min()/slider_precision)*slider_precision), 
                        float(ceil(image_concepts_similarities.max()/slider_precision)*slider_precision)
                    ],
                    marks={
                        float(floor(image_concepts_similarities.min()/slider_precision)*slider_precision): 
                            f"{float(floor(image_concepts_similarities.min()/slider_precision)*slider_precision):.2f}",
                        float(ceil(image_concepts_similarities.max()/slider_precision)*slider_precision): 
                            f"{float(ceil(image_concepts_similarities.max()/slider_precision)*slider_precision):.2f}",
                    },
                ),
                html.Label("Image-(Caption+Concepts) Similarity:", htmlFor="similarity-range-image-captionconcepts"),
                dcc.RangeSlider(
                    id="similarity-range-image-captionconcepts",
                    min=float(floor(image_captionconcepts_similarities.min()/slider_precision)*slider_precision),
                    max=float(ceil(image_captionconcepts_similarities.max()/slider_precision)*slider_precision),
                    step=0.01,
                    value=[
                        float(floor(image_captionconcepts_similarities.min()/slider_precision)*slider_precision), 
                        float(ceil(image_captionconcepts_similarities.max()/slider_precision)*slider_precision)
                    ],
                    marks={
                        float(floor(image_captionconcepts_similarities.min()/slider_precision)*slider_precision): 
                            f"{float(floor(image_captionconcepts_similarities.min()/slider_precision)*slider_precision):.2f}",
                        float(ceil(image_captionconcepts_similarities.max()/slider_precision)*slider_precision): 
                            f"{float(ceil(image_captionconcepts_similarities.max()/slider_precision)*slider_precision):.2f}",
                    },
                ),
            ],
            style={
                "display": "flex",
                "alignItems": "center",
                "gap": "12px",
                "padding": "12px",
            },
        ),
        html.Div(
            [
                html.Label("Sim Diff Img-Caption+Concepts to Img-Caption:", htmlFor="simdiff-range-caption"),
                dcc.RangeSlider(
                    id="simdiff-range-caption",
                    min=float(floor(simdiff_caption.min()/slider_precision)*slider_precision),
                    max=float(ceil(simdiff_caption.max()/slider_precision)*slider_precision),
                    step=0.01,
                    value=[
                        float(floor(simdiff_caption.min()/slider_precision)*slider_precision), 
                        float(ceil(simdiff_caption.max()/slider_precision)*slider_precision)
                    ],
                    marks={
                        float(floor(simdiff_caption.min()/slider_precision)*slider_precision): 
                            f"{float(floor(simdiff_caption.min()/slider_precision)*slider_precision):.2f}",
                        0: "0",
                        float(ceil(simdiff_caption.max()/slider_precision)*slider_precision): 
                            f"{float(ceil(simdiff_caption.max()/slider_precision)*slider_precision):.2f}",
                    },
                ),
                html.Label("Sim Diff Img-Caption+Concepts to Img-Concepts:", htmlFor="simdiff-range-concepts"),
                dcc.RangeSlider(
                    id="simdiff-range-concepts",
                    min=float(floor(simdiff_concepts.min()/slider_precision)*slider_precision),
                    max=float(ceil(simdiff_concepts.max()/slider_precision)*slider_precision),
                    step=0.01,
                    value=[
                        float(floor(simdiff_concepts.min()/slider_precision)*slider_precision), 
                        float(ceil(simdiff_concepts.max()/slider_precision)*slider_precision)
                    ],
                    marks={
                        float(floor(simdiff_concepts.min()/slider_precision)*slider_precision): 
                            f"{float(floor(simdiff_concepts.min()/slider_precision)*slider_precision):.2f}",
                        0: "0",
                        float(ceil(simdiff_concepts.max()/slider_precision)*slider_precision): 
                            f"{float(ceil(simdiff_concepts.max()/slider_precision)*slider_precision):.2f}",
                    },
                ),
            ],
            style={
                "display": "flex",
                "alignItems": "center",
                "gap": "12px",
                "padding": "12px",
            },
        ),
        html.Div(
            [
                dcc.Graph(
                    id="scatter",
                    config={"responsive": True},
                    style={"flex": "1 1 0", "minWidth": 0},
                ),
                html.Table(
                    [
                    html.Tbody(
                        [
                        html.Tr(
                            [
                            html.Td(title, style={
                                "fontWeight": "600",
                                "color": "#374151",
                                "backgroundColor": "#f3f4f6",
                                "padding": "10px 14px",
                                "borderRight": "1px solid #e5e7eb",
                                "borderBottom": "1px solid #e5e7eb"
                            }),
                            html.Td(value, id=f"sample-{key}", style={
                                "padding": "10px 14px",
                                "color": "#111827",
                                "backgroundColor": "white",
                                "borderBottom": "1px solid #e5e7eb"
                            }),
                            ],
                        )
                        for title, key, value in [
                            ("Id", "id", "Click a point"),
                            ("Image", "image", "Click a point"),
                            ("Caption", "caption", "Click a point"),
                            ("Concepts", "concepts", "Click a point"),
                            ("Image-Caption Similarity", "sim-img-caption", "Click a point"),
                            ("Image-Concepts Similarity", "sim-img-concepts", "Click a point"),
                            ("Image-Caption+Concepts Similarity", "sim-img-captionconcepts", "Click a point"),
                        ]
                        ]
                    )
                    ],
                    id="sample-info",
                    style={
                        "width": "400px",
                        "borderCollapse": "separate",
                        "borderSpacing": "0",
                        "border": "1px solid #d1d5db",
                        "borderRadius": "8px",
                        "overflow": "hidden",
                        "boxShadow": "0 2px 6px rgba(0, 0, 0, 0.08)",
                        "margin": "12px",
                    },
                ),
            ],
            style={
                "display": "flex",
                "alignItems": "top",
                "gap": "12px",
                "padding": "12px",
            },
        ),
        dcc.Checklist(
            id="details-settings",
            options=[
                {"label": "Show Sample Info", "value": "info"},
                {"label": "Show Image Saliency", "value": "saliency-image"},
                {"label": "Show Caption Saliency", "value": "saliency-caption"},
                {"label": "Show Concept Predictions", "value": "concept-predictions"},
            ],
            value=["info"],
            inline=True,
            style={
                "padding": "12px",
            },
        ),
        html.Div(
            [
                html.H2("Image Saliency"),
                html.Div(
                    [
                        dcc.Checklist(
                            id="saliency-contour",
                            options=[{"label": "Show contours", "value": "enabled"}],
                            value=["enabled"],
                            inline=True,
                        ),
                        html.Label("Overlay color:", htmlFor="saliency-color"),
                        dcc.Input(
                            id="saliency-color",
                            type="color",
                            value="#1c7bc4",
                            style={"width": "50px", "height": "36px", "border": "none"},
                        ),
                    ],
                    style={
                        "display": "flex",
                        "alignItems": "center",
                        "gap": "12px",
                        "paddingTop": "12px",
                    },
                ),
                html.Img(
                    id="saliency-maps",
                    style={"maxWidth": "1200px", "width": "100%", "height": "auto"},
                ),
            ],
            id="saliency-maps-container",
            style={
                "padding": "12px",
            },
        ),
        html.Div(
            [
                html.H2("Caption Saliency"),
                html.Table([html.Tbody(id="saliency-caption-table")]),
                html.P([
                    html.Span("positive contribution", style={
                        "background": "rgba(37,125,224,.65)",
                        "padding": "2px 6px",
                    }),
                    html.Span("negative contribution", style={
                        "background": "rgba(220,60,61,.65)",
                        "padding": "2px 6px",
                    })
                ])
            ],
            id="saliency-caption-container",
            style={
                "gap": "12px",
                "padding": "12px",
            },
        ),
        html.Div(
            [
                html.H2("Predicted Concepts"),
                html.Table([html.Tbody(id="concept-predictions-table")]),
            ],
            id="concept-predictions-container",
            style={
                "gap": "12px",
                "padding": "12px",
            },
        ),
    ],
    style={
        "backgroundColor": "white",
        "minHeight": "100vh",
    },
)

concept_colors = []
@app.callback(
    Output("scatter", "figure"),
    Input("concepts-filter", "value"),
    Input("color-mode", "value"),
    Input("projection-mode", "value"),
    Input("similarity-range-image-caption", "value"),
    Input("similarity-range-image-concepts", "value"),
    Input("similarity-range-image-captionconcepts", "value"),
    Input("simdiff-range-caption", "value"),
    Input("simdiff-range-concepts", "value")
)
def update_scatter(selected, color_mode, projection_mode, sim_range_img_caption, sim_range_img_concepts,
                    sim_range_img_captionconcepts, simdiff_range_caption, simdiff_range_concepts):
    global concept_colors
    mask = (
        (image_caption_similarities >= sim_range_img_caption[0]) & (image_caption_similarities <= sim_range_img_caption[1]) &
        (image_concepts_similarities >= sim_range_img_concepts[0]) & (image_concepts_similarities <= sim_range_img_concepts[1]) &
        (image_captionconcepts_similarities >= sim_range_img_captionconcepts[0]) & (image_captionconcepts_similarities <= sim_range_img_captionconcepts[1]) &
        (simdiff_caption >= simdiff_range_caption[0]) & (simdiff_caption <= simdiff_range_caption[1]) &
        (simdiff_concepts >= simdiff_range_concepts[0]) & (simdiff_concepts <= simdiff_range_concepts[1])
    )

    if projection_mode == "umap_image":
        points = umap_roco_image[:samples]
    elif projection_mode == "umap_caption":
        points = umap_roco_caption[:samples]
    elif projection_mode == "tsne_image":
        points = tsne_roco_image[:samples]
    elif projection_mode == "tsne_caption":
        points = tsne_roco_caption[:samples]
    elif projection_mode == "pca_image":
        points = pca_roco_image[:samples]
    elif projection_mode == "pca_caption":
        points = pca_roco_caption[:samples]
    elif projection_mode == "umap_concepts_pairwise_sim_jaccard":
        points = umap_roco_pairwise_sim_concepts_jaccard[:samples]
    elif projection_mode == "umap_concepts_pairwise_sim_cosine":
        points = umap_roco_pairwise_sim_concepts_cosine[:samples]
    elif projection_mode == "tsne_concepts_pairwise_sim_jaccard":
        points = tsne_roco_pairwise_sim_concepts_jaccard[:samples]
    elif projection_mode == "tsne_concepts_pairwise_sim_cosine":
        points = tsne_roco_pairwise_sim_concepts_cosine[:samples]
    elif projection_mode == "umap_image_pairwise_sim":
        points = umap_roco_pairwise_sim_image[:samples]
    elif projection_mode == "umap_caption_pairwise_sim":
        points = umap_roco_pairwise_sim_caption[:samples]
    elif projection_mode == "tsne_image_pairwise_sim":
        points = tsne_roco_pairwise_sim_image[:samples]
    elif projection_mode == "tsne_caption_pairwise_sim":
        points = tsne_roco_pairwise_sim_caption[:samples]
    else:
        raise NotImplementedError(f"Unknown projection mode: {projection_mode}")
    x_pad = (points[:, 0].max() - points[:, 0].min()) * 0.05
    y_pad = (points[:, 1].max() - points[:, 1].min()) * 0.05
    xrange = [points[:, 0].min() - x_pad, points[:, 0].max() + x_pad]
    yrange = [points[:, 1].min() - y_pad, points[:, 1].max() + y_pad]

    selected_set = {int(concept_id) for concept_id in (selected or [])}
    filtered_concepts = np.full(len(concepts), -1, dtype=int)
    if selected_set != set(unique_concepts) or color_mode in {"concept_most_common", "concept_least_common"}:
        choose_concept = min if color_mode == "concept_least_common" else max
        for i, row in enumerate(concepts):
            eligible = [int(c) for c in row if int(c) in selected_set]
            if eligible:
                filtered_concepts[i] = choose_concept(
                    eligible, key=lambda c: ds_roco_cui_counts[c]
                )
        mask = mask & (filtered_concepts != -1)

    if color_mode in {"similarity_image_caption", "similarity_image_concepts", "similarity_image_captionconcepts", "simdiff_caption", "simdiff_concepts"}:
        if color_mode == "similarity_image_caption":
            similarities = image_caption_similarities
        elif color_mode == "similarity_image_concepts":
            similarities = image_concepts_similarities
        elif color_mode == "similarity_image_captionconcepts":
            similarities = image_captionconcepts_similarities
        elif color_mode == "simdiff_caption":
            similarities = simdiff_caption
        elif color_mode == "simdiff_concepts":
            similarities = simdiff_concepts
        else:
            raise NotImplementedError(f"Unknown color mode: {color_mode}")
        fig = px.scatter(
            points[mask],
            x=0,
            y=1,
            color=similarities[mask],
            color_continuous_scale="Magma",
            range_color=[similarities.min(), similarities.max()],
            labels={"color": "Similarity"}
        )
        fig.update_traces(
            customdata=indices[mask],
            hovertemplate="%{customdata}<extra></extra>",
        )
    elif color_mode in {"concept_most_common", "concept_least_common"}:
        masked_filtered_concepts = filtered_concepts[mask]
        masked_points = points[mask]
        masked_indices = indices[mask]
        unique_filtered_concepts = sorted(
            np.unique(masked_filtered_concepts),
            key=lambda c: ds_roco_cui_counts[c],
            reverse=True,
        )
        if len(concept_colors) != len(unique_filtered_concepts):
            concept_colors = get_colors(len(unique_filtered_concepts), n_attempts=10)

        fig = go.Figure()
        for i, concept_idx in enumerate(unique_filtered_concepts):
            concept_mask = masked_filtered_concepts == concept_idx
            fig.add_trace(go.Scattergl(
                x=masked_points[concept_mask, 0],
                y=masked_points[concept_mask, 1],
                mode="markers",
                name=ds_roco_cui[concept_idx],
                marker=dict(color='#{:02x}{:02x}{:02x}'.format(*[int(c*255) for c in concept_colors[i]])),
                customdata=masked_indices[concept_mask],
                hovertemplate="%{customdata}<extra></extra>",
            ))
        if len(concept_colors) != len(unique_filtered_concepts):
            concept_colors = get_colors(len(unique_filtered_concepts), n_attempts=10)
    else:
        raise NotImplementedError(f"Unknown color mode: {color_mode}")
    fig.update_xaxes(title_text="", showgrid=False, zeroline=False, visible=False, range=xrange, autorange=False)
    fig.update_yaxes(title_text="", showgrid=False, zeroline=False, visible=False, range=yrange, autorange=False)
    fig.update_layout(
        clickmode="event",
        margin=dict(l=10, r=10, t=10, b=10),
    )
    return fig


@app.callback(
    Output("selected-point", "data"),
    Input("scatter", "clickData"),
    prevent_initial_call=True,
)
def select_point(click_data):
    if click_data is None:
        return None
    return int(click_data["points"][0]["customdata"])


def normalize(x, min_val, max_val):
    return float(np.clip((x - min_val) / (max_val - min_val), 0, 1))


@app.callback(
    [
        Output("sample-id", "children"),
        Output("sample-image", "children"),
        Output("sample-caption", "children"),
        Output("sample-concepts", "children"),
        Output("sample-sim-img-caption", "children"),
        Output("sample-sim-img-concepts", "children"),
        Output("sample-sim-img-captionconcepts", "children"),
        Output("saliency-maps", "src"),
        Output("saliency-caption-table", "children"),
        Output("concept-predictions-table", "children"),
        Output("selected-point-info", "data"),
        Output("selected-point-saliency-image", "data"),
        Output("selected-point-saliency-caption", "data"),
        Output("selected-point-predicted-concepts", "data"),
        Output("sample-info", "style"),
        Output("saliency-maps-container", "style"),
        Output("saliency-caption-container", "style"),
        Output("concept-predictions-container", "style"),
    ],
    Input("selected-point", "data"),
    Input("saliency-contour", "value"),
    Input("saliency-color", "value"),
    Input("details-settings", "value"),
    State("selected-point-info", "data"),
    State("selected-point-saliency-image", "data"),
    State("selected-point-saliency-caption", "data"),
    State("selected-point-predicted-concepts", "data")
)
def update_table(selected_point, saliency_contour, saliency_color, details_settings, 
                 selected_point_info, selected_point_saliency_image, selected_point_saliency_caption, selected_point_predicted_concepts):
    sample_info_style = Patch()
    sample_info_style['display'] = "table" if "info" in details_settings else "none"
    saliency_maps_container_style = Patch()
    saliency_maps_container_style['display'] = "block" if "saliency-image" in details_settings else "none"
    saliency_caption_container_style = Patch()
    saliency_caption_container_style['display'] = "block" if "saliency-caption" in details_settings else "none"
    concept_predictions_container_style = Patch()
    concept_predictions_container_style['display'] = "block" if "concept-predictions" in details_settings else "none"
    if selected_point is None:
        return (no_update,)*14 + (sample_info_style, saliency_maps_container_style, saliency_caption_container_style, concept_predictions_container_style)
    sample_id = no_update
    sample_image = no_update
    sample_caption = no_update
    sample_concepts = no_update
    sample_sim_img_caption = no_update
    sample_sim_img_concepts = no_update
    sample_sim_img_captionconcepts = no_update
    sample_saliency_maps = no_update
    sample_saliency_caption = no_update
    sample_concept_predictions = no_update
    selected_point_info_return = no_update
    selected_point_saliency_image_return = no_update
    selected_point_saliency_caption_return = no_update
    selected_point_predicted_concepts_return = no_update

    concepts = set(ds_roco[selected_point]['concepts_manual'])
    if "info" in details_settings and selected_point_info != selected_point:
        selected_point_info_return = selected_point
        sample_id = f"{ds_roco[selected_point]['id']} ({selected_point})"
        sample_image = html.Div([html.Img(
            src=pil_to_base64(ds_roco[selected_point]['image']),
            style={
                "maxWidth": "300px",
                "maxHeight": "300px",
                "objectFit": "contain",
            },
        )], style={"width": "300px"})
        sample_caption = ds_roco[selected_point]['caption']
        sample_concepts = ", ".join([ds_roco_cui[c] for c in sorted(ds_roco[selected_point]['concepts_manual'], key=lambda x: ds_roco_cui_counts[x], reverse=True)])
        sample_sim_img_caption = [html.Span(f"{image_caption_similarities[selected_point]:.3f}"),
            html.Div(
            style={
                "display": "inline-block",
                "marginLeft": "8px",
                "width": f"{200 * (image_caption_similarities[selected_point] + 1) / 2:.1f}px",
                "height": "12px",
                "backgroundColor": px.colors.sample_colorscale(
                    "Magma", [normalize(image_caption_similarities[selected_point], *image_caption_similarities_range)]
                )[0],
            }
        )]
        sample_sim_img_concepts = [html.Span(f"{image_concepts_similarities[selected_point]:.3f}"),
            html.Div(
            style={
                "display": "inline-block",
                "marginLeft": "8px",
                "width": f"{200 * (image_concepts_similarities[selected_point] + 1) / 2:.1f}px",
                "height": "12px",
                "backgroundColor": px.colors.sample_colorscale(
                    "Magma", [normalize(image_concepts_similarities[selected_point], *image_concepts_similarities_range)]
                )[0],
            }
        )]
        sample_sim_img_captionconcepts = [html.Span(f"{image_captionconcepts_similarities[selected_point]:.3f}"),
            html.Div(
            style={
                "display": "inline-block",
                "marginLeft": "8px",
                "width": f"{200 * (image_captionconcepts_similarities[selected_point] + 1) / 2:.1f}px",
                "height": "12px",
                "backgroundColor": px.colors.sample_colorscale(
                    "Magma", [normalize(image_captionconcepts_similarities[selected_point], *image_captionconcepts_similarities_range)]
                )[0],
            }
        )]
    if "saliency-image" in details_settings and selected_point_saliency_image != selected_point:
        selected_point_saliency_image_return = selected_point
        fig = V.plot_saliency_grid(roco_images_preprocessed[None,selected_point], {
            'rollout': roco_saliency_maps[None,selected_point,0],
            'gradcam': roco_saliency_maps[None,selected_point,1],
            'chefer': roco_saliency_maps[None,selected_point,2],
            'occlusion': roco_saliency_maps[None,selected_point,3]
        }, contour="enabled" in saliency_contour, color=saliency_color)
        sample_saliency_maps = matplotlib_fig_to_base64(fig)
    if "saliency-caption" in details_settings and selected_point_saliency_caption != selected_point:
        selected_point_saliency_caption_return = selected_point
        sample_saliency_caption = [
            html.Tr([
                html.Td(f"{method}: "),
                html.Td([
                    V.visualize_token_attribution_precomputed(ds_roco[selected_point]["caption"], *roco_caption_saliency[method][selected_point])
                ]),
            ])
            for method in roco_caption_saliency.keys() if len(roco_caption_saliency[method][selected_point][0]) > 0
        ]
    if "concept-predictions" in details_settings and selected_point_predicted_concepts != selected_point:
        selected_point_predicted_concepts_return = selected_point
        with torch.no_grad():
            #concept_predictions_image = ((logit_scale * roco_cui_embeddings @ roco_image_embeddings[selected_point].unsqueeze(-1)).squeeze(1)).softmax(dim=-1).cpu().detach().numpy()
            concept_predictions_image = ((roco_cui_embeddings @ roco_image_embeddings[selected_point].unsqueeze(-1)).squeeze(1)).cpu().detach().numpy()
            #concept_predictions_caption = ((logit_scale * roco_cui_embeddings @ roco_caption_embeddings[selected_point].unsqueeze(-1)).squeeze(1)).softmax(dim=-1).cpu().detach().numpy()
            concept_predictions_caption = ((roco_cui_embeddings @ roco_caption_embeddings[selected_point].unsqueeze(-1)).squeeze(1)).cpu().detach().numpy()
        concept_predictions_image_sorted_indices = np.argsort(concept_predictions_image)[::-1]
        concept_predictions_caption_sorted_indices = np.argsort(concept_predictions_caption)[::-1]
        sample_concept_predictions = ([
            html.Tr([
                html.Th("From Image: "),
                html.Th(),
                html.Th(),
                html.Th("From Caption: ", style={"paddingLeft": "20px"}),
                html.Th(),
                html.Th(),
            ])
        ] + 
        [
            html.Tr([
                html.Td(f"{ds_roco_cui[concept_predictions_image_sorted_indices[i]]}: ", 
                        style=({} if concept_predictions_image_sorted_indices[i] not in concepts else {"color": "#660200", "fontWeight": "bold"})),
                html.Td([
                    f"{(concept_predictions_image[concept_predictions_image_sorted_indices[i]]):.3f}"
                ]),
                html.Td(
                    html.Div(
                        style={
                            "width": f"{200 * (concept_predictions_image[concept_predictions_image_sorted_indices[i]] + 1) / 2:.1f}px",
                            "height": "12px",
                            "backgroundColor": px.colors.sample_colorscale(
                                "Magma", [normalize(concept_predictions_image[concept_predictions_image_sorted_indices[i]], -1, 1)]
                            )[0],
                        }
                    )
                ),
                html.Td(f"{ds_roco_cui[concept_predictions_caption_sorted_indices[i]]}: ", 
                        style=({"paddingLeft": "20px"} if concept_predictions_caption_sorted_indices[i] not in concepts else 
                        {"paddingLeft": "20px", "color": "#660200", "fontWeight": "bold"})),
                html.Td([
                    f"{(concept_predictions_caption[concept_predictions_caption_sorted_indices[i]]):.3f}"
                ]),
                html.Td(
                    html.Div(
                        style={
                            "width": f"{200 * (concept_predictions_caption[concept_predictions_caption_sorted_indices[i]] + 1) / 2:.1f}px",
                            "height": "12px",
                            "backgroundColor": px.colors.sample_colorscale(
                                "Magma", [normalize(concept_predictions_caption[concept_predictions_caption_sorted_indices[i]], -1, 1)]
                            )[0],
                        }
                    )
                ),
            ],
            style={"backgroundColor": "#f9fafb"} if i % 2 == 0 else {"backgroundColor": "white"})
            for i in range(len(concept_predictions_image_sorted_indices))
        ])
    return (
        sample_id,
        sample_image,
        sample_caption,
        sample_concepts,
        sample_sim_img_caption,
        sample_sim_img_concepts,
        sample_sim_img_captionconcepts,
        sample_saliency_maps,
        sample_saliency_caption,
        sample_concept_predictions,
        selected_point_info_return,
        selected_point_saliency_image_return,
        selected_point_saliency_caption_return,
        selected_point_predicted_concepts_return,
        sample_info_style,
        saliency_maps_container_style,
        saliency_caption_container_style,
        concept_predictions_container_style
    )

app.run(port=8052)
