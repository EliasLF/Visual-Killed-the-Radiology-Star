# Subgroup 2 — Notebook guide

## Which files to open

Use the updated Phase I notebooks and `Phase2_Subgroup2.ipynb` for the final investigations. Older Phase I notebooks may remain for reference; they should not be confused with the updated versions.

| Notebook | Purpose |
|---|---|
| `Phase1_experiment1_zero_shot_updated.ipynb` | Phase I: modality classification |
| Updated Phase I text-to-image retrieval notebook (filename begins `Phase1_experiment2_`) | Phase I: retrieval behaviour |
| `Phase2_Subgroup2.ipynb` | Phase II: human-only investigation |

See [Phase I findings](PHASE1_FINDINGS.md) for a selection of existing static figures.

## Phase I: environment and data

Use the existing `requirements.txt` and `setup_env.py` in this directory according to the project setup. The contents of these setup files were not checked for this guide.

Both Phase I notebooks expect these validation files relative to the notebook working directory:

```text
data/ROCOv2/
    valid_images.zip
    valid_captions.csv
    valid_concepts_manual.csv
```

The notebooks read images directly from the ZIP archive. They use the pretrained model `hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` and a context length of 256. Model files must be available locally or downloaded when first loaded.

## Phase I: execution order

1. Open the updated classification notebook, check `DATA_DIR` and execute cells in order. The saved configuration uses seed 42, balanced sampling and up to 40 images per class.
2. Open the updated retrieval notebook, check `DATA_DIR` and execute cells in order. The saved configuration uses seed 42, a 1,000-image gallery and 500 evaluation queries.
3. Check outputs against the saved notebook results. The retrieval notebook can reuse cached image embeddings; keep only caches compatible with the model and images being evaluated.

Both Phase I notebooks use `outputs/` for generated results and embedding caches. The classification notebook writes `exp1_predictions.csv`, `exp1_error_analysis.csv`, `exp1_error_analysis.md` and `exp1_image_embeddings.npz`; the retrieval notebook writes `retrieval_per_query.csv`, `retrieval_summary.csv` and uses `valid_image_embeddings.npz`.

## Before submission

- Confirm that the updated filenames match the repository versions.
- Check that local data paths and the Python environment are correct.
- Independently verify that all notebooks run from a fresh kernel. The Phase II authors should verify their own setup and results.
- Avoid committing large model weights, datasets and temporary caches unless explicitly required.

This guide describes existing Phase I configuration and file organization. It does not modify any notebook, provide Phase II implementation or certify a fresh run.
