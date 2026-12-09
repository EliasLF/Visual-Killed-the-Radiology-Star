# Phase I — Visual investigation | Subgroup 2

**Model:** BiomedCLIP · **Dataset:** ROCOv2 validation split · **Workflow:** AI-assisted

We investigate observable input–output behaviour in two tasks: zero-shot modality classification and text-to-image retrieval. The figures below are existing saved notebook outputs, not new experiments.

## 1. Where does classification fail?

| Sample | Accuracy | Macro-F1 | False angiography predictions |
|---|---:|---:|---:|
| 238 images, six modalities | 91.6% | 0.917 | 10 of 20 errors |

![Error-only confusion matrix](visualizations/classification_errors.png)

Half of the errors are predictions of angiography: four CT, four ultrasound and two X-ray images. The error-only matrix makes this concentration visible. Inspection of the images suggests that overlapping medical categories and annotation conventions may contribute to this pattern; it does not establish the cause of every error.

## 2. How sensitive are individual predictions to prompts?

![Per-image correctness across prompt sets](visualizations/prompt_sensitivity.png)

The full-name prompts achieve 96.2% accuracy; the radiology template achieves 95.4%, compared with 91.6% for default prompts. Both alternative sets fix 12 original errors, while introducing one and three new errors respectively. Green indicates agreement with the dataset label and red indicates disagreement. Only images missed by at least one prompt set are displayed.

## 3. Which caption lengths are associated with successful retrieval?

![Caption length versus target rank](visualizations/caption_length.png)

| Caption length | Queries | Recall@1 |
|---|---:|---:|
| Up to 8 words | 72 | 44.4% |
| 9–15 words | 124 | 56.5% |
| 16–30 words | 213 | 61.0% |
| More than 30 words | 91 | 74.7% |

Longer captions are associated with higher exact-image retrieval success. Caption content and modality may also influence the result; this is not a controlled experiment on length alone.

## 4. What happens when retrieval misses the exact image?

![Retrieval outcomes](visualizations/retrieval_outcomes.png)

Of 500 queries against a gallery of 1,000 images, 300 retrieve their exact target at rank 1, 190 retrieve another image of the same annotated modality, and 10 retrieve an image of a different or unknown modality. Thus 95% of the 200 top-1 misses preserve the annotated modality. Exact-image Recall@1/5/10 is 60.0% / 86.8% / 92.8%.

## Scope and limitations

- Classification uses a nearly balanced sample, not the natural validation distribution.
- Retrieval uses a reduced gallery; results are not full-dataset performance estimates.
- A label mismatch or exact-image miss is not necessarily a medically or semantically invalid match.
- All figures are static. The AI-assisted investigation focused on broadening analysis rather than interactivity.

**Source:** saved outputs in Subgroup 2's updated Phase I classification and retrieval notebooks. AI-assisted documentation of existing Phase I results.
