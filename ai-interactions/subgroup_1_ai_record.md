# Generative AI Interaction Report – Subgroup 1 (AI-assisted in Phase 2)

- **Student 1:** Tragler Thomas k12111171
- **Student 2:** Elias Foramitti k11917423

## 1. Tools Used

During Phase 2, our subgroup used three Generative AI tools:

- **ChatGPT** : https://chatgpt.com/
- **Claude.ai** : https://claude.ai/
- **GitHub Copilot** :https://github.com/features/copilot


## 2. Prototyping and Ideas

Without providing much of our own explanations we generated ideas for new experiments and visualizations.
Simple prompts without much of our direct input worked also.

- "&lt;included midpoint notebook&gt; This was our submission for phase 1 no AI use -> investigating the model (BiomedClip) on the RocoV2 dataset. 
For phase 1 we had to analyze only the output of model and analyze interesting patterns that we see. <br> &lt;included Phase 2 instructions from moodle&gt; <br>Give me some ideas what we can do for Phase 2:"
- "I am working with BiomedCLIP, an open_clip model in pytorch consisting of a visual transformer and Bert style text transformer trained on medical image-caption pairs. I want to understand why it scores worse on certain clusters in my test set. I thought about using saliency and attention maps to show which parts of the image and which tokens in the caption are most important in certain examples. How would I do that though in pytorch and open_clip? And what other analyses and visualizations can you recommend for understanding the behaviour and internal learmed representations?"

## 3. Refining prototypes

These prototypes often didn't include everything we wanted to see, and it was much easier to prompt again than to implement it ourselves, because of the complexity of the generated code.

- "for the Deletion Test it shows only rollout/gradcam/chefer and not occlusion.
If i wanted to include occlusion what would I have to do, with trying to rerun as little other codecells as possible."
- "Implement one image after [0, 0.3, 0.5, 0.8, 1] of patches have been removed for one given SAL_METHOD
Best would be if you could just add one codecell that I can append to the notebook."
- "When clicking on a point, a section to the right of the plot should display the image, caption and concepts of the respective sample."

## 4. Explaining phenomena via AI

We also tried to use AI to explain phenomena we observed, but this was not really helpful. It was still often better to "google" ourself to an answer, but understand the underlying mechanisms.

- "In this plot it shows what happens if you remove the most salient patch for 3 salient methods. 
1.) Can you explain why the image@text similarity increases again to high values when the whole image has been removed?<br>
2.) why does it only show a lowered score after about half of the image has been removed."
- "I have implemented 4 image saliency maps for a Vision Transformer: rollout, chefer, gradcam and occlusion. Gradcam most often highlights completely different areas than the other methods. What could be causes? How can I interpret this?"
