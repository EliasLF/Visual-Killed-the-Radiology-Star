# Generative AI Interaction Report – Subgroup 1 (AI-assisted in Phase 2)

## 1. Tools Used

During Phase 2, our subgroup used three Generative AI tools:

- **ChatGPT** : https://chatgpt.com/
- **Claude.ai** : https://claude.ai/
- **GitHub Copilot** :https://github.com/features/copilot


## 2. Prototyping and Ideas

Without proving much of our own explanations we generated ideas for new experiments and visualizations.
Simple prompts without much of our direct input worked also.

- "<included midpoint notebook> This was our submission for phase 1 no AI use -> investigating the model (BiomedClip) on the RocoV2 dataset. 
For phase 1 we had to analyze only the output of model and analyze interesting patterns that we see. <br> <included Phase 2 instructions from moodle> <br>Give me some ideas what we can do for Phase 2:"
- 

## 3. Refining prototypes

These prototypes often didn't include everything we wanted to see, and it was much easier to prompt again than to implement it ourselves, because of the complexity of the generated code.

- "for the Deletion Test it shows only rollout/gradcam/chefer and not occlusion.
If i wanted to include occlusion what would I have to do, with trying to rerun as little other codecells as possible."
- "Implement one image after [0, 0.3, 0.5, 0.8, 1] of patches have been removed for one given SAL_METHOD
Best would be if you could just add one codecell that I can append to the notebook."

## 4. Explaining phenomena via AI

We also tried to use AI to explain phenomena we observed, but this was not really helpful. It was still often better to "google" ourself to an answer, but understand the underlying mechanisms.

- "In this plot it shows what happens if you remove the most salient patch for 3 salient methods. 
1.) Can you explain why the image@text similarity increases again to high values when the whole image has been removed?<br>
2.) why does it only show a lowered score after about half of the image has been removed."
