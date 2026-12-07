# Final AI Reflection – Phase 2: Experience with Generative AI

## AI-assisted Subgroup Members (Phase 2)

Subgroup 1:
- **Student 1:** Tragler Thomas k12111171
- **Student 2:** Elias Foramitti k11917423

## 1. Introduction

During Phase 2, our subgroup used Generative AI to exchange ideas about potential experiments, discuss how to implement them, and make modifications to the generated experiments. We also used GenAI to help us understand or find possible explanations for specific phenomena.

Compared to Group2, we used GenAI less as a tool for understanding the model, dataset and visualizations, as we had already done most of that work in Phase 1. Instead, we used it primarily as a tool for implementing more complex visualizations.

## 2. Generative AI as a Brainstorming Tool

One of the most surprisingly useful applications of GenAI was using it as a brainstorming tool. Since we did not have to explain the model, dataset, or our previous work from Phase 1 explicitly, we could simply use our midpoint notebook, including our comments, thoughts, and ideas, as context for Claude. This allowed it to immediately start generating new ideas that complemented our existing work.
This also worked well with GitHub Copilot, as it had access to the entire project as context and understood many of its details, as well as the findings from Phase 1.

This allowed us to easily generate new ideas for experiments and visualizations by simply providing our experiments so far, explaining our expectations for Phase 2, and asking a simple question such as: "Give me some ideas for what we could do in Phase 2?"

To our surprise, this worked very well, and we received many new ideas for experiments.

Compared to Group 2, we had an additional brainstorming partner in the form of GenAI. While Group 2 had to rely on their own ideas and those introduced during the lectures, we could use GenAI as an additional source of ideas and inspiration. This resulted in us trying out many more experiments and visualizations than we eventually included in our final report. Group 2, on the other hand, implemented ideas they had already decided to pursue, meaning that most of their implemented ideas also made it into their final report.
Group 2 had thus a more focused approach, while we had a more exploratory approach.

## 3. Prototyping and Choosing Visualization Ideas

This approach resulted in a very long list of ideas. Some had already been mentioned in our Phase 1 notes as potential future work, while others were completely new.

With this list of ideas and their generated prototype visualizations, we could then select the most interesting ones, add our own ideas, and investigate the phenomena shown in these visualizations in more detail.

This approach introduced new experiment ideas that we had not thought of beforehand but that fit nicely into our overall story. We also did not have to spend time thinking about how to implement every single idea. Instead, we could focus on whether the visualization helped us explore the model and support our story.

## 4. Generating Powerful Visualizations via GenAI

A particularly useful application for us was using GenAI to generate complex, interactive visualizations. In Phase 1, as well as the group without AI assistance, we had to rely on static visualizations. Now, we could implement complex hooks into the model for example.

With GenAI, we were able to create more complex and interactive visualizations that allowed us to explore the model in a much more hands-on way than in Phase 1.

This allowed us to explore saliency maps and deletion tests based on them. Neither was done by the other group, as they would have been very time consuming to implement by hand. 
Which can be seen since they investigate retrievals by hand 


## 5. Limitations and Critical Evaluation

While the visualizations generated initially often looked nice, it was not always clear what they actually showed.
When a visualization was particularly demanding (e.g., generating saliency maps for all images in the dataset), GenAI often used only small subsets of the dataset without clearly stating this.
In one case, GenAI even created its own mock dataset because it could not get the visualization to work with the actual dataset.
Therefore, we had to be careful and verify what each visualization was actually showing.

AI-generated code was often overly complex and difficult to follow. As a result, it was sometimes much easier to fix errors by providing additional prompts than by debugging the code ourselves. This left us with some parts of the code where we knew that the input data was correct and the output seemed correct, but the internal workings remained somewhat of a black box.

Another limitation was that generated implementations were often difficult to encapsulate, meaning they could not easily be called independently without executing other, unrelated parts of the code.

## 6. Overall Reflection

Our biggest takeaway from Phase 2 is that GenAI is a very powerful tool for prototyping. Whenever we had an idea for a visualization, we could have a working prototype within five minutes and see whether it fit into our overall story.
If a prototype did not fit, we could quickly discard it. If it did fit, we could incorporate it into our main visualization. Creating a very fast pace to understand more of the inner workings of the model.

GenAI allowed us to create richer and more complex visualizations than what was possible for the group without AI assistance.
Compared to Group 2 and Phase 1, we did not have to spend as much time understanding the model, dataset. Instead, we could focus on using GenAI for prototyping and generating visualizations. In our opinion, this seems to be a more useful application of GenAI.

For the overall findings, both groups came to similar conclusions, but through different paths. Also each group could explain phenomena that the other group only made assumptions for.

Overall, we think GenAI is a very powerful tool for quickly analyzing and visualizing a model. However, it comes with the caveat that verifying the correctness of the generated visualizations can be very time-consuming. This was obviously much less of a concern for the group that did not use GenAI.