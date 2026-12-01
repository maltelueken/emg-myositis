# Machine learning pipeline to distinguish myositis from mimic patients using electromyography

This repository contains code for training a machine learning pipeline to classify myositis vs. mimic patients based on electromyography variables. The annotated pipeline is in [`ml_workflow.Rmd`](ml_workflow.Rmd) and the generated HTML in [`ml_workflow.html`](ml_workflow.html).

The session information (e.g., for versions of used R packages) is in [`sessioninfo.txt`](sessioninfo.txt).

## Data availability

Because of privacy reasons, the raw data to run the pipeline are only available upon request by qualified investigators.

## Generative AI usage

Claude Opus 4.5-5.5 has been used to verify the correctness of the pipeline and to implement the custom predictor threshold tuning in `step_predictor_best_thr.R`.

## Copyright

2026, Amsterdam University Medical Center
