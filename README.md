# Policy-Rule Counterfactuals after the Lucas Critique, Paper 2: What a rule change requires at second order

Tohid Atashbar. Version v1.0, 30 November 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.24672186 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.24672187 .

## What this is

A short paper (`paper/paper2_second_order.pdf`, 14 pages, with its LaTeX source) and the programs that check its
formulas (`scripts/`).

McKay and Wolf (2023) show that the responses to policy shocks predict the effect of a change of the policy rule in
a linear economy, and exactly in a nonlinear one if the responses to all shocks of all sizes are known. The paper
asks what that exact result requires at second order when the private sector is a smooth nonlinear map from the
instrument path to outcomes and only some shock experiments are available.

## What is claimed

- The second-order term of a rule counterfactual in observable quantities: one second-order response to a single
  composite shock, first-order responses, and the first-order response to a wedge computed from the data
  (Theorem 1).
- The second-order term is identified exactly when the wedge lies in the span of the shock paths; otherwise no
  linear functional of it is identified, and what is missing is a first-order problem with missing shocks
  (Theorem 2).
- With experiments along some shock directions only, the composite second-order response in direction `w` is
  identified exactly when `w w'` lies in the span of the squares of those directions; single-shock responses of all
  sizes leave the second-order counterfactual of a two-shock reform completely open (Theorem 3).
- The error of any shock combination equals a response operator applied to its observable violation of the new
  rule; an error bound for the McKay-Wolf counterfactual in a nonlinear economy (Theorem 4, Corollary 4).

## What is not claimed

- The mathematics is elementary. Theorem 1 in the spanned case is an immediate corollary of McKay and Wolf's
  Proposition A.1; the algebra of Theorem 3 is the polarisation of a quadratic form, the classical way to measure
  second-degree kernels (Rugh 1981); the estimates of Theorem 4 are Taylor and inverse-function estimates.
- Not an empirical method ready to be applied: second-order responses to composite anticipated shocks do not exist
  in current data. The results state what experiments, or what model-based responses, would be required.
- No inference theory, no real data, no machine-checked proof. Section 12 of the paper gives the limits of the
  setting. The New Keynesian example is one calibration written for this paper.

## How to check

    cd scripts
    python -X utf8 check_benchmark.py
    python -X utf8 check_identification.py
    python -X utf8 check_design.py
    python -X utf8 check_interval.py
    python -X utf8 check_bounds.py
    python -X utf8 nk_example.py

`scripts/README.md` gives what each program checks and its expected last line. To rebuild the paper:
`pdflatex paper2_second_order.tex`, twice, in `paper/`.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of the AI system Claude (Anthropic) and his own tool,
Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's
direction and step-by-step guidance; see the last section of the paper. The author is responsible for the content
and for any errors.

## Licence

Text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *Policy-Rule Counterfactuals after the Lucas Critique, Paper 2: What a rule change requires at second order.* Version 1.0, 30 November 2026. https://doi.org/10.5281/zenodo.24672186 (all versions); https://github.com/tatashbar/lucas-critique-paper-2-second-order.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
