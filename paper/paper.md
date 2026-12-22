---
title: "LLM Internals & Uncertainty Labs: A Five-Part White-Box Curriculum from Hidden States to Selective Abstention"
tags:
  - Python
  - large language models
  - uncertainty quantification
  - calibration
  - mechanistic interpretability
  - open educational resources
authors:
  - name: Sarthak Chawande
    orcid: 0009-0009-3164-5526
    corresponding: true
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 22 December 2026
bibliography: paper.bib
---

# Summary

Modern instruction-tuned large language models (LLMs) answer well-known facts and complete guesses in equally fluent, declarative prose. For students and practitioners building reliable AI systems, reading surface text alone obscures both *how* the transformer assembled its answer and *how uncertain* each internal decision was. **LLM Internals & Uncertainty Labs** is an open-source, five-part computational learning curriculum ("coding to learn") that guides learners beneath the generated string of a real open-weight instruction-tuned transformer (`Qwen2.5-1.5B-Instruct`; @yang2024qwen25). Across 24 reproducible experiments, learners extract internal residual-stream representations and attention routing matrices, audit token-level vocabulary distributions, cluster multi-sample generations by semantic equivalence, test probability honesty via calibration decompositions, and construct selective abstention gates that bound downstream error rates.

# Statement of Need

Most open educational materials on language models fall into one of two disconnected tiers. Foundational deep-learning courses teach transformer mechanics by training tiny character- or small-vocabulary models from scratch, which rarely exhibit the RLHF logit sharpening, verbalized overconfidence, or fluent hallucinations of modern instruction-tuned assistants. Conversely, applied LLM engineering courses treat deployed models as opaque black-box text APIs, teaching prompt engineering or retrieval workflows without opening the forward pass. As a result, students frequently conflate fundamentally distinct quantities: positional attention weights versus causal importance, lexical paraphrasing entropy versus epistemic ignorance, discrimination (AUROC) versus probability calibration (ECE), and discrete majority voting versus continuous risk-controlled abstention.

**LLM Internals & Uncertainty Labs** bridges this pedagogical gap for upper-division undergraduate students, graduate machine-learning and natural-language-processing students, and practicing ML engineers who know Python and elementary probability. By holding a single 1.5-billion-parameter model (`Qwen2.5-1.5B-Instruct`, 28 transformer layers, hidden dimension 1,536) frozen across all five modules, learners observe how uncertainty signals originate inside the network and propagate all the way to operational decision-making—without needing multi-GPU cluster hardware or paid API keys.

# Learning Objectives and Instructional Design

The curriculum is structured as five progressive, self-contained laboratory modules, each pairing clean Python source code (`src/`), automated offline and live verification tests (`tests/`), pre-computed CSV tables and diagnostic plots (`results/`), and an interactive Jupyter notebook (`notebooks/`) ending with hands-on student exercises:

1. **Lab 01 — Attention Specialization & Hidden-State Probes (`01-extract-attention-hidden-states`).** Using 612 length-matched polysemous sentence pairs across 18 ambiguous English words (e.g., *river bank* vs. *savings bank*), learners inspect all 336 attention heads and 29 representation depths. They discover structural head specialization—such as previous-token induction heads and first-token attention sinks [@xiao2024sinks]—and train cross-validated linear probes [@alain2017probes] whose sense-disambiguation accuracy climbs from 50.0% at the static Depth-0 embedding to 99.2% at Depth 28.
2. **Lab 02 — Token Entropy, Log-Probabilities & Length Bias (`02-token-entropy-and-logprobs`).** Moving to the vocabulary projection (`lm_head`), learners verify exact numerical agreement between step-by-step KV-cache decoding and teacher-forced prefill across 215 controlled prompts. Experiments contrast raw sequence log-likelihoods against localized answer-span scoring, exposing how verbose sentence templates penalize raw sequence probability while echoed boilerplate masks factual guesses, and demonstrating how prompt entity surprisal flags fabricated names *before* generation begins.
3. **Lab 03 — Multi-Answer Sampling, Semantic Entropy & Verbalized Confidence (`03-multi-answer-confidence`).** Sampling $K = 8$ stochastic completions across 180 prompts (2,088 total completions), learners implement label-free semantic clustering to separate *lexical uncertainty* (eight different phrasings of one physical law collapsing into one meaning cluster at 0.00 bits) from *epistemic uncertainty* [@wang2023selfconsistency; @kuhn2023semantic], and benchmark distributional agreement against verbalized `0–100%` self-confidence prompts [@kadavath2022mostly; @xiong2024verbalized].
4. **Lab 04 — Probability Calibration & Post-Hoc Scaling (`04-calibration-experiment`).** Across a 240-question five-tier difficulty benchmark, learners build reliability diagrams, compute Expected and Adaptive Calibration Error (ECE) and exact Murphy decompositions of the Brier score [@brier1950verification; @murphy1973partition], and fit held-out white-box `lm_head` temperature scaling ($T^*_{\text{lm}} = 1.54 > 1.0$; @guo2017calibration), Platt scaling, and isotonic regression [@niculescumizil2005good], including leave-one-tier-out domain-shift stress tests.
5. **Lab 05 — White-Box Error Prediction & Selective Abstention (`05-confidence-error-prediction`).** Uniting signals from Labs 01–04, learners probe all 29 hidden depths for mistake detection (peaking in upper-middle layers 19–20 rather than the final layer) and construct selective risk–coverage curves [@geifman2017selective] (\autoref{fig:risk_coverage}). Learners see why discrete $K = 5$ voting fails strict $\le 2\%$ error budgets due to unanimous misconceptions, whereas continuous single-pass white-box fusion safely automates 53.8% of traffic at 98.5% selective accuracy—and why uncontested false memories define the hard ceiling of intrinsic uncertainty.

![Selective risk--coverage abstention curves and maximum safe coverage achieved under strict error budgets in Lab 05.\label{fig:risk_coverage}](../05-confidence-error-prediction/results/lab240/03_risk_coverage_abstention.png)

Three pedagogical habits are enforced throughout every lab:
- **Negative controls first:** Every experiment includes explicit null baselines—Depth-0 static embeddings, shuffled labels, token-count baselines, constant base-rate forecasters (0.00 ECE at 0.50 AUROC), and random/Oracle abstention bounds—so learners see what an uninformative metric looks like before interpreting real gains.
- **No ground-truth leakage:** Unsupervised clustering and feature combiners never access gold labels at inference time, and all learned probes and recalibrators are evaluated strictly out-of-fold and under leave-one-tier-out shift.
- **Explicit epistemic boundaries:** Each module concludes with an autopsy of failure modes where the measured signal breaks down.

# Delivery Modes and Instructor Adoption

To remove hardware barriers for classrooms and self-learners alike, the curriculum supports three complementary execution modes:

1. **Zero-GPU Offline Exploration (Any Laptop, <2 Minutes):** Every lab ships pre-extracted CSV measurements, executed notebooks, an offline `pytest` suite verifying metric mathematics without downloading weights, and a zero-dependency interactive browser companion (`Inside an LLM's Mind — Interactive Guide to the 5 Uncertainty Labs.html`) featuring visual walkthroughs of all 24 experiments.
2. **Turnkey Cloud GPU Replication (~5 Minutes End-to-End):** A unified Google Colab notebook (`run_all_labs_colab.ipynb`) runs live inference across all five labs on a single commodity GPU (such as a Colab T4 or L4) and renders every leaderboard and figure inline.
3. **Modular Classroom Adoption (1 to 5 Lab Sessions):** Instructors teaching NLP, trustworthy ML, or AI safety can assign the full sequence across five 60–90 minute weekly lab sessions—or adopt single standalone labs (for instance, pairing Lab 01 with a transformer architecture lecture, or pairing Labs 04–05 with a lecture on calibration and deployment guardrails). End-of-notebook coding and reflection exercises allow students to test alternative open-weight models via `--model` (e.g., `Qwen2.5-0.5B-Instruct` or `Qwen2.5-3B-Instruct`), design custom adversarial trap prompts, and justify operational abstention thresholds for high-stakes versus low-stakes applications.

# References
