# LLM Internals & Uncertainty Labs

Ask a language model two questions—one it knows cold and one where it is guessing—and both replies can arrive in the same fluent, declarative prose. Text alone hides the machinery that produced the answer and the uncertainty behind each choice. To tell knowledge apart from guesswork, we have to look beneath the surface string: into the hidden vectors that build meaning across layers, the token distributions at the output head, the agreement across multiple sampled answers, and the empirical link between confidence and error.

This repository is a five-part experimental lab series investigating open-weight transformers (starting with frozen **Qwen2.5-1.5B-Instruct**) from internal representations all the way to selective abstention. Each folder is a self-contained study with reproducible code, saved measurements, and explicit methodological limits, arranged so that each lab supplies the foundation—and motivates the questions—for the next.

---

## How the five labs connect

A single forward pass transforms discrete token embeddings through layers of attention and MLP blocks into a final hidden vector, projects that vector onto vocabulary logits, and samples tokens into an answer. Uncertainty enters—and can be measured—at every stage of that pipeline:

| Lab | Stage inspected | Primary signal | Core question |
|---|---|---|---|
| **[01 · Extract Attention & Hidden States](01-extract-attention-hidden-states/)** | Transformer layers & attention heads | Attention matrices, residual-stream vectors, linear probes | How does context reshape token representations and route information across depth? |
| **[02 · Token Entropy & Logprobs](02-token-entropy-and-logprobs/)** | Language-modeling head (`lm_head`) | Token log-probabilities, top-*k* margins, Shannon entropy | How concentrated or contested is each next-token choice during generation? |
| **[03 · Multi-Answer Confidence](03-multi-answer-confidence/)** | Sampled full completions | Self-consistency, semantic clusters, weighted answer share | Does the model converge on one *meaning* across samples, or merely vary its phrasing? |
| **[04 · Calibration Experiment](04-calibration-experiment/)** | Confidence vs. ground-truth accuracy | Reliability curves, ECE, Brier score, temperature scaling | When a score says 80% confidence, is the model right 80% of the time? |
| **[05 · Confidence Error Prediction](05-confidence-error-prediction/)** | Selective decision layer | AUROC, AUPRC, risk–coverage & abstention curves | Can internal and distributional signals predict mistakes well enough to abstain safely? |

---

## Repository structure

```text
llm-uncertainty-labs/
├── README.md
├── pyproject.toml / requirements.txt
├── 01-extract-attention-hidden-states/
├── 02-token-entropy-and-logprobs/
├── 03-multi-answer-confidence/
├── 04-calibration-experiment/
└── 05-confidence-error-prediction/
```

---

## The five labs in detail

### 1. [Extract Attention Weights and Hidden States](01-extract-attention-hidden-states/)

**What the task does.** Opens up the frozen transformer during a forward pass (using eager attention so full attention matrices are materialized alongside all residual-stream states). Across 336 attention heads (28 layers × 12 heads in Qwen2.5-1.5B-Instruct) and 29 representation depths (input embedding plus 28 transformer blocks of dimension 1,536), it measures positional routing preferences, normalized attention entropy, cosine separation between identical words in different contexts, and held-out linear-probe accuracy.

**Concrete anchor.** Read *“The cat chased the mouse”* and *“The user moved the mouse.”* At depth 0, the target word starts with the exact same embedding in both sentences, giving zero cosine gap and **50.00%** classification accuracy. By depth 28, a linear probe trained on held-out pairs recovers the intended sense across 18 ambiguous words on **607 of 612 prompts (99.18%)**, while individual heads exhibit sharp structural roles—from previous-token tracking (Layer 1, Head 9 at **81.34%**) to near-total attention sinks on the first token (Layer 15, Head 6 at **99.99%**).

**Why it is important.** Every downstream probability or confidence score is computed from the final hidden state. Extracting hidden states and attention weights establishes *where* information is encoded inside the network, verifies whether the model internally distinguishes two concepts before any text is generated, and provides the rich white-box features used later for probing certainty and failure. At the same time, it teaches a foundational discipline of interpretability: separating descriptive geometry and positional habits from causal proof.

---

### 2. [Token Entropy and Log-Probabilities](02-token-entropy-and-logprobs/)

**What the task does.** Moves from the final hidden vector to the vocabulary projection at each decoding step. For prompt tokens and generated continuations alike, it records selected-token log-probabilities, probability margins between the top-1 and top-2 candidates, raw and length-normalized sequence log-likelihoods, and step-by-step Shannon entropy across the vocabulary distribution.

**Why it is important.** Greedy decoding erases distributional doubt: a token chosen with probability `0.98` and a token chosen with probability `0.26` over three near-tied alternatives look identical once rendered as text. Inspecting token logprobs and entropy exposes **local decision fragility**—pinpointing the exact token where a factual recall, number, or entity turns into a coin flip. It also highlights why raw sequence likelihood fails as a naive confidence score: multiplying step probabilities penalizes longer answers and rewards repetitive boilerplate unless normalized and localized to answer-critical spans.

---

### 3. [Multi-Answer Confidence](03-multi-answer-confidence/)

**What the task does.** Shifts the unit of measurement from single tokens to complete answers. Instead of reading one greedy decoding trace, it samples multiple stochastic completions for the same prompt and measures agreement at the answer level—comparing majority-vote frequency (self-consistency), probability-weighted answer aggregation, semantic equivalence clustering across paraphrases, and verbalized self-confidence prompts.

**Why it is important.** Token-level entropy conflates **lexical uncertainty** (many valid ways to phrase the same idea) with **epistemic uncertainty** (not knowing which claim is true). A model explaining a simple physical law may have high per-token entropy because dozens of sentence structures work equally well, yet 20 sampled generations all arrive at the same conclusion. Conversely, a model repeating a familiar misconception can show low token entropy on one path while splitting across incompatible answers under sampling. Multi-answer aggregation isolates uncertainty over *meaning* rather than *wording*.

---

### 4. [Calibration Experiment](04-calibration-experiment/)

**What the task does.** Tests whether confidence scores behave like honest probabilities when checked against ground-truth labels. Predictions are binned by confidence to construct reliability diagrams and compute Expected Calibration Error (ECE), Maximum Calibration Error (MCE), and Brier score decompositions across token-probability, multi-sample, and verbalized estimators. It then fits and evaluates post-hoc recalibration transforms—such as temperature scaling and monotonic Platt/isotonic mappings—on held-out validation splits.

**Why it is important.** Ranking predictions and stating calibrated probabilities are distinct skills. Instruction tuning and preference optimization frequently sharpen output distributions, leaving models systematically overconfident—assigning `0.95` scores to classes of questions they answer correctly only 65% of the time. Downstream systems that weigh expected risk, combine model outputs with external priors, or display confidence to human reviewers need calibrated probabilities, not unscaled logits. Calibration experiments separate **sharpness** from **reliability** and quantify how much post-hoc scaling can fix without altering the underlying model weights.

---

### 5. [Confidence-Based Error Prediction](05-confidence-error-prediction/)

**What the task does.** Puts every earlier signal to a practical decision test: predicting *before seeing ground truth* whether the model's answer is wrong. It benchmarks single indicators (minimum/mean answer logprob, peak token entropy, multi-sample agreement, calibrated confidence, and hidden-state linear probes) alongside combined feature classifiers, evaluating discrimination via AUROC and AUPRC and operational utility via **risk–coverage curves** (error rate achieved at each abstention threshold).

**Why it is important.** Calibration alone is not enough to catch errors: a model that assigns `60%` confidence to every question on a benchmark where it scores 60% has zero calibration error, yet provides zero signal about *which* 40% of answers are wrong. Real deployments need **discrimination**—separating likely mistakes from reliable answers so the system can abstain, trigger retrieval, invoke a larger verifier, or hand off to a human. Framing uncertainty as error prediction closes the loop from internal transformer mechanics ([Lab 01](01-extract-attention-hidden-states/)) to measurable reductions in failure rate.

---

## Methodological principles across the labs

- **Frozen weights, controlled inputs.** Every lab inspects the model as-is under deterministic evaluation settings (`eval()`, `inference_mode()`), isolating measurement logic from fine-tuning effects and matching controls (such as token length and balanced label pairs in [Lab 01](01-extract-attention-hidden-states/)).
- **Baselines and negative controls first.** Probes are checked against depth-0 embeddings or shuffled labels; confidence scores are checked against length baselines and uncalibrated margins; selective prediction is checked against random abstention at equal coverage.
- **Claims stop where the measurement stops.** Positional attention weights do not by themselves prove causal importance; low token entropy does not guarantee factual truth; good calibration does not guarantee high AUROC. Each lab documents its dataset boundaries and failure modes alongside its headline metrics.

---

## Getting started

Create a shared virtual environment at the repository root (or inside an individual lab folder) and install the dependencies. Pass a local checkpoint path or allow Hugging Face `transformers` to resolve `Qwen/Qwen2.5-1.5B-Instruct` automatically.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

To jump straight into the first lab, run its experiment suite and validation tests:

```powershell
cd 01-extract-attention-hidden-states
..\.venv\Scripts\python -m src.lab --output results/lab612
..\.venv\Scripts\python -m pytest -q
```

Start with **[01-extract-attention-hidden-states](01-extract-attention-hidden-states/)** to inspect how Qwen builds meaning across its 28 layers, then follow **[02](02-token-entropy-and-logprobs/)** → **[03](03-multi-answer-confidence/)** → **[04](04-calibration-experiment/)** → **[05](05-confidence-error-prediction/)** to trace how internal representations become token distributions, semantic consensus, calibrated probabilities, and reliable error detectors.
