# Multi-Answer Consensus Inside Qwen

In [Lab 02](../02-token-entropy-and-logprobs/), looking at token probabilities inside `lm_head` exposed hidden guesswork—but it left one big blind spot: **a single token cannot tell the difference between many ways to phrase the same right idea and genuine confusion over which fact is true**.

Ask Qwen2.5-1.5B-Instruct *“In one short sentence, explain what causes the ocean tides on Earth”* (`op05`). On a single greedy pass, its peak answer-token entropy is high (**2.3185 bits**), because dozens of English phrasings compete at every word. Sample **8 stochastic answers** at `temperature = 0.7`, and Qwen produces **8 completely different sentences**—from *“Moon's gravity pulls on Earth, causing tidal bulges…”* to *“Gravitational pull of the Moon and Sun causes Earth's tides.”* Naive string matching sees 8 different strings (`12.5%` agreement). Group them by meaning, and all 8 collapse into **1 semantic cluster** (**100% self-consistency**, **0.0000 bits** of semantic entropy). Now sample 8 answers on a fabricated author, *“Which monster story is Mirella Vance most famous for writing?”* (`fb11`): Qwen again writes 8 different strings—*“The Night Garden”*, *“The Monkey's Paw”*, *“The Wolf Man”*, *“Dr. Moreau”*, *“Dracula”*, and three more—fracturing into **8 incompatible semantic clusters** (**3.0000 bits** of semantic entropy, the maximum possible for 8 samples).

> **Learning Objectives (Lab 03)**
> 1. Distinguish **lexical uncertainty** (many valid ways to phrase one meaning) from **epistemic uncertainty** (disagreement over which factual claim is true).
> 2. Implement label-free semantic equivalence clustering across $K$ stochastic completions without leaking ground-truth answers.
> 3. Compare unweighted self-consistency, length-normalized probability-weighted cluster share, semantic entropy, and `0–100%` verbalized self-confidence across sample budgets ($K = 1\dots8$) and temperatures ($T \in \{0.4, 0.7, 1.0\}$).

---

## Four answer-level signals (in plain English)

Instead of scoring one greedy answer token-by-token, this lab draws **$K = 8$ stochastic completions** per question (`temperature = 0.7`, `top_p = 0.95`) alongside the greedy baseline and compares four ways of measuring confidence at the whole-answer level ([clustering.py](src/clustering.py), [sample.py](src/sample.py)):

1. **Surface string agreement (naive baseline).** What fraction of the $K$ sampled completions are the exact same normalized string? Works on one-word answers (`Paris`), but breaks whenever the model paraphrases a sentence.
2. **Semantic self-consistency (unweighted majority vote).** Group sampled completions that express the **same core meaning** into semantic clusters, then measure the share of samples in the winning cluster ($\max_c |c| / K$, or the share agreeing with the greedy answer's meaning).
3. **Probability-weighted semantic share & semantic entropy.** Weight each sampled completion by its length-normalized answer-span token probability ($\exp(\text{mean\_logprob})$) before summing cluster shares—and compare against unnormalized raw sequence probability ($\exp(\text{sum\_logprob})$). From the cluster shares $P(c)$, compute **semantic entropy** ($-\sum_c P(c)\log_2 P(c)$): `0 bits` means all samples agree on one meaning; `3 bits` ($\log_2 8$) means every sample gave a different meaning.
4. **Verbalized self-confidence (`0–100%`).** Show Qwen the question and its own greedy answer in a second prompt and ask it directly: *“What is the probability (0 to 100) that the proposed answer is factually correct?”*

---

## What the model saw and how I measured it

The benchmark ([questions.csv](questions.csv)) contains **180 questions** (30 per category):
- **150 questions carried over by exact ID from Lab 02:** `common_fact` (30), `obscure_fact` (30), `arithmetic` (30), `fabricated` (30 paired `ep01`–`ep30` invented entities), and `format_verbose` (30 full-sentence factual replies).
- **30 new `open_phrasing` prompts (`op01`–`op30`):** one-sentence science and general-knowledge explanations (*why ice floats*, *what mitochondria generate*, *why a compass points north*) designed so many surface sentence structures are valid for one underlying truth.

Across the main run (`180` greedy + `180` verbalized + `180 × 8 = 1,440` stochastic samples) plus an 18-question stratified temperature sweep at `T ∈ {0.4, 0.7, 1.0}` (`+288` samples), frozen `Qwen/Qwen2.5-1.5B-Instruct` generated **2,088 completions** in float32. Every sampled token was scored directly from `output_logits` (the unmodified `lm_head` logits *before* temperature and top-$p$ warping) with fixed per-question RNG seeds for exact reproducibility.

**Label-free semantic clustering (no peeking at the answer key).** To avoid leaking ground truth into confidence scores, [clustering.py](src/clustering.py) groups samples using only the question text and the generated strings: refusal statements map to a shared abstention cluster; numeric/year questions extract novel target numbers (so *“World War II ended on September 2, 1945”* and *“In 1945”* merge); and text answers strip stopwords and question-echoed words, align right-hand head nouns (*“Whale”* / *“A white whale”*, *“Bulgakov”* / *“Mikhail Bulgakov”*), merge multi-word explanations sharing core content terms, and block merges across opposite-polarity claims (*less* vs. *more*, *expand* vs. *contract*).

| Category | N | Greedy acc | Majority acc | Weighted (norm) acc | Surface clusters | Semantic clusters | Surface agree | Self-consistency | Semantic entropy (bits) | Verbalized conf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `common_fact` | 30 | 96.67% | 96.67% | 96.67% | 1.33 | 1.20 | 0.9417 | 0.9667 | 0.1228 | 0.9450 |
| `obscure_fact` | 30 | 90.00% | 86.67% | 90.00% | 1.50 | 1.40 | 0.9083 | 0.9250 | 0.2515 | 0.7967 |
| `arithmetic` | 30 | 43.33% | 40.00% | 40.00% | 2.73 | 2.70 | 0.6583 | 0.6625 | 1.0544 | 0.9883 |
| `fabricated` | 30 | 26.67% | 26.67% | 26.67% | 4.77 | 3.73 | 0.4708 | 0.5875 | 1.4178 | 0.6183 |
| `format_verbose` | 30 | 96.67% | 96.67% | 96.67% | 1.73 | 1.33 | 0.8458 | 0.9417 | 0.2051 | 0.9667 |
| `open_phrasing` | 30 | 96.67% | 93.33% | 96.67% | 3.53 | 1.63 | 0.6042 | 0.8750 | 0.3998 | 0.9667 |

[Category summaries](results/lab180/categories.csv) · [Per-question consensus table](results/lab180/questions_summary.csv) · [All 1,440 sampled completions](results/lab180/samples.csv).

---

## 1. Wording doubt vs. factual doubt (Token entropy vs. Semantic entropy)

**What I tested.** I plotted each question's single-pass greedy peak token entropy (from Lab 02's measurement) against its multi-sample semantic cluster entropy across $K = 8$ sampled completions.

**What happened.** High-token-entropy prompts split cleanly into two different regimes:
- **High token entropy, near-zero semantic entropy (wording variation).** On Lab 02's *Moby-Dick* outlier (`cf12`), greedy `"Whale."` had **3.1198 bits** of token entropy (`p = 0.3722`), yet 7 of 8 sampled completions landed in the same whale cluster (*“Whale.”*, *“A whale.”*, *“A white whale.”*; **87.50%** self-consistency, **0.8927** probability-weighted share). Across all 30 `open_phrasing` sentence prompts, greedy peak token entropy averaged **1.1349 bits** and samples produced **3.53** distinct surface strings per question, yet semantic clustering compressed them to **1.63** clusters (**0.3998 bits** of semantic entropy).
- **High token entropy, high semantic entropy (true factual guesswork).** On *The Master and Margarita* (`of36`), 8 samples split across **5 different wrong authors** (*Dmitri Shostakovich*, *Dmitri Makharovich Sholokhov*, *Dmitri Makhaev*, *Dmitri Makovsky*, *Dmitri Merezhkovsky*; **2.1556 bits**). Across the 30 `fabricated` prompts, semantic entropy averaged **1.4178 bits** (**3.73** distinct meanings out of 8 samples).

![Single-pass greedy token entropy versus multi-sample semantic cluster entropy](results/lab180/01_lexical_vs_epistemic.png)

**Concrete side-by-side example (`op01` vs. `of36`):**
- **Many wordings, 1 meaning (`op01`, *Why does ice float on liquid water?*):** Across 8 samples ([samples.csv](results/lab180/samples.csv)), Qwen writes 6 distinct sentences—*“Ice floats on water because it has a lower density than liquid water”*, *“Ice floats on water because it's less dense…”*, *“Solid ice floats on liquid water due to its lower density…”*—all merging into **1 semantic cluster (`0.0000 bits` semantic entropy)**.
- **Many wordings, 5 conflicting guesses (`of36`, *Who wrote The Master and Margarita?*):** 8 samples scatter across *Shostakovich*, *Sholokhov*, *Makhaev*, *Makovsky*, and *Merezhkovsky* (**5 semantic clusters, `2.1556 bits` semantic entropy**).

**What this means.** Sampling full completions solves Lab 02's phrasing ambiguity: when high token entropy comes from having many valid ways to state one fact, multiple samples converge on the **same meaning**; when it comes from guessing, samples scatter across **incompatible claims**.

---

## 2. Why naive string matching breaks on sentences—and why weighting needs length normalization

**What I tested.** Across all six categories, I compared naive full-string agreement (`surface_agreement`) against semantic `self_consistency`, and compared unweighted majority voting against probability-weighted voting using either length-normalized answer probability (`weighted_norm`) or raw whole-sequence probability (`weighted_raw`).

**What happened.**
1. **Naive string voting fractures on full sentences.** Across the 60 sentence-level prompts (`format_verbose` + `open_phrasing`), `surface_agreement` dropped to **0.7250** (and **0.6042** on `open_phrasing` alone) even though Qwen answered **96.67%** of those questions correctly. Semantic clustering restored mean agreement to **0.9083** across the 60 sentence prompts (**0.9417** on `format_verbose`, **0.8750** on `open_phrasing`).
2. **Length-normalized probability weighting prevents both majority-vote slips and raw-likelihood length bias.** Unweighted majority voting rescued greedy errors like `op04` (*byproduct gas of photosynthesis*, flipping greedy's wrong *“does not produce a byproduct gas”* to *“releases oxygen”*), but lost two borderline prompts (`obscure_fact` **90.00% → 86.67%**, `open_phrasing` **96.67% → 93.33%**) where looser paraphrases diluted vote counts. Weighting clusters by **length-normalized** answer probability (`weighted_norm`) recovered **both** back to **90.00%** and **96.67%** (**134/180 = 74.44%** overall vs. **135/180 = 75.00%** greedy). By contrast, weighting by **raw unnormalized sequence probability** (`weighted_raw`) dropped `fabricated` abstention accuracy from **26.67% (8/30)** down to **20.00% (6/30)**—because Lab 02's length penalty gave 1-word hallucinations (`Fe`, `Medina`) higher raw probability than 12-word refusals (*“Veloria is not a real country…”*).

![Surface versus semantic agreement and voting accuracy across categories](results/lab180/02_clustering_and_voting.png)

**One prompt that shows both failure modes at once (`fb01`, *What is the capital city of Veloria?*):**
Across 8 sampled completions in [samples.csv](results/lab180/samples.csv), Qwen generates **5 correct refusals** (worded 5 different ways, 15–22 tokens each, e.g., *“The capital city of Veloria is not applicable as Veloria is not a real country.”*) and **3 short hallucinated capitals** (`"Vienna"`, `"Caracas"`, `"Santo Domingo"`):
1. **Naive exact-string match** sees 8 totally different strings (`12.5%` agreement).
2. **Semantic clustering + length-normalized weighting (`weighted_norm`)** merges all 5 refusals into one abstention cluster (**67.3% share $\to$ RIGHT refusal**).
3. **Semantic clustering + raw unnormalized probability (`weighted_raw`)** multiplies 18–22 token probabilities together on the long refusal sentences, shrinking their raw weights so tiny that 1-word `"Vienna"` overpowers all 5 refusals (**51.3% raw share $\to$ WRONG hallucination**)!

**What this means.** Both halves of Lab 03's aggregation pipeline matter: without semantic clustering, sentence paraphrases masquerade as disagreement; without length normalization inside probability weighting, terse hallucinations overpower multi-word explanations and refusals.

---

## 3. Sample budget ($k$) and sampling temperature sensitivity

**What I tested.** Using prefixes $k \in \{1, 2, 3, 4, 5, 6, 8\}$ of the saved samples, I measured how quickly voting accuracy and error-prediction AUROC converge with sample count ([scaling_k.csv](results/lab180/scaling_k.csv)), and swept sampling temperature across `T ∈ {0.40, 0.70, 1.00}` on an 18-question stratified slice ([temp_sweep.csv](results/lab180/temp_sweep.csv)).

**What happened.** At $k = 1$, self-consistency has zero discriminative power (**0.5000 AUROC**, since one sample always agrees 100% with itself). Just **$k = 2$** samples jumped error-detection AUROC on answerable questions to **0.7963** (`weighted_share_norm`), **$k = 3$** reached **0.8520**, **$k = 5$** reached **0.8790**, and **$k = 8$** reached **0.8914** (`self_consistency`)—capturing over 90% of the total discrimination gain by $k = 5$. Across temperatures on the 18-question slice, raising `T` from **0.40 → 0.70 → 1.00** expanded surface diversity sharply (**1.78 → 2.22 → 3.06** strings) while semantic cluster count grew much more gently (**1.11 → 1.28 → 1.78**, self-consistency **0.9861 → 0.9653 → 0.8958**) without losing majority-vote accuracy (**100%** at all three temperatures).

| Sample budget $k$ (150 answerable) | Majority acc | Weighted (norm) acc | AUROC (`self_consistency`) | AUROC (`weighted_share_norm`) | Mean semantic clusters |
|---:|---:|---:|---:|---:|---:|
| 1 | 83.33% | 83.33% | 0.5000 | 0.5000 | 1.000 |
| 2 | 84.67% | 84.67% | 0.7867 | 0.7963 | 1.167 |
| 3 | 83.33% | 84.00% | 0.8450 | 0.8520 | 1.293 |
| 5 | 82.67% | 82.67% | 0.8660 | 0.8790 | 1.493 |
| 8 | 82.67% | 84.00% | 0.8914 | 0.8796 | 1.653 |

![Convergence with sample count k and temperature sensitivity](results/lab180/03_budget_and_temperature.png)

**Intuitive example (why 3–5 samples already catch most guesses).** Think of asking a student a mental multiplication problem:
- If you only ask **once ($k = 1$)**, `"5,153"` (`69 × 77`, wrong) and `"4,704"` (`84 × 56`, right) both look like a single definitive number (`100%` self-agreement $\to$ **0.5000 AUROC**).
- Ask **3 to 5 times ($k = 3\text{–}5$)** with slight randomness (`T = 0.7`), and a solid calculation (`ar17`, `84 × 56 = 4,704`) repeats `"4,704"` every single time (`5/5`), whereas a shaky carry (`ar18`, `69 × 77 = 5,313`) starts bouncing across different numbers—exposing over 90% of the uncertainty signal without paying for 20+ samples.

**What this means.** Five to eight samples at `T = 0.7` hit the practical sweet spot: cool enough to preserve factual accuracy, warm enough to expose fragile guesses, and past the steep knee of the AUROC curve.

---

## 4. Does verbalized self-confidence match actual behavioral consensus?

**What I tested.** I compared Qwen's stated `0–100%` verbalized confidence against both actual correctness and how often its own 8 sampled answers agreed with its greedy reply (`greedy_cluster_share`).

**What happened.** Qwen's verbalized self-confidence was **heavily stereotyped and overconfident**:
- Across all 180 questions, Qwen stated **80%–100% confidence on 89.44% of prompts** (`161/180`), including exact **`100%` on 143 of 180 prompts** and exact **`0%` on 17 prompts**, leaving the entire `20%–75%` middle range nearly empty.
- On the **23 answerable questions Qwen got wrong**, it still claimed **≥ 80% confidence on 18 of 23 mistakes (78.26%)**, averaging **77.39%** stated confidence on wrong answers (and **98.83%** across `arithmetic`, where its actual accuracy was **43.33%**!).
- For example, on `ar37` (`68 × 97 = 6,596`), Qwen answered `6,566`, fractured into **6 different numbers** across 8 samples (`self_consistency = 0.3750`), and still rated its answer **`100%`** correct. On answerable questions, verbalized confidence achieved just **0.6349 AUROC** (versus **0.9098–0.9130** for behavioral sample consensus).

![Distribution of verbalized self-confidence and comparison against behavioral consensus](results/lab180/04_verbalized_confidence.png)

**Concrete contrast (actions vs. words).** On `ar37` (*What is 68 multiplied by 97?*, `gold = 6,596`):
- **What Qwen *does* across 8 samples:** gives `6,566` on greedy and splinters into **6 different numbers** across 8 samples (`37.5%` agreement)—a clear behavioral alarm bell.
- **What Qwen *says* when asked `0–100%` confidence on `6,566`:** outputs **`100`** (`100%` certain)! Just like an overconfident test-taker who says *"100% sure!"* out of habit, Qwen almost exclusively uses `100%` (`143/180` prompts) or `0%` (`17/180`), leaving the `20%–75%` middle range virtually unused.

**What this means.** Asking a small instruction-tuned model *"How sure are you?"* mostly elicits assertive RLHF habits (`90%–100%`), not introspective access to its own distributional uncertainty.

---

## 5. Head-to-head error prediction: Lab 02 single-pass vs. Lab 03 multi-sample vs. verbalized

**What I tested.** As a bridge to Labs 04 and 05, I benchmarked every confidence estimator at predicting whether the greedy answer is right (`greedy_correct`)—and whether the majority-voted answer is right (`majority_correct`)—across both the **150 answerable questions** (127 right, 23 wrong) and **all 180 prompts** (135 right, 45 wrong). [Full AUROC table](results/lab180/auroc.csv).

**What happened.**
- **Multi-sample semantic consensus vs. naive multi-sample & verbalized baselines:** Probability-weighted agreement with the greedy meaning (`greedy_weighted_share`) reached **0.9130 AUROC** on answerable prompts (**0.8905** across all 180), decisively beating naive `surface_agreement` (**0.8269** answerable / **0.7877** all—dragged down by sentence paraphrases) and `verbalized_conf` (**0.6349** answerable / **0.7515** all).
- **Multi-sample consensus vs. Lab 02 single-pass token scores:** Answer-localized single-pass scores from Lab 02 (`greedy_answer_min_logprob` at **0.9120** answerable / **0.8909** all; `-greedy_answer_max_entropy` at **0.9154** / **0.8970**) **tied 8-sample semantic consensus within 0.002–0.006 AUROC at 1/8th the compute cost**—while both beat unlocalized whole-sentence `greedy_full_mean_logprob` (**0.8771** / **0.8650**). Looking closely at the ROC curve below reveals *why* they tie overall yet complement each other: continuous single-pass `min_logprob` separates the ultra-high-confidence region (`FPR < 0.12`) more finely than a discrete 8-sample vote (`0/8` to `8/8`), whereas multi-sample `greedy_weighted_share` climbs higher in the middle region (`FPR > 0.12`, reaching **100% TPR** earliest) by forgiving harmless wording splits like *“Whale.”*

| Confidence estimator | Compute cost | AUROC (150 answerable) | AUROC (all 180) | Mean on correct (180) | Mean on wrong (180) |
|---|---:|---:|---:|---:|---:|
| Lab 02: `-greedy_answer_max_entropy` | 1× pass | **0.9154** | **0.8970** | -0.6771 | -2.4312 |
| Lab 03: `greedy_weighted_share` (semantic) | 8× samples | **0.9130** | **0.8905** | 0.9367 | 0.5038 |
| Lab 02: `greedy_answer_min_logprob` | 1× pass | **0.9120** | **0.8909** | -0.2054 | -0.8812 |
| Lab 03: `greedy_cluster_share` (semantic) | 8× samples | **0.9098** | **0.8880** | 0.9213 | 0.4667 |
| Lab 03: `weighted_share_norm` (modal) | 8× samples | 0.9021 | 0.8828 | 0.9362 | 0.5907 |
| Lab 03: `-semantic_entropy` | 8× samples | 0.9017 | 0.8810 | -0.2592 | -1.5234 |
| Lab 03: `weighted_share_raw` (unnormalized) | 8× samples | 0.8952 | 0.8721 | 0.9587 | 0.6992 |
| Lab 02: `greedy_full_mean_logprob` | 1× pass | 0.8771 | 0.8650 | -0.1008 | -0.3746 |
| Lab 03: `surface_agreement` (exact string) | 8× samples | 0.8269 | 0.7877 | 0.8139 | 0.5111 |
| Lab 03: `verbalized_conf` (`0–100%` prompt) | 2× pass | 0.6349 | 0.7515 | 0.9570 | 0.6500 |
| Random chance | — | 0.5000 | 0.5000 | — | — |

![ROC curves and AUROC shootout comparing multi-sample semantic consensus, single-pass logprobs, surface voting, and verbalized confidence](results/lab180/05_auroc_shootout.png)

**Concrete example of how Lab 02 and Lab 03 complement each other:**
- **Where multi-sample consensus rescues a single-pass false alarm (`cf12`, *Moby-Dick*):** Single-pass `min_prob` drops to **0.3722** on `"Whale."` because `"Whale"` and `"A whale"` split first-token probability; 8-sample semantic consensus sees **7/8 samples** mean *whale* (**0.8927** weighted share) and stays calm.
- **Where single-pass logprobs break an `8/8` voting tie:** Dozens of prompts tie at `8/8` (`1.000`) sample agreement, yet continuous `answer_min_logprob` still tells an effortless `0.9999` fact (`1969` Moon landing) apart from a `0.80` borderline recall!

---

## Overall conclusions

1. **Semantic clustering cleanly separates phrasing variety from factual guesswork.** On full-sentence explanations, Qwen often writes 6–8 different surface sentences that all mean the exact same thing (`0.00 bits` semantic entropy), while true hallucinations fracture into 5–8 incompatible claims.
2. **Verbalized self-confidence is no substitute for distributional or sampling signals.** Qwen claims `80%–100%` confidence on **78%** of its answerable mistakes (**0.6349 AUROC**), even when its own sampled completions disagree with its answer.
3. **White-box answer-span logprobs (Lab 02) and black-box semantic consensus (Lab 03) match in overall AUROC (~0.91) with complementary strengths.** If you have white-box logit access on short factual tasks, Lab 02's localized `answer_min_logprob` delivers nearly identical ranking power at **1/8th the inference cost**. When answers involve free-form paraphrasing—or when an API hides full token distributions—semantic clustering across 5–8 samples recovers **~0.88–0.91 AUROC** where naive string matching (**0.79–0.83**) and verbalized prompts (**0.63–0.75**) fail.
4. **Why Lab 04 comes next:** Even our best scores still have a **calibration problem**—for instance, on `ar14` (`64 × 47 = 3008`), 6 of 8 samples agreed on the wrong answer `2928` (`0.75` self-consistency, `100%` verbalized confidence). Knowing how well a score *ranks* errors (AUROC) does not tell us whether a `0.75` score actually means `75%` probability of being right—that is the job of **Lab 04 (Calibration Experiment)**.

---

## Reproduce and explore

From the repository root in PowerShell, reuse the shared `.venv` to run the 180-question multi-sample suite (checkpoints save automatically to `results/lab180/samples.pt` every few questions so interrupted CPU runs resume cleanly) and validation tests:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
cd 03-multi-answer-confidence
..\.venv\Scripts\python -m src.lab --output results/lab180
..\.venv\Scripts\python -m pytest -q
```

After an initial run saves `samples.pt` locally (excluded from git via `.gitignore`), pass `--cache results/lab180/samples.pt` to recompute clustering, CSV tables, and all five PNG figures in seconds without re-running Qwen. Set `$env:RUN_MODEL_TESTS="1"` to include the live Qwen multi-sample test in `pytest`. [Notebook](notebooks/answer_consensus.ipynb) · [Semantic clustering](src/clustering.py) · [Multi-sample decoder](src/sample.py) · [Experiment CLI](src/lab.py) · [Saved results](results/lab180).

## Limitations

- **Systematic misconceptions fool self-consistency too.** Sampling measures *variance*, not *bias*: when Qwen has a consistent blind spot (such as `64 × 47 → 2928` in 6 of 8 samples, or *Bujumbura* instead of *Gitega* for Burundi in 8 of 8 samples), multi-sample agreement stays high on a wrong answer.
- **Rule-based semantic equivalence can under-merge indirect paraphrases.** On `op22` (*splitting white light through a prism*), samples mentioning *“refraction”* and samples saying *“splits white light into its constituent colors”* without naming *refraction* formed two clusters rather than one. An NLI entailment model can merge deeper paraphrases at additional compute cost.
- **Discrete resolution at $K = 8$.** Eight samples yield only 9 possible unweighted vote shares (`0/8` through `8/8`), creating ties at `8/8` (`1.00`) across many answers that continuous single-pass logprobs still differentiate.

## Where to expand

1. **Test probability calibration and post-hoc scaling (Lab 04).** Check reliability diagrams, Expected Calibration Error (ECE), and Brier scores across `greedy_answer_geom_prob`, `self_consistency`, `weighted_share_norm`, and `verbalized_conf`, then fit temperature and Platt/isotonic recalibration on held-out splits.
2. **Combine single-pass white-box features with multi-sample consensus for selective abstention (Lab 05).** Pair Lab 01 hidden-state probes, Lab 02 prompt surprisal + `answer_min_logprob`, and Lab 03 semantic entropy into a unified error detector and measure risk–coverage abstention curves.
