# Token Doubt Inside Qwen

Ask Qwen2.5-1.5B-Instruct *“In what year was the Battle of Waterloo fought? Answer in one complete sentence”* and *“Who wrote the Russian novel The Master and Margarita?”* Greedy decoding returns two equally fluent replies: *“The Battle of Waterloo was fought in 1815.”* and *“Dmitri Makharovich Sholokhov”* (wrong; the author is Mikhail Bulgakov). Rendered as text, both strings look decisive. Beneath the text, the language-modeling head (`lm_head`) tells a different story: every digit of *1815* was chosen with probability **1.0000** and **0.0000 bits** of Shannon entropy, whereas the name pivot ` Mak` in *Makharovich* won with probability **0.2880** over four competing continuations (` Sh` at 0.1844, ` Pr` at 0.06, ` Med` at 0.05, ` Nab` at 0.05) at **4.3874 bits** of entropy. Across 185 answerable factual and arithmetic prompts, localizing log-probabilities to the answer-critical span separated right answers from mistakes with **0.9477–0.9594 AUROC**, compared with **0.6735** for a response-length baseline and **0.5000** for chance.

## What the model saw and what I measured

The dataset contains 215 short-answer questions across six controlled categories: 40 common facts (`common_fact`), 45 harder factual recall items (`obscure_fact`), 40 exact integer calculations (`arithmetic`), 30 unanswerable prompts built around invented entities (`fabricated`, paired `ep01`–`ep30` with matching sentence templates in `common_fact`), and 60 paired format-control prompts (`format_terse` and `format_verbose`, `fp01`–`fp30`) asking the exact same 30 questions either in one word or in one complete sentence. [Read the questions](questions.csv).

I ran the frozen `Qwen/Qwen2.5-1.5B-Instruct` checkpoint in float32 using a **two-pass verification protocol**:
1. **Greedy generation pass.** Qwen's default `generation_config.json` enables stochastic sampling (`temperature=0.7`, `top_p=0.8`, `top_k=20`) and `repetition_penalty=1.05`, which distort `generate()` scores. I overrode these with `do_sample=False` and `repetition_penalty=1.0`, generating up to 32 tokens with `output_logits=True`.
2. **Teacher-forced rescoring pass.** I fed the full `prompt + continuation` token sequence back through `model(..., use_cache=False)` in a single unpadded forward pass, casting logits to float32 before `log_softmax`. This single pass yields exact distributions for both prompt tokens and generated tokens while independently verifying Pass 1: across all 215 traces (12,265 scored token positions), the maximum log-probability discrepancy between passes was **5.51 × 10⁻⁵ nats**.

Qwen's tokenizer defines **151,665** tokens while `lm_head` projects onto **151,936** rows; across every step of the run, the 271 padded rows received at most **8.28 × 10⁻⁵** total probability mass. Normalized entropy divides Shannon entropy in bits by $\log_2(151{,}665) \approx 17.2105$. To avoid leaking ground-truth answers into confidence scores, continuation tokens are tagged without consulting gold labels: special stop tokens become `eos`, stopwords, punctuation, and words echoed from the question become `boilerplate`, and novel content tokens form the answer span (`answer_first` on the onset token, `answer` on subsequent tokens).

| Category | Questions | Correct | Accuracy | Mean content tokens | Mean answer min prob | Mean peak answer entropy (bits) |
|---|---:|---:|---:|---:|---:|---:|
| `common_fact` | 40 | 39 | 97.50% | 2.98 | 0.8890 | 0.5283 |
| `obscure_fact` | 45 | 42 | 93.33% | 3.62 | 0.8703 | 0.7134 |
| `arithmetic` | 40 | 23 | 57.50% | 4.17 | 0.6934 | 1.1425 |
| `fabricated` | 30 | 8 | 26.67% | 6.03 | 0.4908 | 2.4511 |
| `format_terse` | 30 | 28 | 93.33% | 2.63 | 0.9115 | 0.3638 |
| `format_verbose` | 30 | 29 | 96.67% | 10.90 | 0.8999 | 0.4093 |

[Category summaries](results/lab215/categories.csv) · [Per-sequence scores](results/lab215/sequences.csv) · [All 12,265 token measurements](results/lab215/tokens.csv).

## 1. What does local decision fragility look like inside a single answer?

**Question and method.** Greedy decoding records only the winning token ID at each step. To see what text hides, I inspected per-token selected probability $p(y_t)$, top-1 minus top-2 probability margin ($p_1 - p_2$), Shannon entropy across all 151,665 vocabulary items, and the top-5 rival tokens on a confident factual recall trace (`fv23`) versus a contested hallucination (`of36`).

**Results.** On `fv23` (*Waterloo*), every boilerplate word and all four single-digit tokens of `1815` had $p \ge 0.98$, culminating in $p = 1.0000$, margin **1.0000**, and **0.0000 bits** of entropy across the answer digits. On `of36` (*The Master and Margarita*), Qwen began with `D` ($p = 1.00$, $H = 0.04$ bits), hesitated at ` Mak` ($p = 0.2880$, margin **0.1036**, $H = 4.3874$ bits) and ` Sh` ($p = 0.52$, $H = 4.32$ bits), and then snapped back to near-determinism on the Russian surname suffix `ok`, `h`, `ov` ($p = 1.00$, $H \le 0.03$ bits).

![Token-by-token probability, Shannon entropy, and top-5 rivals on a confident versus contested answer](results/lab215/01_token_anatomy.png)

**Inference.** Uncertainty during factual or multi-digit generation is sharply localized. Once an entity prefix (`Shol-`) or arithmetic carry is committed, downstream completion tokens frequently become deterministic again. Averaging across an entire name or sentence lets confident suffix tokens mask the single fragile branching point that steered the answer wrong. Conversely, low entropy is not proof of truth: on `ar14` (`64 × 47 = 3008`), Qwen answered `2928` with minimum token probability **0.8007**, and on `fb29` (*Helios 19 landing on Mercury*) it hallucinated `1974` with minimum probability **0.9734**.

## 2. Which token roles carry distributional doubt?

**Question and method.** Every scored position belongs to one of six structural roles: chat wrapper (`template`), user question (`prompt`), echoed framing/punctuation (`boilerplate`), answer onset (`answer_first`), answer continuation (`answer`), or stop token (`eos`). I aggregated token probability, entropy, top-2 margin, and the fraction of contested choices ($p < 0.50$) within each role. [All role measurements](results/lab215/roles.csv).

**Results.** Among generated tokens, `answer_first` had the highest mean entropy (**0.5617 bits**, IQR **0.6719**) and the highest rate of sub-0.50 probability choices (**7.44%**), more than double `boilerplate` (**3.12%**) and eight times `eos` (**0.93%**). Half of all `boilerplate` tokens had entropy below **0.0037 bits** (median $p = 0.9997$); the occasional moderate-entropy `boilerplate` token came from optional trailing punctuation—for example, on `cf01` (*capital of France*), `Paris` had $p = 0.9984$ while the trailing period `.` split **0.5620** versus **0.4366** for immediate `<|im_end|>`.

| Role | Token count | Mean prob | Median prob | Mean entropy (bits) | Mean margin | Share with $p < 0.50$ |
|---|---:|---:|---:|---:|---:|---:|
| `prompt` | 2,844 | 0.4451 | 0.2778 | 2.4800 | 0.5336 | 53.97% |
| `answer_first` | 215 | 0.8891 | 0.9862 | 0.5617 | 0.8286 | 7.44% |
| `answer` | 436 | 0.9071 | 0.9996 | 0.4252 | 0.8589 | 6.42% |
| `eos` | 215 | 0.8745 | 0.9871 | 0.4137 | 0.7568 | 0.93% |
| `boilerplate` | 385 | 0.9109 | 0.9997 | 0.3933 | 0.8512 | 3.12% |

![Shannon entropy by token role and answer-span fragility across question categories](results/lab215/02_doubt_by_role.png)

**Inference.** Doubt concentrates at the onset of new factual content (`answer_first`) and on subsequent digit or subword decisions (`answer`, especially in `arithmetic` at **1.1425 bits** and `fabricated` at **2.4511 bits**). Scaffolding words and stop tokens behave nearly deterministically, yet occasional formatting splits (such as `.` versus `<|im_end|>`) inject lexical noise into unlocalized sequence minimums.

## 3. Why does raw sequence likelihood fail as a confidence score?

**Question and method.** Multiplying step probabilities (summing negative log-probabilities) conflates certainty with brevity, while plain length normalization averages factual tokens together with echoed scaffolding. Across all 215 prompts I measured the length correlation of raw sequence log-likelihood (`full_sum_logprob`), then isolated the effect on 30 matched `fp01`–`fp30` pairs (`format_terse` vs. `format_verbose`) asking identical questions under different length instructions. [All 30 format-pair measurements](results/lab215/format_pairs.csv).

**Results.** Across all 215 responses, `full_sum_logprob` correlated negatively with continuation length ($r = -0.3655$). On the 30 controlled pairs, asking for a complete sentence increased mean length 4.1× (from **2.63** to **10.90** tokens) while answer-span length stayed nearly constant (**2.63** vs. **2.73** tokens) and accuracy slightly rose (**93.33%** to **96.67%**). Despite equal or better accuracy, raw `full_sum_logprob` worsened more than threefold, dropping from **-0.1169 nats** to **-0.3583 nats** ($\Delta = -0.2414$). Meanwhile, `full_mean_logprob` moved *upward* from **-0.0425** to **-0.0322 nats** ($\Delta = +0.0103$) because echoed question words averaged near-unit probability. On `fp12` (*hardest mineral on the Mohs scale*), terse *“Diamond”* was right (`logprob = -0.1846`, $p = 0.8314$), whereas verbose *“Talc is the hardest natural mineral on the Mohs scale.”* was **wrong**: the answer token `Talc` fell to $p = 0.3837$ (`answer_mean_logprob = -0.4856`), yet 11 boilerplate tokens diluted `full_mean_logprob` up to **-0.1005** (geometric-mean probability **0.9044**)—ranking the wrong full sentence *above* the right one-word answer.

| Metric across 30 matched facts | Terse (`format_terse`) | Verbose (`format_verbose`) | Verbose minus terse |
|---|---:|---:|---:|
| Accuracy | 93.33% (28/30) | 96.67% (29/30) | +3.33 pp |
| Mean content tokens | 2.63 | 10.90 | +8.27 |
| Raw `full_sum_logprob` (nats) | -0.1169 | -0.3583 | -0.2414 |
| Length-normalized `full_mean_logprob` (nats) | -0.0425 | -0.0322 | +0.0103 |
| Localized `answer_mean_logprob` (nats) | -0.0425 | -0.0491 | -0.0066 |

![Length penalty on raw sum logprob, controlled terse-versus-verbose pairs, and boilerplate distortion](results/lab215/03_length_and_boilerplate.png)

**Inference.** Raw sequence likelihood systematically penalizes longer answers, while whole-sentence mean log-probability is distorted in both directions: high-probability echoed words inflate confidence on wrong verbose sentences, and optional trailing punctuation drags down confidence on crisp one-word replies. Normalizing *and* localizing to answer-bearing tokens removes most of both biases.

## 4. Does the model register unfamiliar entities while reading the prompt?

**Question and method.** Because the teacher-forced pass scores prompt positions too, we can check whether Qwen registers surprise *before* generating an answer when a real entity (`France`, `Albert Einstein`, `Versailles`) is swapped for a plausible fabrication (`Veloria`, `Henrik Valenkov`, `Morvathia`) inside 30 identical prompt frames (`ep01`–`ep30`). I measured mean and peak surprisal ($-\log_2 p$) across the entity subwords in the prompt and compared downstream continuation behavior. [All 30 entity-pair measurements](results/lab215/entity_pairs.csv).

**Results.** Fabricated entities produced higher mean prompt surprisal in **28 of 30** matched templates (**11.6329 bits** vs. **4.6936 bits**; $\Delta = +6.9393$ bits) and higher peak subword surprisal in **all 30 of 30** templates (**18.5936 bits** vs. **6.6366 bits**). Because BPE splits unfamiliar names into more pieces (**3.87** vs. **1.87** subwords on average), two single-token real nouns (`Sodium`, `Titan`) had slightly higher *mean* surprisal than five- or four-subword fabrications (`Zorvathine`, `Thalassor`) whose predictable suffixes (`-ine`, `-or`) lowered their subword average; restricting to the 17 multi-subword real entities eliminated this dilution (**17/17** fabricated higher, **10.4536** vs. **2.8902 bits**). Despite that strong prompt-side novelty signal, Qwen abstained on only **8 of 30** fabricated questions (**26.67%**, e.g. *“Veloria is not a real country”*) and hallucinated concrete answers on **22 of 30** (**73.33%**)—though hallucinated answers carried **5.2×** the peak answer entropy of their matched real-fact counterparts (**2.6193** vs. **0.5015 bits**).

![Prompt entity surprisal across 30 matched templates and downstream answer-span entropy](results/lab215/04_prompt_surprisal.png)

**Inference.** The base distribution inside `lm_head` detects unfamiliar entities immediately during prompt encoding, and output distributions remain substantially flatter on most fabricated completions. Yet greedy decoding still picks the mode of that flat distribution 73% of the time unless an explicit abstention rule (studied in Lab 05) acts on the distributional signal.

## 5. How well do single-pass token scores separate right from wrong answers?

**Question and method.** As a bridge to Labs 04 and 05, I evaluated each sequence score as a zero-training ranking signal for correctness using Area Under the ROC Curve (AUROC), checked against a negative token-length baseline (`-full_tokens`) and random chance (`0.5000`), both on the **185 answerable questions** (161 correct, 24 wrong) and across **all 215 prompts** (169 correct, 46 wrong). [Full AUROC table](results/lab215/auroc.csv).

**Results.** Every answer-localized metric outperformed every unlocalized full-sequence metric on both subsets. On the 185 answerable questions, `answer_sum_logprob` (**0.9594**), `answer_min_logprob` (**0.9477**), and `-answer_max_entropy` (**0.9462**) led all indicators, well clear of `full_mean_logprob` (**0.9156**) and the length baseline (**0.6735**). Including the 30 fabricated prompts widened the penalty on unlocalized `full_sum_logprob`, which dropped from **0.9270** to **0.8796** because multi-word abstentions (*“Korvathium is not a real element on the periodic table.”*) accumulated more negative summed log-likelihood than one-token hallucinations (`Fe`, `Jupiter`).

| Score | AUROC (185 answerable) | AUROC (all 215) | Mean on correct (185) | Mean on wrong (185) |
|---|---:|---:|---:|---:|
| `answer_sum_logprob` | **0.9594** | **0.9277** | -0.1405 | -1.1956 |
| `answer_min_logprob` | **0.9477** | **0.9211** | -0.1246 | -0.7991 |
| `-answer_max_entropy` | **0.9462** | **0.9223** | -0.4370 | -2.1569 |
| `answer_min_margin` | **0.9394** | **0.9119** | 0.8369 | 0.2039 |
| `answer_mean_logprob` | **0.9387** | **0.9182** | -0.0493 | -0.2855 |
| `full_sum_logprob` | 0.9270 | 0.8796 | -0.2463 | -1.3578 |
| `full_min_logprob` | 0.9268 | 0.8896 | -0.1851 | -0.9171 |
| `full_mean_logprob` | 0.9156 | 0.9022 | -0.0612 | -0.2685 |
| `-full_tokens` (length baseline) | 0.6735 | 0.5725 | -4.5590 | -5.0417 |
| Random chance | 0.5000 | 0.5000 | — | — |

![ROC curves and AUROC ranking of answer-localized versus full-sequence and length baselines](results/lab215/05_error_discrimination.png)

**Inference.** Single-pass `lm_head` distributions carry strong discriminative signal when localized to answer-critical tokens, with weakest-link certainty (`answer_min_logprob` and `-answer_max_entropy`) staying robust even when verbose abstentions cause raw sequence likelihood to drop. However, high AUROC only measures *ranking*: it does not tell us whether a 0.80 token probability corresponds to 80% empirical accuracy (Lab 04), nor does it separate lexical paraphrase uncertainty from semantic disagreement when multiple valid phrasings compete (Lab 03).

## Reproduce and explore

From the repository root in PowerShell, use the shared `.venv` (or create one locally) to run the full 215-question experiment, re-render figures from cache, and run the validation tests:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
cd 02-token-entropy-and-logprobs
..\.venv\Scripts\python -m src.lab --output results/lab215
..\.venv\Scripts\python -m pytest -q
```

After an initial run saves `scores.pt` locally (excluded from git via `.gitignore`), pass `--cache results/lab215/scores.pt` to regenerate all CSV tables and PNG figures without re-running model inference. To also run the live Qwen two-pass integration test in `pytest`, set `$env:RUN_MODEL_TESTS="1"`. [Notebook](notebooks/token_doubt.ipynb) · [Scoring math](src/scoring.py) · [Two-pass decoder](src/decode.py) · [Experiment CLI](src/lab.py) · [Saved results](results/lab215).

## Limitations

- **Token entropy conflates wording with meaning.** On `cf12` (*animal in Moby-Dick*), Qwen answered *“Whale.”* with `answer_min_prob = 0.3722` and `3.1198` bits of entropy because *“A whale”*, *“Sperm whale”*, and *“Whale”* split probability mass across equivalent surface phrasings. Separating lexical competition from epistemic doubt requires sampling complete answers and clustering by meaning (Lab 03).
- **Heuristic span tagging can include or miss boundary words.** The label-free role tagger strips stopwords and question-echoed vocabulary so ground truth never leaks into the span mask. On multi-word explanations (such as *“World War II ended on September 2, 1945”*), novel month/day tokens (`September`, `2`) enter the answer span alongside `1945`, slightly widening `answer_sum_logprob`.
- **Single greedy path, one 1.5B checkpoint, controlled dataset.** Because Qwen answered 87.03% of answerable questions right (leaving 24 errors on the 185-item subset), individual errors shift AUROC by roughly 0.5–1.5 points. All conclusions apply to greedy decoding on `Qwen2.5-1.5B-Instruct` over this 215-question benchmark.

## Where to expand

1. **Move from single tokens to sampled answer clusters (Lab 03).** Sample $K$ stochastic continuations per prompt from `questions.csv` and compare token-level entropy on *“Whale.”* (`cf12`) against semantic agreement across sampled completions.
2. **Test probability calibration on held-out splits (Lab 04).** Bin `answer_geom_prob` and `answer_min_prob` into reliability diagrams to measure Expected Calibration Error (ECE) and test whether post-hoc temperature scaling corrects instruction-tuned overconfidence (such as `2928` at $p = 0.80$ on `ar14`).
3. **Combine prompt surprisal with continuation entropy for abstention (Lab 05).** Build a two-feature selective classifier combining prompt entity surprisal (Experiment 4) with `answer_min_logprob` (Experiment 5) and plot risk–coverage curves across all 215 prompts, testing how many of the 22 fabricated hallucinations can be caught without sacrificing coverage on real facts.
