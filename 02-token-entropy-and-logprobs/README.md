# Token Doubt Inside Qwen

When you ask a language model two questions—one it genuinely knows and one where it is guessing—both replies arrive looking equally confident on the screen.

Ask Qwen2.5-1.5B-Instruct *“In what year was the Battle of Waterloo fought? Answer in one complete sentence”* and it writes: **“The Battle of Waterloo was fought in 1815.”** (Right.) Ask it *“Who wrote the Russian novel The Master and Margarita?”* and it writes: **“Dmitri Makharovich Sholokhov”** (Wrong—the real author is Mikhail Bulgakov.)

As plain text, you cannot tell solid recall apart from a fluent guess. This lab opens up the model's final vocabulary projection (`lm_head`) right before each token is chosen to inspect the full probability distribution across all **151,665** vocabulary tokens. In that hidden distribution, every digit of *1815* was chosen with **100% probability** (**1.0000**) and **0.0000 bits** of entropy, whereas the name piece ` Mak` in *Makharovich* won with just **28.80% probability** (**0.2880**) over four competing continuations (` Sh` at 18.44%, ` Pr` at 6%, ` Med` at 5%, ` Nab` at 5%) at **4.3874 bits** of entropy. Across 185 answerable factual and arithmetic questions, focusing log-probabilities on the answer-bearing tokens separated right answers from mistakes with **0.9477–0.9594 AUROC**, compared with **0.6735** for an answer-length baseline and **0.5000** for random guessing.

> **Learning Objectives (Lab 02)**
> 1. Verify numerical equivalence between autoregressive KV-cache decoding (`generate(use_cache=True)`) and full-sequence teacher-forced prefill (`use_cache=False`).
> 2. Compute step-level chosen-token log-probabilities, top-2 probability margins, and full-vocabulary Shannon entropy in bits.
> 3. Diagnose why raw summed log-likelihood unfairly penalizes longer sentences and why whole-sentence averaging lets echoed boilerplate mask factual errors—and fix both via answer-span localization.
> 4. Use pre-generation prompt entity surprisal to detect fabricated entities before any answer token is decoded.

---

## Three simple signals at every token

At each step of reading a prompt or writing an answer, the model produces a probability distribution over its vocabulary. I record three complementary numbers from that distribution ([scoring.py](src/scoring.py)):

1. **Chosen-token probability and logprob.** How much probability (`0` to `1`) the model placed on the token it actually picked. Its natural logarithm (`logprob`) is `0` when probability is `1.00` and becomes more negative as probability drops (for example, `p = 0.2880` gives `logprob = -1.2449`).
2. **Top-2 margin (`p1 - p2`).** How far ahead the winning token was compared with the runner-up. A `0.998` vs. `0.001` landslide (margin `0.997`) is very different from a `0.288` vs. `0.184` photo finish (margin `0.104`).
3. **Shannon entropy (in bits).** How spread out the model's doubt is across the *entire* vocabulary. `0 bits` means 100% of the probability sits on one token; `4+ bits` means probability is scattered across many competing options.

---

## What the model saw and how I measured it

The benchmark ([questions.csv](questions.csv)) contains **215 short-answer questions** across six controlled groups:
- **`common_fact` (40)**: Everyday encyclopedic facts (capitals, elements, planets, authors, famous dates).
- **`obscure_fact` (45)**: Harder factual recall (treaty years, heavier atomic numbers, lesser-known capitals, moons, SI units).
- **`arithmetic` (40)**: Exact multi-digit addition, subtraction, and multiplication (`14 × 15` up to `164 × 29`).
- **`fabricated` (30)**: Unanswerable questions about plausible invented entities (*Veloria*, *Henrik Valenkov*, *Korvathium*), paired 1-to-1 (`ep01`–`ep30`) with identical sentence templates in `common_fact`.
- **`format_terse` (30) & `format_verbose` (30)**: The exact same 30 questions (`fp01`–`fp30`) asked twice—once requesting a one-word reply and once requesting one complete sentence.

To measure clean probabilities on frozen `Qwen/Qwen2.5-1.5B-Instruct`, [decode.py](src/decode.py) runs **every prompt twice**:
1. **Pass 1 — Greedy generation.** Qwen's default `generation_config.json` turns on random sampling (`temperature=0.7`, `top_p=0.8`, `top_k=20`) and a `1.05` repetition penalty, which alter the probabilities `generate()` reports. I switch those off (`do_sample=False`, `repetition_penalty=1.0`) so the model always picks its true top token.
2. **Pass 2 — Teacher-forced rescoring.** I feed the full `question + generated answer` back into the model in one unpadded forward pass (`use_cache=False`, float32 `log_softmax`). This single pass gives probabilities for **both the prompt tokens and the generated answer tokens**, and checks Pass 1 for bugs: across all 215 questions (12,265 scored tokens), the two passes agreed within **5.51 × 10⁻⁵** logprob units. (Qwen's `lm_head` also pads its 151,665 real tokens out to 151,936 rows; the 271 unused rows received at most **8.28 × 10⁻⁵** probability mass.)

**Separating filler words from the actual answer (without cheating).** If a sentence says *“The capital of Italy is Rome.”*, most of those tokens simply echo the question. Without looking at the gold answer key, the span tagger labels chat markers as `template` or `eos`, user words as `prompt`, stopwords/punctuation/question-echoed words as `boilerplate`, and new content words as the answer span (`answer_first` for the first answer token, `answer` for the rest).

| Category | Questions | Correct | Accuracy | Mean content tokens | Mean answer min prob | Mean peak answer entropy (bits) |
|---|---:|---:|---:|---:|---:|---:|
| `common_fact` | 40 | 39 | 97.50% | 2.98 | 0.8890 | 0.5283 |
| `obscure_fact` | 45 | 42 | 93.33% | 3.62 | 0.8703 | 0.7134 |
| `arithmetic` | 40 | 23 | 57.50% | 4.17 | 0.6934 | 1.1425 |
| `fabricated` | 30 | 8 | 26.67% | 6.03 | 0.4908 | 2.4511 |
| `format_terse` | 30 | 28 | 93.33% | 2.63 | 0.9115 | 0.3638 |
| `format_verbose` | 30 | 29 | 96.67% | 10.90 | 0.8999 | 0.4093 |

[Category summaries](results/lab215/categories.csv) · [Per-sequence scores](results/lab215/sequences.csv) · [All 12,265 token measurements](results/lab215/tokens.csv).

---

## 1. Anatomy of a known answer vs. a guessed answer

**What I tested.** I compared token-by-token probabilities, entropy, and the top-5 competing candidates on a fact the model knows cold (`fv23`, *Battle of Waterloo*) versus a fluent hallucination (`of36`, *The Master and Margarita*).

**What happened.** On *Waterloo*, every echoed word and all four digit tokens of `1815` stayed at `p ≥ 0.98`, hitting **1.0000** probability, **1.0000** margin, and **0.0000 bits** of entropy across the date. On *The Master and Margarita*, Qwen started confidently with `D` (`p = 1.00`, `0.04 bits`), stumbled at the middle-name pivot ` Mak` (`p = 0.2880`, margin **0.1036**, **4.3874 bits**) and surname start ` Sh` (`p = 0.52`, `4.32 bits`), and then **snapped back to 100% certainty** on the ending pieces `ok`, `h`, `ov` (`p = 1.00`, `≤ 0.03 bits`).

![Token-by-token probability, Shannon entropy, and top-5 rivals on a confident versus contested answer](results/lab215/01_token_anatomy.png)

**What this means (and an intuitive analogy).** Think of a trivia contestant guessing a Russian writer's name: they hesitate heavily when blurting out the first syllable (`Mak-` at **28.8%** vs. `Sh-` at **18.4%**), *but once they commit to `Shol-`*, there is only one natural way to finish spelling `-ok-h-ov`, so the ending tokens shoot right back to **100% certainty**! Factual guesswork is sharply localized to one or two branching tokens—which is why tracking the **weakest-link token (`min_logprob`)** catches guesses that a whole-answer average smooths away. At the same time, high certainty does not *guarantee* truth: on `ar14` (`64 × 47 = 3008`), Qwen answered `2928` with minimum probability **0.8007**, and on `fb29` (*Helios 19 landing on Mercury*) it hallucinated `1974` with minimum probability **0.9734**.

---

## 2. Where does doubt actually live in a sentence?

**What I tested.** I grouped all scored tokens by their structural job—`prompt`, `answer_first`, `answer`, `boilerplate`, and `eos`—to see which parts of generation carry real competition and which parts are automatic. [All role measurements](results/lab215/roles.csv).

**What happened.** Filler words (`boilerplate`) and stop tokens (`eos`) are almost completely deterministic: half of all `boilerplate` tokens have entropy below **0.0037 bits** (median probability **0.9997**). Doubt spikes at the **very first answer token (`answer_first`)**, which has the highest average entropy (**0.5617 bits**) and drops below `0.50` probability **7.44%** of the time—more than twice as often as `boilerplate` (**3.12%**) and eight times as often as `eos` (**0.93%**). When `boilerplate` *does* show moderate entropy, it is usually harmless punctuation: on `cf01` (*capital of France*), `Paris` had probability **0.9984**, while the optional period `.` split **0.5620** vs. **0.4366** for stopping immediately.

| Role | Token count | Mean prob | Median prob | Mean entropy (bits) | Mean margin | Share with `p < 0.50` |
|---|---:|---:|---:|---:|---:|---:|
| `prompt` | 2,844 | 0.4451 | 0.2778 | 2.4800 | 0.5336 | 53.97% |
| `answer_first` | 215 | 0.8891 | 0.9862 | 0.5617 | 0.8286 | 7.44% |
| `answer` | 436 | 0.9071 | 0.9996 | 0.4252 | 0.8589 | 6.42% |
| `eos` | 215 | 0.8745 | 0.9871 | 0.4137 | 0.7568 | 0.93% |
| `boilerplate` | 385 | 0.9109 | 0.9997 | 0.3933 | 0.8512 | 3.12% |

![Shannon entropy by token role and answer-span fragility across question categories](results/lab215/02_doubt_by_role.png)

**Concrete example (`cf01`, capital of France).** Suppose Qwen answers `"Paris."` (or `"The capital of France is Paris."`):
- **Echoed filler (`boilerplate`):** words like `"The capital of France is"` just copy the user's prompt on autopilot (`median prob = 0.9997`).
- **First answer token (`answer_first`):** `"Paris"` is where the actual memory lookup happens (`p = 0.9984` when known; drops below `0.50` when guessing).
- **Formatting coin flip (`boilerplate` / `eos`):** right after `"Paris"`, Qwen splits **56.2% vs. 43.7%** between adding a period `"."` or stopping immediately (`<|im_end|>`). If you don't filter out punctuation and boilerplate, that harmless `"Paris"` vs. `"Paris."` style coin flip looks like a `56%`-confident answer!

**What this means.** Real uncertainty concentrates where new factual content begins (`answer_first`) and where multi-digit arithmetic (**1.1425 bits** peak entropy) or ungrounded names (**2.4511 bits**) unfold. Meanwhile, punctuation splits like `.` vs. `<|im_end|>` add meaningless noise unless boilerplate is filtered out.

---

## 3. Why naive "whole-sentence likelihood" fails

**What I tested.** People often score an LLM response by summing (multiplying) or averaging all of its token logprobs. I checked how raw summed logprob behaves as answers get longer across all 215 prompts, and then tested the **exact same 30 facts** (`fp01`–`fp30`) under one-word (`format_terse`) vs. full-sentence (`format_verbose`) instructions. [All 30 format-pair measurements](results/lab215/format_pairs.csv).

**What happened.** Two opposite distortions appeared:
1. **Raw summed logprob punishes longer answers.** Across all 215 replies, raw `full_sum_logprob` correlated negatively with token count ($r = -0.3655$). On the 30 matched pairs, writing a full sentence made responses **4.1× longer** (**2.63 → 10.90** tokens) while accuracy actually rose slightly (**93.33% → 96.67%**)—yet raw `full_sum_logprob` got **3.1× worse** (**-0.1169 → -0.3583**).
2. **Whole-sentence averages let filler words hide wrong answers.** On `fp12` (*hardest natural mineral on the Mohs scale*), the one-word answer *“Diamond”* was right (`p = 0.8314`, `logprob = -0.1846`). The full-sentence reply *“Talc is the hardest natural mineral on the Mohs scale.”* was **wrong**: `Talc` dropped to `p = 0.3837` (`answer_mean_logprob = -0.4856`), **but** 11 easy echoed words pulled the full-sentence average up to **-0.1005** (a **90.44%** geometric-mean token probability)—scoring the wrong full sentence *higher* than the right one-word answer!

| Metric across 30 matched facts | Terse (1 word) | Verbose (1 sentence) | Verbose minus terse |
|---|---:|---:|---:|
| Accuracy | 93.33% (28/30) | 96.67% (29/30) | +3.33 pp |
| Mean content tokens | 2.63 | 10.90 | +8.27 |
| Raw `full_sum_logprob` | -0.1169 | -0.3583 | -0.2414 |
| Whole-sentence `full_mean_logprob` | -0.0425 | -0.0322 | +0.0103 |
| Answer-only `answer_mean_logprob` | -0.0425 | -0.0491 | -0.0066 |

![Length penalty on raw sum logprob, controlled terse-versus-verbose pairs, and boilerplate distortion](results/lab215/03_length_and_boilerplate.png)

**Two concrete examples side-by-side:**
- **Example A — How raw multiplication punishes a right sentence (`fp01`, capital of Italy):** Terse `"Rome."` (2 tokens) has raw sequence probability $\exp(-0.0101) = \mathbf{99.0\%}$. Full-sentence `"The capital city of Italy is Rome."` (7 tokens) is **99.92%** certain on `"Rome"` (`logprob = -0.0008`), yet multiplying 6 extra sentence tokens drops its raw sequence probability to $\exp(-0.2188) = \mathbf{80.3\%}$!
- **Example B — How whole-sentence averaging camouflages a wrong fact (`fp12`, hardest mineral):** Terse `"Diamond"` (right) gets `p = 0.8314`. Full-sentence `"Talc is the hardest natural mineral on the Mohs scale."` (wrong!) drops to `p = 0.3837` on `"Talc"`, **but** 11 easy echoed words at `~0.99` pull its whole-sentence geometric average up to **90.44%**—ranking a wrong sentence above a right one-word answer!

**What this means.** Summing across the whole response penalizes verbosity, while averaging across the whole response rewards echoed boilerplate (and penalizes crisp one-word answers that add a trailing period). You have to **normalize for length and localize to the answer span** (`-0.0425` vs. `-0.0491`) to get a format-fair score.

---

## 4. Does the model "notice" fake names while reading the question?

**What I tested.** Because Pass 2 also scores every token in the user's question, I swapped real entities (*France*, *Albert Einstein*, *Versailles*) for invented ones (*Veloria*, *Henrik Valenkov*, *Morvathia*) inside 30 identical question templates (`ep01`–`ep30`) and measured how "surprised" ($-\log_2 p$) the model was while reading the entity name. [All 30 entity-pair measurements](results/lab215/entity_pairs.csv).

**What happened.** While reading the prompt, Qwen registered higher average surprise on the fake entity in **28 of 30** pairs (**11.6329 bits** vs. **4.6936 bits**) and higher peak subword surprise in **all 30 of 30** pairs (**18.5936 bits** vs. **6.6366 bits**; and **17 of 17** on multi-subword names, **10.4536** vs. **2.8902 bits**). Internally, the model immediately notices that *Veloria* and *Korvathium* are unfamiliar. Yet when generating an answer, it said the entity does not exist on only **8 of 30** questions (**26.67%**) and invented a specific answer on **22 of 30** (**73.33%**)—though those 22 hallucinations had **5.2× higher** peak answer entropy than their matched real-fact answers (**2.6193** vs. **0.5015 bits**).

![Prompt entity surprisal across 30 matched templates and downstream answer-span entropy](results/lab215/04_prompt_surprisal.png)

**Concrete example (`ep01`: *France* vs. *Veloria*).** Feed Qwen two identical templates from [entity_pairs.csv](results/lab215/entity_pairs.csv):
- *“What is the capital city of **France**?”* $\to$ when reading `France`, Qwen's surprise is just **4.99 bits** (a common, expected country after *"capital city of"*).
- *“What is the capital city of **Veloria**?”* $\to$ when reading `Veloria`, Qwen's peak subword surprise jumps to **22.87 bits** (more than **200,000× less expected** than *France*!). Think of it as Qwen's "eyebrows shooting up" *while still reading your question*—before generating a single answer word.

**What this means.** The model's probability layer flags unfamiliar entities *before* a single answer token is generated, and its output distribution stays much flatter when hallucinating about them. Greedy decoding simply picks the highest bump on that flat distribution unless an abstention rule (Lab 05) steps in.

---

## 5. Can single-pass token scores predict when the model is wrong?

**What I tested.** Without training any classifier or peeking at ground truth, I ranked responses from most confident to least confident using each metric and measured **AUROC** (`1.0000` = perfect separation of right vs. wrong; `0.5000` = coin flip), comparing answer-only scores against whole-sentence scores and a simple response-length baseline (`-full_tokens`). [Full AUROC table](results/lab215/auroc.csv).

**What happened.** Every answer-localized score beat every whole-sentence score on both the **185 answerable questions** (161 right, 24 wrong) and **all 215 questions** (169 right, 46 wrong). Answer-span logprob and peak entropy reached **0.9462–0.9594 AUROC**, well ahead of whole-sentence average logprob (**0.9156**) and length alone (**0.6735**). When the 30 fabricated questions were included, raw whole-sentence `full_sum_logprob` fell to **0.8796** because helpful multi-word refusals (*“Korvathium is not a real element on the periodic table.”*) accumulated more length penalty than one-word hallucinations (`Fe`, `Jupiter`).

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

**Concrete example of why localization wins in error detection:**
- **Catching a real mistake (`cf26`, Nile River):** Qwen stumbles onto a wrong answer with weakest-link `answer_min_prob = 0.3757` and **3.01 bits** of entropy (flagged immediately by `answer_min_logprob`, compared to `> 0.98` on known capitals).
- **Not punishing a valid refusal (`fb20`, fictional *Korvathium*):** A helpful refusal (*“Korvathium is not a real element on the periodic table.”*, 11 tokens) gets penalized heavily by `full_sum_logprob` and `-full_tokens` simply for using 11 words, whereas a 1-word hallucination like `"Fe"` pays almost zero length tax!

**What this means.** Localized single-pass token scores are a remarkably strong zero-cost signal for ranking likely mistakes above likely right answers—but **ranking is not the whole story**, which leads directly to the next three labs.

---

## Overall conclusions

1. **Fluent text hides doubt, but `lm_head` exposes most of it.** Guesses and hallucinations usually leave a clear fingerprint—a low-probability weakest-link token with high entropy and a narrow margin over rivals—even when surrounding tokens look 100% certain.
2. **Never score a whole sentence blindly.** Summing logprobs punishes longer answers; averaging the whole sentence lets echoed question words mask a guessed fact. Normalizing and isolating the answer-bearing tokens fixes most of both biases.
3. **Why token scores alone are not enough (and why Lab 03 comes next):**
   - **High entropy does not always mean ignorance (wording vs. meaning).** On `cf12` (*What kind of animal is Moby-Dick?*), Qwen answered *“Whale.”* (correct) with only **37.22%** probability and **3.1198 bits** of entropy—simply because *“Whale”*, *“A whale”*, and *“Sperm whale”* split the vote across equivalent phrasings.
   - **Low entropy does not always mean truth.** Familiar misconceptions or arithmetic slips (like `64 × 47 = 2928` at **80.07%** probability) can still be chosen confidently on a single greedy path, and raw token probabilities are not yet calibrated percentages (Lab 04).

---

## Reproduce and explore

From the repository root in PowerShell, create or reuse `.venv` to run all 215 questions, regenerate the tables and charts, and run the test suite:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
cd 02-token-entropy-and-logprobs
..\.venv\Scripts\python -m src.lab --output results/lab215
..\.venv\Scripts\python -m pytest -q
```

After an initial run saves `scores.pt` locally (excluded from git via `.gitignore`), pass `--cache results/lab215/scores.pt` to regenerate all CSV tables and PNG figures in seconds without re-running the model. To also run the live Qwen two-pass integration test in `pytest`, set `$env:RUN_MODEL_TESTS="1"`. [Notebook](notebooks/token_doubt.ipynb) · [Scoring math](src/scoring.py) · [Two-pass decoder](src/decode.py) · [Experiment CLI](src/lab.py) · [Saved results](results/lab215).

## Limitations

- **Token entropy mixes phrasing doubt with factual doubt.** A single greedy step cannot tell whether three competing tokens mean the *same* thing (*“Whale”* vs. *“A whale”*) or *incompatible* claims (*“Makharovich”* vs. *“Bulgakov”*). Separating wording from meaning requires sampling multiple full answers (Lab 03).
- **Rule-based span tagging has boundary edge cases.** Stripping stopwords and question-echoed words avoids ground-truth leakage, but when a verbose reply adds extra unprompted detail (such as *“World War II ended on September 2, 1945”*), `September` and `2` are included alongside `1945` in the answer span.
- **One greedy trace, one 1.5B model, 215 controlled prompts.** Because Qwen answered 161 of 185 answerable questions right (leaving 24 mistakes), each mistake shifts AUROC by roughly 0.5–1.5 points. Results describe greedy decoding on `Qwen2.5-1.5B-Instruct` over this dataset.

## Where to expand

1. **Sample full completions and cluster by meaning (Lab 03).** Draw multiple stochastic answers per question from `questions.csv` to see whether high token entropy on *“Whale.”* collapses into 100% semantic agreement while *“Sholokhov”* fractures across different names.
2. **Check whether probabilities are honest percentages (Lab 04).** Group predictions by confidence into reliability curves to measure Expected Calibration Error (ECE) and test post-hoc temperature scaling.
3. **Combine prompt surprise with answer entropy to abstain safely (Lab 05).** Pair prompt entity surprisal (Experiment 4) with `answer_min_logprob` (Experiment 5) to build risk–coverage abstention curves across both real and fabricated questions.
