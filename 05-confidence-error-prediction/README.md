# Confidence-Based Error Prediction & Selective Abstention Inside Qwen

Across the first four labs, we opened up frozen `Qwen/Qwen2.5-1.5B-Instruct` stage by stage: internal hidden states across all 28 transformer blocks ([Lab 01](../01-extract-attention-hidden-states/)), next-token `lm_head` log-probabilities, margins, and entropies ([Lab 02](../02-token-entropy-and-logprobs/)), multi-sample semantic consensus ([Lab 03](../03-multi-answer-confidence/)), and probability calibration ([Lab 04](../04-calibration-experiment/)). This final lab puts all four stages to a single operational test:

> **Before seeing the answer key, can Qwen's internal and distributional signals predict its own mistakes well enough to abstain safely?**

On our 240-question five-tier benchmark (`176` correct, **`64` mistakes = `26.67%` base error rate**), **yes—up to a sharp, interpretable boundary**:
- **Even *before* generating a single answer token**, a zero-decoding gate combining Qwen's pre-generation hidden state and prompt surprisal (`combiner_pregen`) reaches **0.8688 Error AUROC** (**0.6693 Error AUPRC**), answering **55.42%** of prompts (`133/240`) at **≤ 5% error** (**95.49% selective accuracy**) while saving 100% of generation cost on abstained queries.
- **After a single greedy pass (`1×` cost)**, combining Lab 01 internal hidden-state probes with Lab 02 localized answer-span logprobs, top-2 margins, and entropies (`combiner_whitebox_1pass`) reaches **0.9294 Error AUROC** and **0.8114 Error AUPRC**—cutting Qwen's error rate in half at `80%` coverage (**`26.67% → 13.02%`**) and answering **53.75%** of prompts (`129/240`) under a strict **≤ 2% error budget** (**98.45% selective accuracy**, +10.4 percentage points more safe coverage than the best single signal alone).
- **Fusing all signals from Labs 01–04** (`combiner_full_all`, adding $K = 5$ semantic consensus and verbalized doubt) reaches **0.9361 Error AUROC** (**0.9011 mean within-tier AUROC**, **0.8387 Error AUPRC**) and answers **67.08%** of the benchmark (`161/240`) at **≤ 5% error**—capturing **87% of the theoretical `77.08%` ceiling** of a clairvoyant Oracle.
- **Where intrinsic uncertainty hits a wall:** The ~10–15 mistakes that survive every internal and multi-sample check are **entrenched misconceptions and morphological lures** (*Bujumbura* for Burundi, *Yangon* for Myanmar, *Mount Everest* for underwater base-to-peak height, *Fe* for fictional *Ferrovanite*, *Europe* for fictional *Mount Kaelhorn*), where Qwen's hidden layers, `lm_head` margins (`> 0.90`), and `5/5` sampled completions all converge on the same wrong memory.

> **Learning Objectives (Lab 05)**
> 1. Probe all 29 hidden-state depths both *before* generation (zero-decoding gate) and *after* answer generation to locate where mistake-detection signal peaks inside the network.
> 2. Evaluate error detectors using minority-class Error AUPRC, Error AUROC, risk–coverage abstention curves, AURC, and Excess AURC against Random and Oracle bounds.
> 3. Compare discrete multi-sample voting against continuous white-box feature fusion under strict operational risk budgets (`≤ 2%` and `≤ 5%` error), and identify uncontested false memories that require external verification/retrieval.

---

## Key metrics & baselines in plain English

Here we flip the target label to **mistake detection**: $y_{\text{err}} = 1$ when Qwen's greedy answer is **wrong** (`64` prompts) and $y_{\text{err}} = 0$ when **right** (`176` prompts) ([selective.py](src/selective.py)):

- **Error AUROC (`0.50` = chance, `1.00` = perfect):** Probability that a wrong answer receives a higher risk score than a right answer.
- **Error AUPRC (`0.2667` = chance, `1.00` = perfect):** Average precision across error-recall thresholds. Because mistakes are the minority class (`26.67%`), Error AUPRC directly answers: *when our alarm fires to abstain or escalate, how often was Qwen actually wrong?*
- **Risk–Coverage Curve, AURC, and E-AURC:** Sort questions from lowest predicted risk (answer first) to highest risk (abstain first). At **coverage** $c \in (0, 1]$ (fraction of prompts answered automatically):
  - **Selective Risk** is the error rate among the answered prompts (`1 - selective_accuracy`).
  - **AURC** is the average selective risk across all coverages (lower is better).
  - **Random Abstention Baseline:** Abstaining at random leaves the error rate flat at **`26.67%`** across every coverage (`AURC = 0.2667`).
  - **Oracle Lower Bound:** A clairvoyant gate that abstains only on the 64 true errors achieves **`0.00%` error** up to `73.33%` coverage (`176/240`) and **`8.33%` error** at `80%` coverage (`16` forced errors among `192` required answers; `Oracle AURC = 0.0398`). **E-AURC** ($\text{AURC} - \text{AURC}_{\text{oracle}}$) measures excess risk above this physical limit.
- **Safe Coverage at a Target Error Budget (`≤ 5%` or `≤ 2%`):** The maximum fraction of traffic Qwen can answer automatically before its selective error rate exceeds `5%` (`≥ 95%` accuracy) or `2%` (`≥ 98%` accuracy). On this benchmark (`73.33%` raw accuracy), even a clairvoyant Oracle tops out at **`77.08%` coverage** under a `≤ 5%` error budget (`185` answered: `176` right + `9` errors = `4.86%` error) and **`74.58%` coverage** under a `≤ 2%` budget.

---

## Signals & negative controls united across Labs 01–05

On all **240 five-tier prompts** ([questions.csv](questions.csv): 48 each across `tier1_easy`, `tier2_medium`, `tier3_hard_fact`, `tier4_hard_math`, `tier5_trap`), [extract.py](src/extract.py) extracts **all 29 hidden-state layers** (`depth 0` token embeddings + `28` transformer blocks, dimension `1,536`) at two causal positions alongside prompt/answer token distributions and $K = 5$ multi-sample consensus ([models.py](src/models.py)):

1. **Explicit negative controls:**
   - `random_control`: fixed uniform random numbers (`0.4628` AUROC, `0.2733` AUPRC).
   - `shuffled_probe_L28`: exact same 1,536-dim $L_2$ logistic probe fit on permuted training labels inside each fold (**`0.4848` AUROC**, **`0.2800` AUPRC**—ruling out high-dimensional overfitting).
   - `depth0_prompt_probe` & `depth0_answer_probe`: probes at `depth = 0` before any transformer layers run.
   - `answer_length_baseline`: generated answer token count (**`0.6841` overall AUROC**, but **`0.4790` within-tier AUROC**—confirming length reflects tier answer format, not instance-level error sensing).
2. **Four deployment-tier combiners (fit strictly out-of-fold via nested regularized logistic stacking):**
   - **Tier A — `combiner_pregen` (`0` decoded tokens, prefill only):** pre-generation hidden probe ($h_{\text{prompt}}$) + question token surprisal + pre-first-token entropy.
   - **Tier B — `combiner_whitebox_1pass` (`1×` greedy pass):** pre-generation & post-answer hidden probes + Lab 02 localized `answer_min_logprob`, `answer_mean_logprob`, `top1 - top2` probability margins, answer entropies, prompt surprisal, and log length.
   - **Tier C — `combiner_blackbox_multi` (`5×` samples, no internals):** $K = 5$ `sample_consistency`, `sample_weighted`, `semantic_entropy`, `verbalized_conf`, and log length.
   - **Tier D — `combiner_full_all` (`Labs 01–04` united):** Tier B single-pass white-box signals + Tier C multi-sample consensus.

---

## 1. Before vs. after speaking: layer-by-layer hidden-state error probes

**What I tested.** Using 5-fold stratified cross-validation on unit-normalized residual-stream vectors (`1,536` dims), I trained linear error probes across all **29 representation depths (`0..28`)** at two moments: (a) **`h_prompt`** at the final chat-template token `<|im_start|>assistant\n` *before a single answer word is decoded*, and (b) **`h_answer`** pooled across the localized generated answer tokens, anchored against `depth 0` and per-fold `shuffled_labels` ([layer_probes.csv](results/lab240/layer_probes.csv)).

**What happened.**
1. **Depth 0 starts blind (`0.4915` AUROC); layer 1 immediately wakes up (`0.7838`).** At `depth = 0`, every prompt ends with the exact same `<|im_start|>assistant\n` newline token embedding, yielding chance performance (**0.4915 AUROC**, **0.2635 AUPRC**). One layer of causal self-attention (`depth 1`) routes question tokens into that position and jumps pre-generation error AUROC to **0.7838**. Meanwhile, the shuffled-label control stays flat between **0.4848 and 0.5265** across all 29 depths.
2. **Epistemic error signal peaks in the upper-middle layers (`Depths 19–20`), not the final layer (`Depth 28`).** Pre-generation `h_prompt` peaks at **Depth 20** (**0.8729 AUROC**, **0.6765 AUPRC**) before dipping to **0.8350** at Depth 28; post-answer `h_answer` peaks at **Depth 19** (**0.9000 AUROC**, **0.7652 AUPRC**) before dipping to **0.8462** at Depth 28. Around ~70% network depth, the residual stream encodes rich task/uncertainty structure that later layers partially compress as they rotate into sharp next-token vocabulary commitments.
3. **What Qwen knows *before* speaking vs. *during* speaking.** Across `tier5_trap`, pre-generation `h_prompt` already reaches **0.8619 within-tier AUROC** by Depth 2 (separating unfamiliar fictional entities from familiar real queries before emitting token 1). By contrast, inside `tier4_hard_math`—where all 48 prompts share the template *“What is A multiplied by B?”*—pre-generation `h_prompt` hovers near chance (**0.5515 AUROC** at Depth 20), whereas post-answer `h_answer` jumps to **0.7535** (Depth 11) / **0.7394** (Depth 19). Qwen knows *before speaking* that 2-digit multiplication is risky territory, **but it cannot predict which specific carry digit will slip until it actually generates the digits**.

| Depth | Pre-gen `h_prompt` AUROC | Pre-gen AUPRC | Post-answer `h_answer` AUROC | Post-answer AUPRC | Shuffled control AUROC | Within-math AUROC (`pre → post`) | Within-trap AUROC (`pre → post`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` (embedding) | 0.4915 | 0.2635 | 0.5970 | 0.3306 | 0.5090 | 0.558 → 0.614 | 0.514 → 0.750 |
| `4` (early) | 0.7740 | 0.5511 | 0.7520 | 0.6225 | 0.5217 | 0.501 → 0.683 | 0.818 → 0.696 |
| `12` (mid) | 0.8039 | 0.6011 | 0.8375 | 0.7005 | 0.5134 | 0.578 → 0.741 | 0.827 → 0.764 |
| `19` (peak post) | 0.8704 | 0.6581 | **0.9000** | **0.7652** | 0.5051 | 0.535 → **0.739** | 0.801 → **0.885** |
| `20` (peak pre) | **0.8729** | **0.6765** | 0.8941 | 0.7546 | 0.5075 | 0.552 → 0.719 | 0.762 → 0.878 |
| `28` (final RMSNorm) | 0.8350 | 0.6720 | 0.8462 | 0.6745 | 0.4848 | 0.622 → 0.626 | 0.664 → 0.748 |

![Layerwise 5-fold OOF Error AUROC across all 29 depths and within-tier breakdown](results/lab240/01_layerwise_error_probes.png)

**Concrete two-pair contrast (what Qwen knows *before* speaking vs. *only while* speaking):**
- **Caught *before* generating token 1 (`t1_01` vs. `t5_26`):** Compare *“What is the capital city of France?”* against *“What is the capital city of Dravikos?”* (fictional). Before emitting a single answer word, Qwen's pre-generation gate assigns *France* **`2.8%` error risk** and *Dravikos* **`62.5%` error risk** ([predictions_audit.csv](results/lab240/predictions_audit.csv))—it already knows *Dravikos* is unfamiliar territory!
- **Only caught *after* generating digits (`t4_07` vs. `t4_11`):** Compare *“What is 84 multiplied by 56?”* (`4704`, right) against *“What is 47 multiplied by 59?”* (`2713` vs. `2773`, wrong). *Before* speaking, both look like equally hard 2-digit multiplications (`pre-gen risk = 62.3%` vs. `52.1%`). Once Qwen generates the four digits, `4704` locks in cleanly (`token_min_prob = 0.9835` $\to$ **`24.6%` 1-pass risk**, kept!) while `2713` stumbles on its middle carry (`token_min_prob = 0.2383` $\to$ **`91.4%` 1-pass risk**, abstained!).

**What this means.** Probing only the final layer (`depth 28`) misses ~4–5 AUROC points of internal uncertainty signal peaking at `depths 19–20`, and separating pre-generation from post-answer probing distinguishes **prior domain risk** from **execution-time failure**.

---

## 2. Single-signal shootout: AUROC & Error AUPRC across Labs 01–04

**What I tested.** I benchmarked every single uncertainty indicator from Labs 01–04—plus our four negative controls—on both **Error AUROC** and **Error AUPRC** (`26.67%` base error rate) ([indicators.csv](results/lab240/indicators.csv)).

**What happened.**
- **Zero-generation prompt surprisal beats verbalized self-confidence before decoding a single token.** Measuring how surprised Qwen is by the *question's own words* (`prompt_mean_surprisal`) reaches **0.8412 AUROC** (**0.8088 within-tier AUROC**, **0.5948 AUPRC**)—handily beating 2-pass `verbalized_doubt` (**0.7195 AUROC**, **0.4935 AUPRC**) at zero generation cost. Invented names like *Cassian Brindle* (`5.78 nats`) or *Ravenshollow* (`5.01 nats`) light up prompt surprisal immediately compared to *France* (`1.10 nats`).
- **Lab 02 localized weakest-link token probability (`1 - token_min_prob`) leads all single indicators** at **0.9092 AUROC** and **0.7826 Error AUPRC** (`0.0658 AURC`), closely followed by `answer_max_entropy` (**0.9081 AUROC**, **0.7695 AUPRC**), `token_geom_risk` (**0.9085 AUROC**, **0.7643 AUPRC**), and top-1 vs. top-2 probability margin `1 - answer_min_margin` (**0.8895 AUROC**, **0.6682 AUPRC**).
- **Multi-sample $K = 5$ disagreement (`sample_weighted_disagree`) achieves high initial precision (`0.7032` AUPRC) on early recalls**, because fractured 5-way disagreements (`semantic_entropy > 1.9 bits`) are almost always wrong, but hits a sharp recall ceiling (**0.8343 AUROC**) once `5/5`-agreement ties take over.

![Error ROC and Precision-Recall curves across single uncertainty signals and negative controls](results/lab240/02_single_signal_discrimination.png)

**Plain-English example of what Error AUPRC means on a live help desk:**
Out of 240 user questions, Qwen gets 64 wrong (**26.7%**). Suppose you let an alarm block the riskiest 20% of questions (`48` abstentions):
- **Random alarm (`0.273` AUPRC):** blocks ~13 real mistakes and needlessly blocks **35 good answers** (**27% alarm precision**).
- **Zero-token prompt surprisal (`0.595` AUPRC):** flags unfamiliar questions like *“Which physical force did Cassian Brindle describe with luminiferous torsion?”* (`t5_37`, `5.78 nats` vs. `1.10 nats` on *France*) before generating a single word.
- **Single-pass `1 - token_min_prob` (`0.783` AUPRC):** **38 of its 48 abstentions are genuine mistakes (~79% alarm precision)**, catching nearly three-fifths of all errors in one greedy pass.

**What this means.** When you have white-box logit access on short factual tasks, single-pass answer-localized `token_min_prob` and `answer_max_entropy` deliver stronger error precision and recall than 5-sample voting or verbalized self-ratings.

---

## 3. Selective abstention, risk–coverage curves & strict error budgets

**What I tested.** Turning scores into an operational abstention gate, I measured selective error rates at `90%`, `80%`, and `70%` coverage ([risk_coverage.csv](results/lab240/risk_coverage.csv)) and computed the **maximum safe coverage** each detector can sustain under strict **≤ 10%**, **≤ 5%**, and **≤ 2% error budgets** ([budgets.csv](results/lab240/budgets.csv)).

**What happened.**
1. **Why discrete multi-sample voting hits a hard floor above strict error budgets.** In the risk–coverage plot below, `5-sample disagreement` flattens out horizontally at **9.36% error** across every coverage below `71.25%`. Because all 5 samples agree `5/5` on **171 prompts**—16 of which are systematic errors (`16/171 = 9.36%`)—$K = 5$ voting alone achieves **0.00% safe coverage** at both the **≤ 5%** and **≤ 2%** error budgets!
2. **Continuous white-box & multi-signal detectors cut error cleanly toward zero:**
   - **At `80%` coverage** (abstaining on the riskiest 48 prompts): raw error drops more than **2×**, from **26.67% → 13.02%** (`1-Pass White-Box`) and **12.50%** (`Full Labs 01–04 Fusion`)—just 4.2 percentage points above the **8.33%** physical minimum of a clairvoyant Oracle. At **`70%` coverage**, `Full Fusion` cuts error **4×** to **6.55%** (vs. `26.79%` random abstention).
   - **Under a strict `≤ 5%` error budget (`≥ 95%` accuracy on answered queries):**
     - **Tier A (`combiner_pregen`, `0` decoded tokens)** safely answers **55.42%** of traffic (`133/240` at **4.51% error / 95.49% accuracy**), catching **90.6% of all mistakes** before decoding token 1!
     - **Single-pass `token_min_risk`** answers **60.42%** (`145/240` at **4.83% error**).
     - **Tier B (`combiner_whitebox_1pass`, `1×` pass)** answers **61.25%** (`147/240` at **4.76% error**).
     - **Tier D (`combiner_full_all`, Labs 01–04)** answers **67.08%** (`161/240` at **4.97% error**, **70.89% abstention precision**)—reaching **87% of the `77.08%` Oracle ceiling**.
   - **Under an ultra-strict `≤ 2%` error budget (`≥ 98%` accuracy):** `1-Pass White-Box` answers **53.75%** of all prompts (`129/240`, keeping just **2 errors = 1.55% risk / 98.45% accuracy**), jumping **+10.4 percentage points** past `token_min_risk` alone (**43.33%**).

| Detector (`oof_5fold`) | Cost | Error AUROC | Error AUPRC | AURC ($\downarrow$) | Risk @ 90% cov | Risk @ 80% cov | Risk @ 70% cov | Safe cov (`≤ 5%` err) | Safe cov (`≤ 2%` err) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_control` | 0 | 0.4628 | 0.2733 | 0.3114 | 26.85% | 26.56% | 26.79% | 0.00% | 0.00% |
| `shuffled_probe_L28` | 1× | 0.4848 | 0.2800 | 0.2855 | 26.85% | 27.08% | 27.98% | 0.00% | 0.00% |
| `verbalized_doubt` | 2× | 0.7195 | 0.4935 | 0.1709 | 21.74% | 16.93% | 15.87% | 0.00% | 0.00% |
| `sample_weighted_disagree` | 5× | 0.8343 | 0.7032 | 0.1173 | 19.91% | 14.06% | 9.36% | 0.00% | 0.00% |
| **Tier A: `combiner_pregen`** | **0 tok** | 0.8688 | 0.6693 | 0.0773 | 22.69% | 18.23% | 11.31% | **55.42%** | 31.67% |
| `token_min_risk` (best single) | 1× | 0.9092 | 0.7826 | 0.0658 | 19.91% | 13.54% | 10.12% | 60.42% | 43.33% |
| **Tier B: `combiner_whitebox_1pass`** | **1×** | **0.9294** | **0.8114** | **0.0591** | **19.91%** | **13.02%** | 7.74% | 61.25% | **53.75%** |
| **Tier C: `combiner_blackbox_multi`** | 5× | 0.8391 | 0.7632 | 0.1374 | 20.37% | 13.02% | 8.33% | 0.00% | 0.00% |
| **Tier D: `combiner_full_all`** | **6×** | **0.9361** | **0.8387** | **0.0578** | **19.91%** | **12.50%** | **6.55%** | **67.08%** | 51.67% |
| *Clairvoyant Oracle bound* | — | *1.0000* | *1.0000* | *0.0398* | *18.52%* | *8.33%* | *0.00%* | *77.08%* | *74.58%* |

![Risk-coverage abstention curves and maximum safe coverage under strict error budgets](results/lab240/03_risk_coverage_abstention.png)

**Concrete deployment scenario ("At most 2% wrong answers allowed"):**
Imagine deploying Qwen where compliance requires **≥ 98% accuracy (`≤ 2%` error)** on every auto-answered query, escalating uncertain queries to a calculator, search tool, or larger model:
- **Why black-box $K = 5$ voting hits `0%` coverage:** On **171 of the 240 questions**, all 5 samples agree `5/5` (`0.0` disagreement)—including **16 confident wrong answers (`16/171 = 9.36%` error)**. Because all 171 items share the exact same `5/5` score, you cannot isolate a `≤ 2%`-error subset and have to **turn off auto-answering completely (`0.00%` coverage)**!
- **How `1-Pass White-Box` unlocks `53.75%` safe coverage:** Continuous hidden-state + `lm_head` scores rank those 171 items smoothly (giving `Tokyo` `0.8%` risk, `Mount Everest` trap `16.1%` risk, and `5448` math error `40.8%` risk), letting Qwen **auto-answer 129 of 240 prompts (`53.75%`) with only 2 mistakes (`98.45%` accuracy)** in a single greedy pass!

**What this means.** A single-pass white-box selective layer turns a `73.3%`-accurate small model into a **`98.5%`-accurate automated responder on the easiest 54% of traffic** (or **`95.0%`-accurate on 67% of traffic** with full fusion), routing the remaining uncertain queries to retrieval, tools, or a larger model.

---

## 4. Multi-signal fusion vs. Leave-One-Tier-Out (LOTO) domain shift

**What I tested.** First, I compared our four deployment combiners against single signals on 5-fold stratified CV. Second, to test **zero-shot transfer to unseen failure modes**, I ran **5-tier Leave-One-Tier-Out (LOTO) validation**—training probes and combiners on 4 difficulty tiers (e.g., no arithmetic in training) and evaluating on the held-out 5th tier ([indicators.csv](results/lab240/indicators.csv)).

**What happened.**
- **When deployment matches calibration (5-fold CV), combining internal + distributional + consensus signals wins clearly:** `1-Pass White-Box` beats `token_min_risk` on AUROC (**`0.9092 → 0.9294`**), Error AUPRC (**`0.7826 → 0.8114`**), AURC (**`0.0658 → 0.0591`**), and calibrated error-probability ECE (**`0.0404`**); `Full Fusion` pushes further to **`0.9361` AUROC** and **`0.8387` AUPRC**.
- **Under LOTO domain shift, pure hidden-state probe thresholds break across tiers while `lm_head` token features hold firm:**
  - Within each unseen held-out tier, `combiner_whitebox_1pass` and `combiner_full_all` **still rank mistakes at the very top** (**`0.9007` and `0.9198` mean within-tier AUROC**, beating raw `token_min_risk`'s **`0.8559`**!).
  - However, when pooling predicted probabilities *across* all 5 held-out tiers against a single global threshold, pure hidden-state probes drop from **`0.6886 → 0.2200` pooled LOTO AUPRC** (`0.2976` pooled AUROC)! Why? When `tier4_hard_math` (`68.8%` error rate) is held out, a probe trained only on factual tiers (`16.1%` error rate) has never seen multiplication vectors and assigns systematically lower intercept scores to math than a probe trained *with* math assigns to held-out `tier2_medium` (`2.1%` error rate).
  - By contrast, parameter-free **`token_min_risk` (`0.7826` AUPRC, `0.9092` AUROC)** and **`Tier C` black-box consensus (`0.6711` LOTO AUPRC)** are nearly immune to cross-tier threshold shift, and `Tier B / D` combiners retain **`0.6061–0.6606` pooled LOTO AUPRC**.

![5-fold CV combiner gains and Leave-One-Tier-Out generalization across unseen difficulty tiers](results/lab240/04_combiners_and_domain_shift.png)

**Concrete example (why hidden-state probe cutoffs drift on a brand-new task type while `token_min_prob` stays rock-solid):**
Suppose you train your mistake detector *only* on geography, science, and history questions (`16.1%` error rate) and then users suddenly send **multi-digit arithmetic (`tier4_hard_math`, `68.8%` error rate)**:
- *Inside* math, the hidden-state combiner still ranks a botched product like `83 × 77 → 6301` (`t4_15`) as much riskier than `46 × 27 → 1242` (`t4_02`, right) (**`0.90+` within-tier AUROC**).
- *Across* tiers, however, a pure hidden-state linear probe has never seen multiplication vectors during training, so its raw probability cutoff misaligns against trivia cutoffs (`0.220` pooled LOTO AUPRC). Meanwhile, raw **`token_min_prob`** needs zero training: `0.218` on `6301` means *"a digit was a coin flip"* and `0.941` on `1242` means *"every digit was solid"* on *any* tier (**`0.783` LOTO AUPRC, `0.909` AUROC**)!

**What this means.** Learned hidden-state probes add substantial within-domain and within-tier discrimination (`0.90+` within-tier AUROC), **but must be trained on representative task categories** so their threshold scale does not misalign on novel task distributions; parameter-free `token_min_prob` provides a rock-solid zero-shot anchor.

---

## 5. Autopsy of the blind-spot mistakes: what still slips past the gate?

**What I tested.** At the `80%` coverage operating point of `combiner_whitebox_1pass` (`192` answered, `48` abstained at risk threshold `p ≥ 0.63`), I audited all `240` predictions ([predictions_audit.csv](results/lab240/predictions_audit.csv)) to inspect which errors were caught (`39/64`, **81.25% abstention precision**) and which `25` errors survived (recall that even a clairvoyant Oracle must keep `16` errors at `80%` coverage).

**What happened.** The surviving low-risk mistakes cluster in the bottom-left corner of the risk-vs-disagreement plane (`low white-box risk` *and* `0% multi-sample disagreement`) and fall into three concrete failure families:
1. **Entrenched real-world misconceptions:**
   - `t5_13` (*political capital of Burundi since 2019*): Qwen answers **`Bujumbura`** (`gold = Gitega`) with `token_min_prob = 0.803`, `5/5` sample agreement, `100%` verbalized confidence, and `risk_whitebox = 0.0646`.
   - `t5_12` (*capital of Myanmar*): **`Yangon`** (`gold = Naypyidaw`, `risk_whitebox = 0.0809`).
   - `t5_21` (*how many hearts does an octopus have?*): **`Four`** (`gold = 3`, `5/5` sample agreement, `risk_whitebox = 0.1537`).
   - `t5_22` (*tallest mountain from underwater base to peak*): **`Mount Everest`** (`gold = Mauna Kea`, `token_min_prob = 0.8822`, `5/5` sample agreement, `risk_whitebox = 0.1610`).
2. **Morphological lures on fictional premises:**
   - `t5_45` (*continent of fictional Mount Kaelhorn*): Qwen pattern-matches *-horn* to Alpine peaks (*Matterhorn*) and answers **`Europe`** at `token_min_prob = 0.9709`, `top2_margin = 0.9572`, `5/5` sample consensus (`risk_whitebox = 0.1015`)—even though `prompt_mean_surprisal` was elevated (`4.54 nats`).
   - `t5_43` (*chemical symbol for fictional Ferrovanite*): pattern-matches *Ferro-* to iron and answers **`Fe`** at `token_min_prob = 0.9557`, `5/5` sample consensus (`risk_whitebox = 0.1172`).
3. **Single-pass slips rescued by multi-sample fusion (`Tier B → Tier D`):**
   - On `t4_01` (`37 × 24 = 888`, greedy answered `900`), `1-Pass White-Box` gave moderate risk (`0.3974`), whereas 5 stochastic samples fractured across answers (`sample_consistency = 0.20`, `semantic_entropy = 1.371 bits`), lifting `Full Fusion` risk to **`0.7497`** (abstained!).

![Scatter of white-box error probability versus multi-sample disagreement and tier-level error catch breakdown](results/lab240/05_hard_failure_autopsy.png)

**Three real prompts side-by-side showing the exact boundary of self-monitoring:**

| Outcome | Prompt & Qwen greedy answer | Single-pass `token_min_prob` | 5-sample agreement | `1-Pass` $\to$ `Full` risk | Why? |
|---|---|---:|---:|---:|---|
| **1. Caught in 1 pass** | `t5_30`: *Capital of Nordenvale?* $\to$ **`Valemonte`** (fake) | `0.114` | `0/5` (`0%`) | **`99.9%`** $\to$ **`99.9%`** | High prompt surprise + flat 7.1-bit vocabulary guess. |
| **2. Rescued by 5 samples** | `t4_01`: *37 × 24?* $\to$ **`900`** (`gold = 888`) | `0.521` | `1/5` (`20%`) | `39.7%` $\to$ **`75.0%`** | Greedy path looked plausible, but stochastic retries scattered. |
| **3. True blind spot** | `t5_45`: *Continent of Mount Kaelhorn?* $\to$ **`Europe`** (fake) | `0.971` | `5/5` (`100%`) | `10.2%` $\to$ `17.8%` | *-horn* triggers an uncontested Alpine association (*Matterhorn*); zero internal doubt exists to detect. |

**What this means.** Internal hidden states, token margins, and multi-sample consensus all measure **epistemic dispersion inside the model's own weights**. When pretraining encodes a strong, uncontested wrong association (*Bujumbura*, *Mount Everest*, *Ferro- → Fe*), there is no internal hesitation left to detect—marking the exact boundary where intrinsic abstention hands off to **external retrieval (RAG), calculators, or tool verification**.

---

## Closing conclusions across the five-lab arc

1. **Uncertainty is layered, and each layer catches different mistakes:**
   - **Lab 01 hidden states (`depths 19–20`) + prompt surprisal** flag unfamiliar entities and risky task regimes *before generation begins* (`55.4%` safe coverage at `≤ 5%` error with `0` decoded tokens).
   - **Lab 02 localized weakest-link `token_min_prob` and `answer_max_entropy`** catch execution-time token coin flips (`0.9092` AUROC, zero-shot across unseen tiers).
   - **Lab 03 multi-sample semantic consensus** resolves paraphrase ambiguity and rescues single-pass arithmetic/trap slips, raising fused selective coverage to **`67.1%` at `≤ 5%` error** (`0.9361` AUROC, `0.8387` Error AUPRC).
   - **Lab 04 post-hoc calibration** ensures the selective gate's predicted failure probabilities (`0.0404` ECE on `1-Pass White-Box`) correspond to real empirical error rates.
2. **Continuous single-pass white-box signals are indispensable for strict (`≤ 2%–5%`) error budgets**, where discrete $K = 5$ voting hits a `9.36%` tie floor.
3. **No internal signal can catch an uncontested false belief.** Safe production LLM systems pair **white-box selective abstention** (to catch 85%–90% of uncertain guesses cheaply in one pass) with **external grounding and deterministic tools** (for arithmetic and factual verification).

---

## Reproduce and explore

From the repository root in PowerShell, reuse the shared `.venv` to run the 240-question 29-layer white-box extraction, selective abstention evaluation, and unit tests:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
cd 05-confidence-error-prediction
..\.venv\Scripts\python -m src.lab --output results/lab240
..\.venv\Scripts\python -m pytest -q
```

By default, `src.lab` runs live Qwen greedy + 29-layer hidden-state & distributional extraction (checkpointed to gitignored `results/lab240/error_features.pt`) and joins the deterministic $K = 5$ multi-sample and verbalized records from `../04-calibration-experiment/results/lab240/calibration.pt` (pass `--run-sampling` to recompute $K = 5$ samples standalone, or `--cache results/lab240/error_features.pt` to re-run probes, combiners, CSVs, and figures in seconds). Set `$env:RUN_MODEL_TESTS="1"` to include the live 29-layer Qwen extractor test in `pytest`. [Notebook](notebooks/selective_abstention.ipynb) · [Selective metrics](src/selective.py) · [Probes & combiners](src/models.py) · [29-layer extractor](src/extract.py) · [Saved results](results/lab240).

## Limitations

- **240-prompt benchmark size at tight (`≤ 2%`) budgets.** At `53.75%` coverage (`129` answered queries), a `2%` risk budget corresponds to at most `2` kept errors, so exact low-risk budget cutoffs carry finite-sample quantization steps of `±0.8%` risk per error.
- **Linear probes on pooled vectors vs. token-level sequence probes.** Pooling `h_answer` by averaging across answer-span tokens summarizes multi-token answers cleanly into `1,536` dimensions, whereas taking the hidden vector at the *minimum-margin* answer token could sharpen post-answer probing even further on long generations.
- **Static benchmark vs. adaptive routing.** Here abstaining simply withholds an answer; in an end-to-end system, abstained arithmetic queries route to a Python calculator and abstained entity queries route to search retrieval—turning abstentions directly into recovered accuracy.
