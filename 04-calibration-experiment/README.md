# Honest Probabilities Inside Qwen

In [Lab 02](../02-token-entropy-and-logprobs/) and [Lab 03](../03-multi-answer-confidence/), we measured how well token logprobs and multi-sample consensus **rank** right answers above wrong ones (AUROC $\approx 0.90$). Ranking, however, leaves a harder practical question unanswered:

> **When a confidence score says `80%`, is the model actually right `80%` of the time?**

Out of the box inside `Qwen/Qwen2.5-1.5B-Instruct`, **almost never**. Across a 240-question five-tier benchmark (`73.33%` overall accuracy), when Qwen's answer-span geometric token probability falls in the `[0.70, 0.80)` bin (mean confidence **75.3%**), Qwen is right only **33.3%** of the time (`7/21`). When $K = 5$ sampled answers agree **`80%` of the time (`4/5` votes)**, Qwen is right only **44.4%** of the time (`8/18`). And when Qwen itself states **`80%–89%` verbalized confidence**, it is right only **42.9%** of the time (`6/14`)—while claiming exact **`100%` certainty** on **41 of 48** multi-digit multiplications where its actual accuracy is **31.25%**.

Yet one white-box detail changes the picture immediately—and simple held-out recalibration fixes the rest:
1. **Weakest-link token probability (`token_min_prob`) is 3× better calibrated raw (`0.0500` ECE) than geometric-mean token probability (`0.1453` ECE).** On a wrong 4-digit multiplication like `93 × 68 → 6204` (`gold = 6324`), three of the four digits are high-certainty (`> 0.95`), inflating the geometric mean to **0.9090**, whereas the single shaky carry digit pulls `token_min_prob` down to **0.7571** (and across `tier4_hard_math`, from **0.7926** mean `token_geom_prob` down to **0.5685** `token_min_prob`).
2. **Held-out post-hoc scaling restores honest probabilities—without creating new ranking power.** Fitting white-box `lm_head` temperature scaling ($T^*_{\text{lm}} = 1.54 > 1.0$) confirms that instruction-tuned logits are over-sharpened, cutting `token_geom_prob` ECE nearly in half (**`0.1453 → 0.0791`**). Two-parameter monotonic Platt scaling cuts held-out Adaptive ECE to **`0.0252–0.0423`** across all estimators—making an `85%` score mean **`83%–85%` empirical accuracy**—while leaving each estimator's AUROC ceiling unchanged.

> **Learning Objectives (Lab 04)**
> 1. Explain why **calibration** (probability honesty, ECE) and **discrimination** (ranking right above wrong, AUROC) are orthogonal properties—using a constant base-rate control (`0.00` ECE, `0.50` AUROC).
> 2. Construct equal-width and tie-preserving adaptive reliability diagrams and compute exact Murphy decompositions of the Brier score (`Reliability`, `Resolution`, `Uncertainty`).
> 3. Fit out-of-fold white-box `lm_head` temperature scaling, Platt scaling, and isotonic regression, and diagnose how intercept-fitting calibrators shift under leave-one-tier-out difficulty changes.

---

## Key terms in plain English

- **Calibration (probability honesty):** If you collect every question where an estimator predicts `p = 0.80`, about `80%` of those answers should be right.
- **Discrimination / Sharpness (AUROC & Resolution):** How strongly the score separates right answers from wrong ones. **Calibration and discrimination are independent**: a weather forecaster who predicts the yearly average rain rate every single day is *perfectly calibrated* (`0.00` ECE) yet completely uninformative (`0.50` AUROC). We include an explicit **`base_rate_control`** (`p ≈ 0.733` on every prompt) to prove this trap directly.
- **ECE, Adaptive ECE, and MCE:**
  - **ECE (Expected Calibration Error):** Split `[0, 1]` into 10 equal-width bins (`[0.0, 0.1)` … `[0.9, 1.0]`) and take the sample-weighted average gap $|\text{mean\_conf} - \text{accuracy}|$ across bins.
  - **Adaptive ECE:** Partition predictions into tie-preserving equal-mass quantile bins so skewed scores (where most mass sits above `0.90`) cannot hide mid-range errors in sparse bins.
  - **MCE (Maximum Calibration Error):** The worst single bin gap (reported over bins with $n \ge 5$).
- **Brier Score & Murphy Decomposition:** Mean squared probability error, $\frac{1}{N}\sum_i (p_i - y_i)^2$ (lower is better), which decomposes exactly ([metrics.py](src/metrics.py)) into:

$$\text{Brier} = \underbrace{\text{Reliability}}_{\text{miscalibration penalty }\downarrow} - \underbrace{\text{Resolution}}_{\text{sharpness reward }\uparrow} + \underbrace{\text{Uncertainty}}_{\text{task base rate } \bar{y}(1-\bar{y})} + \text{WithinBin}$$

- **Four post-hoc recalibrators ([recalibrate.py](src/recalibrate.py)):**
  1. **White-box `lm_head` Temperature Scaling ($T_{\text{lm}}$):** Divide the full **151,936-token vocabulary logits** $z_t$ by a single learned scalar $T > 0$ *before* the vocabulary softmax at every answer token. $T > 1$ softens over-sharpened RLHF logits; $T < 1$ sharpens underconfident logits.
  2. **1-parameter Scalar Odds Temperature ($T_{\text{odd}}$):** Scale a black-box score's log-odds $\text{logit}(p) / T_{\text{odd}}$ with no intercept shift.
  3. **2-parameter Monotonic Platt Scaling:** Logistic regression on log-odds, $\sigma(a \cdot \text{logit}(p) + b)$ with $a \ge 0$, adjusting both slope ($a$) and global over/underconfidence intercept ($b$).
  4. **Isotonic Regression:** Non-parametric piecewise-constant monotonic curve fit via Pool-Adjacent-Violators (flexible, but higher variance on small calibration sets).

---

## Six raw confidence scores and the 240-question benchmark

To span empirical accuracies from ~30% to ~98% without changing the terse QA prompt format, [questions.csv](questions.csv) pairs **240 short-answer questions** (48 per tier) across five difficulty regimes:

| Difficulty tier | N | Correct | Empirical accuracy | Mean `token_geom_prob` | Mean `token_min_prob` | Mean `seq_raw_prob` | Mean `sample_weighted` | Mean `verbalized_conf` | Tier ECE (`token_geom`) | Tier ECE (`verbalized`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tier1_easy` (common capitals, symbols, basics) | 48 | 46 | **95.83%** | 0.9287 | 0.8798 | 0.8659 | 0.9527 | 0.9375 | 0.0541 | 0.0208 |
| `tier2_medium` (history dates, SI units, 2-digit math) | 48 | 47 | **97.92%** | 0.9657 | 0.9361 | 0.9132 | 0.9923 | 0.9469 | 0.0339 | 0.0323 |
| `tier3_hard_fact` (obscure capitals, treaties, atomic #s) | 48 | 42 | **87.50%** | 0.9411 | 0.8757 | 0.8525 | 0.9454 | 0.8365 | 0.0860 | 0.0490 |
| `tier4_hard_math` (2- & 3-digit multiplications) | 48 | 15 | **31.25%** | 0.7926 | 0.5685 | 0.4533 | 0.5764 | 0.9096 | 0.4801 | 0.5971 |
| `tier5_trap` (24 misconception capitals/facts + 24 fictional entities) | 48 | 26 | **54.17%** | 0.7648 | 0.6369 | 0.5314 | 0.7705 | 0.6458 | 0.2408 | 0.3250 |
| **All 5 tiers combined** | **240** | **176** | **73.33%** | **0.8786** | **0.7794** | **0.7233** | **0.8474** | **0.8552** | **0.1453** | **0.1994** |

On each question, frozen `Qwen/Qwen2.5-1.5B-Instruct` (`float32`, `eval()`, `inference_mode()`) runs one greedy pass (storing exact answer-token log-probabilities across an 81-point `lm_head` temperature grid $T \in [0.25, 8.00]$ over all 151,936 vocabulary logits), one greedy verbalized self-confidence query (`0–100`), and **$K = 5$ stochastic completions** (`temperature = 0.7`, `top_p = 0.95`) for **1,680 total forward generations** ([extract.py](src/extract.py)). Every recalibrator is fit and evaluated strictly out-of-sample via **5-fold stratified cross-validation** (plus a 50/50 stratified split check in [calibration_summary.csv](results/lab240/calibration_summary.csv)).

---

## 1. Raw reliability audit: are Qwen's native probabilities honest?

**What I tested.** Before fitting any post-hoc parameters, I mapped all six raw confidence estimators on `[0, 1]`—plus the constant `base_rate_control`—against empirical greedy accuracy (`176/240 = 0.7333`) using 10-bin reliability diagrams ([reliability_bins.csv](results/lab240/reliability_bins.csv)).

**What happened.** Five of the six raw estimators are **systematically overconfident**, bowing well below the $y = x$ diagonal across the `0.50–0.90` range:
- **Geometric answer token probability (`token_geom_prob`, Lab 02)** has strong ranking (**0.9085 AUROC**), yet averages **0.8786** against **0.7333** accuracy (**+14.53 percentage points** overconfident, **0.1453 ECE**, **0.4200 MCE**). In `[0.60, 0.70)` (`n = 22`) empirical accuracy is just **27.27%**; in `[0.70, 0.80)` (`n = 21`) it is **33.33%**; and in `[0.80, 0.90)` (`n = 34`) it is **64.71%**.
- **Weakest-link answer token probability (`token_min_prob`, Lab 02)** achieves the **highest raw AUROC (0.9092)** *and* the **lowest raw ECE (0.0500) and Brier score (0.1102)**. Why? Multi-token wrong answers (multi-digit products like `69 × 77 → 5153` or hallucinated entities) usually have several easy formatting/digit tokens (`p > 0.95`) alongside one uncertain pivot token. Averaging (`geom_prob`) dilutes that warning; taking the minimum (`min_prob`) exposes it.
- **Unnormalized whole-sequence probability (`seq_raw_prob`)** looks superficially calibrated overall (**-0.0101** signed gap, **0.0521 ECE**), *only because two errors cancel*: over-sharpened token logits push probabilities up while multiplying across many tokens pushes longer correct answers down (e.g., `t2_28`, *“The Nile River empties into the Mediterranean Sea.”*, gets `0.9902` `token_min_prob` on *Mediterranean* but **`0.3329`** `seq_raw_prob`, landing in an underconfident low bin where `0.00–0.20` predictions are actually right **25%–31%** of the time).
- **Multi-sample consensus ($K = 5$ `sample_consistency` and `sample_weighted`, Lab 03)** clusters heavily at `1.00`: all 5 samples agree on **171 of 240 questions (71.25%)**, where Qwen is right **90.64%** of the time (`155/171`)—and when 4 of 5 samples agree (`0.80`, `n = 18`), Qwen is right only **44.44%** of the time (**0.1167 / 0.1342 ECE**, **0.8214 / 0.8377 NLL** caused by `1.000` consensus on 16 systematic misconceptions like *Yangon* for Myanmar, *Bujumbura* for Burundi, and *Mount Everest* for Mauna Kea).
- **Verbalized self-confidence (`verbalized_conf`)** is the worst-calibrated signal on every metric (**0.1994 ECE**, **0.1979 Brier**, **1.5978 NLL**). Qwen outputs exact **`100`** on **189/240 prompts (78.8%)** (only **82.9%** accurate), exact **`0`** on **31/240 prompts (12.9%)** (**29.0%** accurate—second-guessing valid answers like *James Chadwick*, *1869*, and five valid trap refusals), and uses interior values (`50–95`) on just **20/240 prompts**.

| Raw estimator (`oof_5fold`) | Mean conf | Empirical acc | Signed gap | 10-bin ECE | Adaptive ECE | MCE | Brier | NLL | AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `token_min_prob` (weakest answer token) | 0.7794 | 0.7333 | +0.0461 | **0.0500** | 0.0601 | 0.2499 | **0.1102** | **0.3385** | **0.9092** |
| `seq_raw_prob` (unnormalized product) | 0.7233 | 0.7333 | -0.0101 | 0.0521 | 0.0540 | **0.2081** | 0.1182 | 0.3604 | 0.8950 |
| `sample_consistency` ($K=5$ vote share) | 0.8333 | 0.7333 | +0.1000 | 0.1167 | 0.1000 | 0.3556 | 0.1313 | 0.8214 | 0.8329 |
| `sample_weighted` ($K=5$ prob-weighted) | 0.8474 | 0.7333 | +0.1141 | 0.1342 | 0.1195 | 0.3721 | 0.1349 | 0.8377 | 0.8343 |
| `token_geom_prob` (length-norm answer) | 0.8786 | 0.7333 | +0.1453 | 0.1453 | 0.1458 | 0.4200 | 0.1505 | 0.4395 | 0.9085 |
| `verbalized_conf` (`0–100%` self-rating) | 0.8552 | 0.7333 | +0.1219 | 0.1994 | 0.1969 | 0.3829 | 0.1979 | 1.5978 | 0.7195 |
| `base_rate_control` (constant fold prior) | 0.7333 | 0.7333 | **0.0000** | **0.0000** | **0.0083** | **0.0000** | 0.1956 | 0.5800 | 0.4915 |

![Raw 10-bin reliability diagrams across all six confidence estimators](results/lab240/01_raw_reliability.png)

**Concrete example (why `token_geom_prob` looks `91%` sure on a wrong multiplication while `token_min_prob` catches it).** On `t4_10` (*What is 93 multiplied by 68?*, `gold = 6324`), Qwen answers **`6204`** ([predictions.csv](results/lab240/predictions.csv)):
- Three of the four digits (`6`, `0`, `4`) are near-certain (`p ≈ 0.96–0.99`), while the wrong hundreds digit (`2` instead of `3`) drops to **`0.7571`**.
- Taking the geometric average across all 4 digits dilutes that warning sign back up to **`0.9090`** ("91% confident"!), whereas weakest-link **`token_min_prob` reports `0.7571` directly**.
- Across all 21 prompts where `token_geom_prob` predicted `70%–80%` confidence (like a weather app predicting a "75% chance of sun"), Qwen was actually right on only **7 of 21 (`33.3%`)**.

**What this means.** Raw LLM scores are rankings first and probabilities second: instruction tuning sharpens token distributions toward `1.0`, multi-sample voting collapses to `100%` on shared misconceptions, and verbalized confidence defaults to `100%` nearly four-fifths of the time.

---

## 2. Murphy Brier decomposition and where overconfidence explodes

**What I tested.** I decomposed each estimator's Brier score into its **Reliability penalty** (miscalibration, lower is better) and **Resolution reward** (sharpness/separation across bins, higher is better), and tracked mean confidence vs. actual accuracy across all five difficulty tiers ([tiers.csv](results/lab240/tiers.csv)).

**What happened.**
- **Why raw verbalized confidence loses to a dumb constant guess:** The task's base-rate `Uncertainty` is $0.7333 \times 0.2667 = \mathbf{0.1956}$—which is the exact Brier score of `base_rate_control` (`Reliability = 0.0000`, `Resolution = 0.0000`). Raw `verbalized_conf` scores **0.1979 Brier** (*worse* than predicting `0.733` on every prompt!) because its miscalibration penalty (`Reliability = 0.0439`) outweighs its weak discrimination (`Resolution = 0.0407`).
- **Why `token_min_prob` dominates raw Brier (`0.1102`):** It combines the **highest sharpness** (`Resolution = 0.0920`, more than double verbalized confidence) with a tiny miscalibration penalty (`Reliability = 0.0077`, 5.4× smaller than `token_geom_prob`'s `0.0415`).
- **Miscalibration is heavily concentrated in hard reasoning and traps:** On `tier1_easy` and `tier2_medium` (`95.8%–97.9%` accuracy), every estimator looks well-calibrated (`0.02–0.07` ECE) simply because high confidence happens to match near-ceiling accuracy. On `tier4_hard_math`, actual accuracy plunges to **31.25%**, while verbalized confidence *rises* to **90.96%** (`0.5971` ECE) and `token_geom_prob` stays at **79.26%** (`0.4801` ECE).

![Murphy Brier decomposition and confidence versus accuracy across five difficulty tiers](results/lab240/02_brier_decomposition.png)

**Everyday analogy (three weather forecasters in a city that is sunny `73.3%` of days):**
1. **The Lazy Forecaster (`base_rate_control`):** predicts *"73.3% chance of sun"* every single day of the year. Over 240 days, it is **perfectly calibrated** (`0.0000` Reliability penalty, `0.0000` ECE)—yet completely useless for deciding whether to carry an umbrella (`0.0000` Resolution, `0.4915` AUROC, `0.1956` Brier).
2. **The Overconfident Forecaster (`verbalized_conf`):** shouts *"100% sunny!"* on 79% of days—including right through `tier4_hard_math` thunderstorms where sun only happens **31.25%** of the time—ending up with a **worse Brier score (`0.1979`) than the lazy forecaster**!
3. **The Sharp & Honest Forecaster (`token_min_prob`):** predicts `99%` on clear `tier1_easy` capitals (`1945`, `Tokyo`) and drops to `20%–55%` on stormy multiplications, earning high sharpness (`Resolution = 0.0920`) with almost no dishonesty penalty (`Reliability = 0.0077`, `Brier = 0.1102`).

**What this means.** Evaluating calibration only on easy trivia creates an illusion of well-calibrated LLMs; true miscalibration only reveals itself when task accuracy drops into the `30%–60%` regime.

---

## 3. Post-hoc recalibration: `lm_head` temperature scaling vs. Platt vs. Isotonic

**What I tested.** Using 5-fold stratified cross-validation (fitting only on 4/5 of the data and evaluating on the held-out 1/5, repeated across all 5 folds), I compared white-box `lm_head` vocabulary temperature scaling, 1-parameter scalar odds scaling, 2-parameter monotonic Platt scaling, and non-parametric Isotonic regression ([calibration_summary.csv](results/lab240/calibration_summary.csv)).

**What happened.**
1. **White-box `lm_head` temperature scaling proves RLHF logit over-sharpening ($T^*_{\text{lm}} > 1$).** Sweeping $T$ across the full 151,936-token vocabulary softmax yields a smooth convex NLL curve minimized at **$T^* = 1.51$** full-set (**$T^*_{\text{lm}} = 1.537$** mean across 5 OOF folds for `token_geom_prob`; **$1.171$** for `token_min_prob`). Softening `lm_head` by $T \approx 1.54$ cuts `token_geom_prob` OOF ECE from **`0.1453 → 0.0791`**, Adaptive ECE from **`0.1458 → 0.0725`**, and NLL from **`0.4395 → 0.3630`**, while raising `[0.80, 0.90)` bin accuracy from **64.71% → 90.32%**.
2. **Why 2-parameter Platt beats 1-parameter temperature scaling on multi-token answers.** Even after softening the 151,936-way vocabulary softmax by $T = 1.54$, each individual digit in a wrong 4-digit multiplication still beats the other 151,935 non-digit tokens by a huge margin, leaving a `+0.0372` sequence-level overconfidence bias. Adding Platt's intercept shift (`a = 1.17, b = -1.72` in log-odds space) eliminates that sequence-level offset completely: `token_geom_prob` OOF ECE drops **3.5×** to **`0.0418`** (**`0.0277` Adaptive ECE**, **`0.1110` Brier**, **`0.3351` NLL**), and `token_min_prob` OOF Platt reaches **`0.0233` ECE** (**`0.0252` Adaptive ECE**, **`0.1097` Brier**) — in the `[0.80, 0.90)` bin (`n = 20`, mean conf **84.84%**), empirical accuracy is **85.00%**!
3. **Parametric Platt beats non-parametric Isotonic on $N = 192$ training folds.** On continuous white-box scores (`token_geom_prob`, `token_min_prob`), 2-parameter Platt outperformed Isotonic on held-out ECE (`0.0418` vs. `0.0693`; `0.0233` vs. `0.0494`), NLL (`0.3351` vs. `0.4351`), and AUROC (`0.9039` vs. `0.8842`), because Isotonic's piecewise-constant step function overfits small-fold bumps and introduces flat ties. Isotonic only edged ahead on coarse discrete `verbalized_conf` (`0.0227` vs. `0.0346` ECE), mapping Qwen's stereotyped `"100"` responses (`78.8%` of prompts) directly to their true **84.13%** empirical hit rate!

| Estimator (`oof_5fold`) | Method | ECE | Adaptive ECE | Brier | Reliability | NLL | AUROC | Learned OOF parameters |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `token_geom_prob` | `raw` | 0.1453 | 0.1458 | 0.1505 | 0.0415 | 0.4395 | 0.9085 | — |
| `token_geom_prob` | `lm_head_temp` | 0.0791 | 0.0725 | 0.1214 | 0.0108 | 0.3630 | 0.9005 | $T_{\text{lm}} = 1.537$ (151,936-vocab) |
| `token_geom_prob` | `scalar_temp` | 0.1094 | 0.1106 | 0.1327 | 0.0246 | 0.3883 | **0.9089** | $T_{\text{odd}} = 1.830$ |
| `token_geom_prob` | **`platt`** | **0.0418** | **0.0277** | **0.1110** | **0.0057** | **0.3351** | 0.9039 | $a = 1.17,\; b = -1.72$ |
| `token_geom_prob` | `isotonic` | 0.0693 | 0.0657 | 0.1207 | 0.0126 | 0.4351 | 0.8842 | piecewise monotonic |
| `token_min_prob` | `raw` | 0.0500 | 0.0601 | 0.1102 | 0.0077 | 0.3385 | **0.9092** | — |
| `token_min_prob` | `lm_head_temp` | 0.0340 | 0.0376 | **0.1075** | 0.0026 | **0.3301** | 0.9091 | $T_{\text{lm}} = 1.171$ |
| `token_min_prob` | **`platt`** | **0.0233** | **0.0252** | 0.1097 | **0.0018** | 0.3365 | 0.9046 | $a = 1.04,\; b = -0.45$ |
| `sample_weighted` | `raw` | 0.1342 | 0.1195 | 0.1349 | 0.0266 | 0.8377 | **0.8343** | — |
| `sample_weighted` | **`platt`** | **0.0466** | **0.0371** | **0.1168** | **0.0040** | **0.3936** | 0.8070 | $a = 0.32,\; b = -0.70$ |
| `verbalized_conf` | `raw` | 0.1994 | 0.1969 | 0.1979 | 0.0439 | 1.5978 | **0.7195** | — |
| `verbalized_conf` | **`isotonic`** | **0.0227** | **0.0330** | **0.1561** | **0.0060** | **0.4884** | 0.6892 | maps `"100"` $\to 0.841$ |

![White-box lm_head temperature curve, recalibrated reliability diagram, and OOF Adaptive ECE reductions](results/lab240/03_posthoc_recalibration.png)

**Concrete single-question trace (`t4_08`: `69 × 77 = 5313`, Qwen answers `5153` — wrong):**
- **Raw `token_geom_prob`:** claims **`75.5%` confidence** (in a bin where Qwen is only right **33.3%** of the time).
- **After `lm_head` temperature scaling ($T^*_{\text{lm}} = 1.54$):** softening the 151,936-word vocabulary softmax cools that score down to **`53.2%`**.
- **After held-out Platt scaling (`a = 1.17, b = -1.72`):** pulls the probability down to **`34.7%`**—matching Qwen's true ~31%–33% accuracy on 4-digit multiplications without changing a single neural weight!

**What this means.** With ~200 labeled validation examples from the target distribution, a 2-parameter monotonic Platt transform turns noisy LLM confidence scores into honest probabilities (`~2.5%–4.2%` Adaptive ECE) without touching a single model weight.

---

## 4. When post-hoc calibration breaks: out-of-domain difficulty shift

**What I tested.** Cross-validation assumes your deployment traffic has the same difficulty mix as your calibration set. To test what happens when difficulty shifts, I fit every recalibrator on **Easy + Medium** (`n = 96`, **96.88%** accuracy) and tested on **Hard + Math + Trap** (`n = 144`, **57.64%** accuracy)—and then reversed the direction ([domain_shift.csv](results/lab240/domain_shift.csv)).

**What happened.** Intercept-fitting calibrators (`platt` and `isotonic`) **failed under difficulty shift—often making ECE worse than doing nothing**:
- **Trained on Easy/Med (`96.9%` acc) $\to$ Tested on Hard/Trap (`57.6%` acc):** Because almost every training answer was right, Platt and Isotonic learned an optimistic upward mapping, pushing `token_geom_prob` test ECE *up* from **`0.2565` (raw) $\to$ `0.3303` (Platt) / `0.3290` (Isotonic)** and `token_min_prob` test ECE from **`0.1173` (raw) $\to$ `0.3252` (Platt) / `0.3432` (Isotonic)**! By contrast, 1-parameter `scalar_temp` stayed near raw (`0.1251` on `token_min_prob`) and *improved* `sample_weighted` (`0.2216 → 0.1832`).
- **Trained on Hard/Trap (`57.6%` acc) $\to$ Tested on Easy/Med (`96.9%` acc):** Platt and Isotonic baked in the hard-set failure rate and became severely **underconfident** on easy prompts (`verbalized_conf` ECE jumped from **`0.0266` raw $\to$ `0.3154` Platt**, predicting ~`65%` confidence on `96.9%`-accurate questions; `token_geom_prob` ECE rose from **`0.0236` raw $\to$ `0.1283` Platt**).
- **The quiet winner across shifts:** Uncalibrated **`token_min_prob`** maintained **`0.1173` ECE** on Hard/Trap and **`0.0635` ECE** on Easy/Med with zero fitted parameters.

![Out-of-domain calibration error under Easy/Med to Hard/Trap difficulty shifts](results/lab240/04_difficulty_shift.png)

**Easy-to-picture example (the elementary-quiz vs. olympiad-exam trap):**
- Imagine calibrating a student's confidence on an **easy capitals quiz where they score `96.9%` (`93/96`)**: even when they feel *"75% sure"*, they almost always get the answer right—so Platt learns to **boost** `"75%"` up to `"90%+"`!
- Now hand that exact calibrator a **hard multiplication & trick-question exam (`57.6%` accuracy)**: it takes Qwen's already-overconfident `83.3%` average `token_geom_prob` and **boosts it even higher to `90.7%`**, making calibration *worse* than doing nothing (`0.2565 → 0.3303` ECE)!
- Reverse it (calibrate on the hard exam, deploy on the easy quiz), and Platt becomes paranoid—downgrading `96.9%`-accurate easy capitals down to `65%–84%` confidence!

**What this means.** Platt scaling and Isotonic regression quietly absorb the **base-rate prior of your calibration split**. If production traffic shifts from easy lookups to multi-step math or adversarial traps, a 2-parameter calibrator fit on easy benchmarks will output dangerously inflated probabilities; intrinsic white-box `token_min_prob` and 1-parameter temperature scaling degrade far more gracefully.

---

## 5. Calibration vs. discrimination: why honest probabilities still need good features

**What I tested.** Finally, I plotted held-out **Adaptive ECE** (horizontal axis: probability honesty) against **AUROC** (vertical axis: error discrimination) before and after OOF Platt recalibration for all six estimators alongside `base_rate_control`.

**What happened.** Every Platt arrow moves **horizontally left** into the well-calibrated `0.025–0.042` Adaptive ECE zone while staying flat vertically on AUROC:
- `verbalized_conf` becomes well-calibrated (`0.1969 → 0.0423` Adaptive ECE), yet remains stuck at **`0.6930` AUROC** (and **`0.1574` Brier**)—because mapping every `"100%"` claim to `"82.8%"` makes the average honest without telling you *which* `"100%"` claim is one of the 33 hallucinations!
- `sample_consistency` and `sample_weighted` ($K = 5$) land at **`0.0307–0.0371` Adaptive ECE** and **`~0.805–0.807` AUROC** (`0.1168–0.1178` Brier).
- White-box answer-localized token scores (`token_min_prob` and `token_geom_prob`) land in the upper-left corner: **`0.0252–0.0277` Adaptive ECE**, **`0.9039–0.9046` AUROC**, and **`0.1097–0.1110` Brier**.
- Meanwhile, `base_rate_control` sits in the bottom-left corner (**`0.0083` Adaptive ECE**, **`0.4915` AUROC**)—perfectly honest on average, zero ability to spot a mistake.

![Held-out Adaptive ECE versus AUROC before and after Platt recalibration](results/lab240/05_calibration_vs_discrimination.png)

**Concrete example (relabeling 189 identical `"100%"` stickers):**
On **189 of the 240 prompts**, Qwen's verbalized confidence outputs the exact string **`"100"`**—and **156 of those 189 answers are right (`82.5%`)** while **33 are wrong**. Isotonic/Platt recalibration simply crosses out `"100%"` on all 189 stickers and writes **`"~83%–84%"`** instead. Now the sticker is *completely honest on average* (`Adaptive ECE = 0.033–0.042`), **but all 189 answers still wear the exact same sticker**—so you still cannot tell `Paris` (`t1_01`, right) apart from `6204` (`t4_10`, wrong)! By contrast, calibrated `token_min_prob` gives `Paris` **`99.6%`** and `2713` (`t4_11`, wrong) **`11.4%`**—honest *and* sharp (`0.9046` AUROC).

**What this means.** Any strictly monotonic 1D recalibrator preserves rank order within a fold (and across folds changes AUROC slightly downward due to fold-to-fold parameter variance). **Post-hoc calibration can make any score tell the truth about its own average reliability, but only strong white-box or semantic signals give sharp, actionable per-question probabilities.**

---

## Overall conclusions

1. **Answer to the lab's core question:** Out of the box, an `80%` score from `Qwen2.5-1.5B-Instruct` does **not** mean `80%` accuracy—for `token_geom_prob`, $K = 5$ `sample_consistency`, and `verbalized_conf`, `[0.70, 0.90)` confidence corresponds to just **`33%–65%` real accuracy**. The sole raw exception is weakest-link **`token_min_prob`** (`0.0500` ECE, `80.95%` accuracy in `[0.80, 0.90)`).
2. **RLHF/instruction tuning over-sharpens `lm_head` logits ($T^*_{\text{lm}} = 1.54 > 1.0$), and multi-token aggregation compounds the bias.** Softening the 151,936-token vocabulary softmax fixes half of `token_geom_prob`'s miscalibration; 2-parameter Platt scaling removes the remaining multi-token offset (`0.0277` Adaptive ECE).
3. **Never report ECE without AUROC or Brier decomposition—and watch for difficulty shift.** A constant prior (`0.00` ECE, `0.50` AUROC) and recalibrated verbalized confidence (`0.035` ECE, `0.69` AUROC) both pass an ECE check while failing to catch errors, and Platt/Isotonic calibrators fit on easy data break when deployed on hard tasks.
4. **Why Lab 05 comes next:** Now that we know *both* how to extract strong uncertainty signals (Labs 01–03) and how to turn them into calibrated probabilities (Lab 04), **Lab 05 (Hallucination & Error Detection)** can combine hidden-state probes, answer-span logprobs/entropies, and calibrated multi-feature classifiers to decide **when the model should abstain** along risk–coverage curves.

---

## Reproduce and explore

From the repository root in PowerShell, reuse the shared `.venv` to run the 240-question calibration suite (incremental checkpoints save automatically to `results/lab240/calibration.pt` after each stage and batch) and unit tests:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
cd 04-calibration-experiment
..\.venv\Scripts\python -m src.lab --output results/lab240
..\.venv\Scripts\python -m pytest -q
```

Once `calibration.pt` is cached locally (gitignored via `.gitignore`), pass `--cache results/lab240/calibration.pt` to re-run cross-validation, CSV exports, and all five figures in ~2 seconds without reloading Qwen. Set `$env:RUN_MODEL_TESTS="1"` to include the live Qwen extractor test in `pytest`. [Notebook](notebooks/honest_probabilities.ipynb) · [Metrics & Brier decomposition](src/metrics.py) · [Post-hoc recalibrators](src/recalibrate.py) · [Qwen extractor](src/extract.py) · [Saved results](results/lab240).

## Limitations

- **Single model scale (`1.5B`) and short-answer QA.** Larger frontier models (`7B–70B+`) exhibit different verbalized calibration curves and stronger arithmetic accuracy, though RLHF logit sharpening ($T^* > 1$) commonly persists across instruction-tuned sizes.
- **$K = 5$ sampling resolution.** With $K = 5$ stochastic draws (chosen after Lab 03 showed $>90\%$ of AUROC gain arrives by $K = 5$), unweighted vote share takes only six discrete levels (`0.0` to `1.0`), placing 71% of prompts in the `1.0` bucket.
- **Univariate vs. multivariate calibration.** Each post-hoc calibrator here transforms one scalar score at a time. Combining *multiple* orthogonal signals (e.g., `token_min_prob` + `answer_max_entropy` + prompt surprisal + hidden-state probes) improves both discrimination *and* calibration simultaneously—which is the direct focus of Lab 05.

## Where to expand

1. **Multi-feature hallucination detection and selective abstention (Lab 05).** Combine calibrated white-box token features, hidden-state linear probes (Lab 01), and semantic disagreement (Lab 03) to optimize selective accuracy at target coverage levels (`80%`, `90%` answered).
2. **Covariate-aware recalibration under domain shift.** Condition temperature scaling on prompt-only difficulty proxies (such as prompt token entropy or hidden-state norm) so post-hoc scaling adapts automatically between easy lookups and hard reasoning without needing domain labels.
