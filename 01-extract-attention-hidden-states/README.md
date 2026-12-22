# Inside Qwen

Read “The cat chased the mouse” and “The user moved the mouse.” Both sentences end with the same word. Can we see the difference between the animal and the computer device inside Qwen? Across 612 prompts, a classifier reading the final representation of the target word recovered its intended meaning **607 times (99.18%)**. Reading the initial embedding gave **50%**, the chance level for two equally common meanings.

> **Learning Objectives (Lab 01)**
> 1. Extract full causal attention tensors (`28 × 12 × T × T`) and residual-stream hidden states (`29 × T × 1536`) from a frozen open-weight transformer.
> 2. Quantify positional specialization (previous-token heads, self-attention heads, and first-token attention sinks) and normalized attention entropy across layers.
> 3. Train cross-validated linear probes across Depth `0` (static embedding baseline) through Depth `28` to measure where contextual word meaning becomes linearly separable—and distinguish observational correlation from causal intervention.

## What the model saw and what I measured

The dataset contains 306 pairs covering 18 ambiguous English words. Each pair supplies one prompt per meaning, puts the target at the end, and matches the two prompts in token length. There are 14 prompts each for *bank* and *bat*, 12 each for *mouse* and *crane*, and 40 per word for the other 14 words. [Read the prompts](examples.csv).

I ran the frozen Qwen2.5-1.5B-Instruct model on each prompt. Experiments 1 and 2 study **attention weights** (think of each attention head as having 100% of a spotlight budget to divide across the words it has read so far). Experiments 3 and 4 study the **hidden state**: the list of 1,536 numbers representing the current meaning of the target word as it rides an "elevator" up through the network—starting at **Depth 0** (the raw dictionary lookup before reading neighbouring words) and updating through **Depths 1 to 28** (each transformer layer adding context). Layer and head numbers below start at one.

## 1. Do attention heads favor particular positions?

**Question and method.** When processing *mouse* in “The cat chased the mouse,” a head could attend to *The* (first token), *the* (previous token), or *mouse* (current token). I measured these three weights at every eligible query position in each prompt, averaged within each prompt, then averaged the 612 prompts equally. I skipped the first query because it has only one possible destination. There are 336 heads to compare: 12 in each of 28 layers.

**Results.** A different head led each positional measure. Read the percentages as average shares of attention weight. For the second token, the first and previous positions coincide, so the measures can overlap. [All head measurements](results/lab612/heads.csv).

| Position | Head with highest average | Attention weight |
|---|---|---:|
| First token | Layer 15, head 6 | 99.99% |
| Previous token | Layer 1, head 9 | 81.34% |
| Current token | Layer 16, head 8 | 99.91% |

![Average attention to first, previous and current positions by layer and head](results/lab612/01_specialization.png)

**Easy-to-picture example.** Walk through `"The cat chased the mouse"` when Qwen reaches the final word `"mouse"`:
- **Layer 1, Head 9 ("previous-word reader"):** puts **81.34%** of its spotlight one step back on `"the"`, wiring adjacent words together early in the network.
- **Layer 16, Head 8 ("self-mirror"):** keeps **99.91%** of its spotlight right on `"mouse"` itself.
- **Layer 15, Head 6 ("attention sink / parking spot"):** dumps **99.99%** of its spotlight onto the very first word `"The"`. Why? Because attention weights *must* add up to 100%, transformers often use token 1 as a neutral "no-op parking spot" whenever a head has nothing specific to copy!

**Inference.** Head 9 in layer 1 usually gives substantial weight to the token immediately before the query. Head 6 in layer 15 shows a much stronger preference for the start of the prompt. These observations describe positional behavior across this dataset. Determining whether either head helps resolve *mouse* requires measuring what happens to the model's prediction when the head is altered.

## 2. How concentrated is a head's attention?

**Question and method.** Two heads can give the previous token the same weight yet distribute the rest very differently. Entropy measures how spread out the entire distribution is. For a query with four available positions, putting all the weight on one gives zero bits of entropy, while distributing it equally gives two bits. We divide by the maximum possible entropy for each query before averaging. On this normalized scale, zero means completely concentrated and one means uniform.

**Results.** Layer 1, head 4 had the lowest average normalized entropy (**0.00045**) and assigned **99.52%** of its weight to the current token. Layer 15, head 6 was nearly as concentrated (**0.00061**), but its preferred destination was the first token. At the other extreme, layer 2, head 7 had the highest normalized entropy (**0.91572**). [Entropy and positional weights](results/lab612/heads.csv).

![Normalized attention entropy for all 336 heads](results/lab612/02_entropy.png)

**Easy-to-picture example (laser pointer vs. floodlight).** Suppose Qwen is reading the fourth word `"the"` in `"The cat chased the"`, so 4 positions are visible:
- **Laser pointer (`0.0` normalized entropy):** **Layer 1, Head 4** (`0.00045` entropy) and **Layer 15, Head 6** (`0.00061` entropy) both focus ~99.5%–99.99% of their beam on a single word—yet one points at the *current word* (`"the"`) while the other points at the *first word* (`"The"`).
- **Floodlight (`~1.0` normalized entropy):** **Layer 2, Head 7** (`0.91572` entropy) spreads its spotlight nearly evenly (~25% each) across `"The"`, `"cat"`, `"chased"`, and `"the"`, blending broad sentence context together.

**Inference.** Entropy tells us how narrowly a head attends. The positional measurements tell us where that attention goes. Reading the two together reveals that two almost equally focused heads can follow entirely different positions. A ranking by entropy alone gives no measurement of either head's effect on the output.

## 3. Do contexts with the same meaning produce similar hidden states?

**Question and method.** Consider all occurrences of *bank*. At each depth we compare their target vectors using cosine similarity, which measures how closely two vectors point in the same direction. We average comparisons within a meaning and across meanings, using prompts from different dataset pairs in both cases. Subtracting the across-meaning average from the within-meaning average gives the **cosine gap**. A positive gap means prompts sharing a label are closer on average.

**Results.** At depth 0, every occurrence of *bank* starts with the same target embedding. Both similarities are 1 and the gap is zero. Context changes the two averages by different amounts. [All 522 word-depth measurements](results/lab612/senses.csv).

| Word and depth | Within meaning | Across meanings | Gap |
|---|---:|---:|---:|
| bank · embedding | 1.0000 | 1.0000 | 0.0000 |
| bank · 7 | 0.8496 | 0.7302 | 0.1194 |
| bank · 14 | 0.7775 | 0.6439 | 0.1336 |
| bank · 28 | 0.9144 | 0.8851 | 0.0293 |
| date · 28 | 0.8995 | 0.7767 | 0.1229 |

![Same-meaning minus across-meaning cosine similarity across depth](results/lab612/03_senses.png)

**Easy-to-picture example.** Take three sentences from [examples.csv](examples.csv): (A) *“The fisherman approached the bank”*, (B) *“The river flooded the bank”*, and (C) *“The wealthy customer approached the bank”*.
- At **Depth 0** (raw token lookup), `"bank"` has the **exact same 1,536 numbers** in all three sentences (`similarity = 1.0000`, `gap = 0.0000`).
- By **Depth 14**, attention has pulled words like *fisherman*/*river* vs. *wealthy customer* into `"bank"`, so the two river sentences point closer together (**0.7775**) than river vs. finance (**0.6439**, `gap = +0.1336`).
- By **Depth 28**, both meanings become high-similarity again (**0.9144** vs. **0.8851**, `gap = +0.0293`) because at the very end of the sentence, *both* kinds of `"bank"` are nouns preparing to predict similar next tokens (like a period `.` or preposition)!

**Inference.** For *bank*, the two groups are farther apart by this measure at depth 14 than at depth 28. At the final depth, even different-meaning examples point in similar directions, which narrows the gap. All 18 words retain a positive final gap, with *date* largest and *bank* smallest. This is an average over prompt comparisons. Individual examples can overlap, and the largest gap need not identify the layer at which the model resolves a meaning.

## 4. Can a classifier recover the intended meaning on a held-out pair?

**Question and method.** A positive average gap still leaves open whether individual examples can be classified. For each word and depth, we fit a logistic regression (a linear probe) on unit-length hidden vectors. One complete pair is held out at a time. For *bank*, this means training on 12 prompts, predicting the remaining two, then repeating until all 14 have a held-out prediction. Only the probe learns from the sense labels.

**Results.** The mean accuracy across words was **50.00%** at depth 0, **92.82%** at depth 1, **99.46%** at depth 14 and **98.79%** at depth 28. At the final depth the five errors break down as follows. [Per-word accuracy at each depth](results/lab612/senses.csv).

| Word group | Correct / total | Accuracy |
|---|---:|---:|
| bank | 12 / 14 | 85.71% |
| seal, bass, file | 39 / 40 each | 97.50% each |
| Remaining 14 words | 478 / 478 | 100% |
| All prompts | 607 / 612 | 99.18% |

![Linear probe accuracy by word and representation depth](results/lab612/04_probe.png)

**Easy-to-picture example.** Imagine holding out one fresh pair for *bark*—*“The trunk has rough bark”* (tree) and *“The dog lost its bark”* (sound)—and asking a simple linear boundary trained on the other 38 *bark* sentences to tell which `"bark"` vector is which:
- At **Depth 0**, both `"bark"` vectors are identical, forcing a **50.00%** coin flip.
- After just **1 transformer layer (`Depth 1`)**, the linear boundary already gets **92.82%** right across all 18 words!
- By **Depths 14–28**, it gets **40/40 (100%)** right on *bark*—and **100%** across 14 of the 18 ambiguous words (**607 / 612 = 99.18%** overall), proving that Qwen cleanly separates meanings linearly in its hidden vectors even when raw cosine averages look close at Depth 28.

**Inference.** A simple classifier can already read substantial sense information after the first layer. The final **99.18%** weights each prompt equally. The **98.79%** figure weights each word equally, giving *bank* more influence because it has only 14 prompts. These scores describe a supervised classifier given Qwen's internal vectors. Measuring Qwen's own ability to select a sense would require an additional prediction task.

## Reproduce and explore

From the repository root in PowerShell, install the dependencies and run the four experiments. The default model is the public Qwen checkpoint. To use a local copy, append `--model "path/to/checkpoint"` to the experiment command.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m src.lab --output results/lab612
.\.venv\Scripts\python -m pytest -q
```

The tables and figures above report the saved CLI run. The notebook also explores the cached tensors directly. Its exploratory cosine calculation includes within-pair comparisons, and its probe refit uses raw vectors and default regularization. Those choices yield different curves from the CLI calculations. Use the CSVs to reproduce the numbers quoted here. [Notebook](notebooks/inside_qwen.ipynb) · [Experiment code](src/lab.py) · [Saved results](results/lab612).

## Limitations

- **Wording can reveal the label.** Words such as *wireless* and *clicked* are strong clues for the device sense of *mouse*. Holding out a pair tests fresh sentences, but similar clues and sentence structures can still appear in training. The scores apply to this hand-written dataset.
- **Coverage and uncertainty vary by word.** A single error changes *bank* accuracy by 7.14 percentage points and *date* accuracy by 2.5 points. The study covers two labeled meanings per word, one English dataset and one checkpoint. Each word has its own classifier.
- **The cache preserves averages.** It stores five attention summaries per head and prompt. Recovering which particular source token received weight for a particular query requires extracting full attention matrices again. The averages and probes measure associations. The study did not intervene on a head or test generated answers.

## Where to expand

1. **Test generalization first.** Use an independently written test set with unfamiliar templates and indirect clues. Compare the probe with a classifier trained only on surrounding words. This would show how much of the task a simple vocabulary baseline can solve.
2. **Measure robustness across words and models.** Balance prompt counts, report uncertainty over words and pairs, and run the same evaluation on a second checkpoint. Fix the evaluation procedure before choosing a depth from the observed curves.
3. **Connect the attention results to behavior.** Give Qwen a choice between two sense-specific continuations. Suppress a candidate head such as layer 1, head 9, and compare the change in continuation scores against matched control heads. This tests whether a measured positional preference affects a particular prediction.

