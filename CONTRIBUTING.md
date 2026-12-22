# Contributing & Community Guidelines

Thank you for your interest in **LLM Internals & Uncertainty Labs**! We welcome contributions from instructors, students, independent learners, and researchers adopting or extending these modules.

---

## 1. Seeking Support (Learners & Instructors)

If you are working through the labs on your own or preparing to teach with them and run into setup questions, conceptual confusion, or hardware limits:

1. Check the root [`README.md`](README.md) **Quickstart & Instructor Adoption Guide** and the individual lab `README.md` files (`01-*` through `05-*`).
2. Open a [GitHub Issue](https://github.com/Sarthak-005/llm-internals-lab/issues/new) labeled **`question`** or **`teaching-adoption`** describing:
   - Which lab (`01`–`05`) or notebook you are running,
   - Your environment (OS, Python version, CPU vs. Colab GPU), and
   - What output or concept was unclear.

---

## 2. Reporting Bugs or Reproducibility Issues

If a command, unit test, figure, or notebook cell fails or behaves unexpectedly:

1. Search existing [GitHub Issues](https://github.com/Sarthak-005/llm-internals-lab/issues) to see if the problem is already tracked.
2. Open a new issue including:
   - Exact command or notebook cell executed,
   - Full traceback or unexpected metric output,
   - Output of `python --version` and `python -c "import torch, transformers, sklearn; print(torch.__version__, transformers.__version__, sklearn.__version__)"`.

---

## 3. Contributing Improvements, Exercises, or New Models

Valuable contributions include:
- Clarifying plain-English explanations, equations, or figure captions,
- Adding new end-of-notebook student exercises or instructor discussion prompts,
- Replicating the five-lab suite on additional open-weight models via `--model` (e.g., `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`, `meta-llama/Llama-3.2-1B-Instruct`),
- Fixing cross-platform, dependency, or numerical edge cases.

### Pull Request Workflow

1. **Fork & clone** the repository and create a feature branch:
   ```bash
   git checkout -b feat/short-description
   ```
2. **Install dependencies** in a clean virtual environment:
   ```bash
   python -m venv .venv
   # Linux / macOS:
   source .venv/bin/activate
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```
3. **Run the offline unit-test suites** across all five labs before submitting (runs in ~2 minutes on CPU without downloading model weights):
   ```bash
   for lab in 01-extract-attention-hidden-states 02-token-entropy-and-logprobs 03-multi-answer-confidence 04-calibration-experiment 05-confidence-error-prediction; do
     (cd "$lab" && python -m pytest -q)
   done
   ```
   *(Optional: set `RUN_MODEL_TESTS=1` on a machine with `Qwen/Qwen2.5-1.5B-Instruct` cached to run the live end-to-end forward-pass integration tests as well.)*
4. **Follow methodological guardrails:**
   - Always keep negative controls intact (e.g., Depth-0 embeddings, shuffled labels, length baselines, and constant base-rate calibration controls).
   - Never leak gold answers into label-free clustering or unsupervised risk features.
5. **Open a Pull Request** describing what changed and why it helps learners or instructors. By contributing, you agree that code contributions are licensed under [MIT](LICENSE) and educational prose/figures under [CC-BY-4.0](LICENSE-CONTENT).

---

## 4. Code of Conduct

All participants in issues, pull requests, and reviews are expected to uphold our [Code of Conduct](CODE_OF_CONDUCT.md).
