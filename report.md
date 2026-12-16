---
title: Homework 4 -- Grade-5 Ukrainian Math with Gemma-3-4B and MamayLM-4B
author: Василь Сольчаник
course: Artificial Intelligence · UCU 2026
date: 2026-12-16
---

**Hugging Face Model:** [PapaJonas/ucu-hw4-gemma3-4b-all29-math-lora](https://huggingface.co/PapaJonas/ucu-hw4-gemma3-4b-all29-math-lora)

## 1. Task and validation setup

The task is to solve 3,561 grade-5 Ukrainian math word problems (`test.csv`) covering arithmetic, decimals, fractions, divisibility, rounding, percentages, units, and geometry. Predictions are evaluated by exact match accuracy in canonical format: integers without separators (`1220`), decimals with a dot and no trailing zeros (`17.7`), and reduced fractions (`9/10`).

To keep all experiments comparable and free of test leakage, `train.csv` (1,526 rows) was split once in `01_baseline_prompting.ipynb` into `train_split.csv` (1,220 rows, 80%) and a fixed `val_split.csv` (306 rows, 20%) via `train_test_split(random_state=42)` stratified by answer type (integer, decimal, fraction). Every later notebook reuses this exact split, and notebook `03` enforces zero overlap with an explicit `assert`. The answer normalizer was verified on all 1,526 rows of `train.csv`, passing 100% of ground-truth answers unchanged. All runs were executed on Kaggle `2×T4` / `1×T4` GPUs and Google Colab T4.

## 2. Prompting and inference

I evaluated both allowed base models (`google/gemma-3-4b-it` and `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`) on `val_split.csv` with greedy decoding across four prompting strategies (**Table A1**):

* **Zero-shot:** Direct prompt requesting only `Відповідь: <число>` (max 24 new tokens).
* **Chain-of-Thought (CoT):** Ukrainian step-by-step prompt (*«міркуй крок за кроком»*, max 512 tokens).
* **Few-shot:** 5 in-context examples of the same `skill` from `train_split.csv` (problem statement and final answer only, without intermediate steps).
* **Tool use (Python):** The model writes a `python` block assigning the answer to `ans`, executed in a restricted sandbox (`math`, `fractions.Fraction`, limited builtins, 1.5s timeout); if execution fails, the parser falls back to the `Відповідь:` line.

While the organizers' test reference ranked `MamayLM-4B` above `Gemma-3-4B-it` on CoT (84.3% vs 81.1%), on my validation split `Gemma-3-4B-it` scored higher (82.0% vs 79.7%). With Python tool use, `Gemma-3-4B-it` reached **88.2%**, whereas `MamayLM-4B` dropped to 69.6% because it rarely produced valid executable code (1.6% successful execution rate vs 11.1% for Gemma). Note that these execution rates reflect successful sandbox runs rather than how often the model attempted to write code.

### Error analysis

For `Gemma-3-4B-it + tool use`, accuracy is lowest on rounding (`N-ROUND`: 33.3%), mixed fractions (`F-MIXED`: 50.0%), unit conversions (`U-MASS`: 50.0%, `U-TIME`: 77.8%), multi-digit multiplication (`N-MUL-MULTI`: 64.3%), percentages (`P-PCT`: 75.0%), and fraction reduction (`F-REDUCE`: 75.0%) (**Table A2**). Inspecting `weak_skills_errors.csv` revealed that the model actually wrote `python` blocks in **all 36 validation errors**, but the sandbox crashed in 35 of them (`NameError` 24 times because `print` was blocked, `IndentationError` 9 times when code blocks were indented inside lists, and `ImportError` 2 times on `from fractions import ...`). Whenever the sandbox failed, the parser silently fell back to the model's text answer.

Two distinct error patterns stood out in those 36 cases:

* **Correct code, wrong mental arithmetic in fallback (`N-MUL-MULTI`, 5/5 errors):** In problem `491bb1` ($272 \times 73$), the model's Python snippet computed the exact `19856`, but after the sandbox threw `NameError` on `print`, the fallback parser read the model's manual text answer `19312`. Similarly, in `275e1a` ($57 \times 14$), code gave `798` while the text fallback said `868`.
* **Reasoning and domain errors (21 cases):** In `F-MIXED`, the model wrote fractional parts as decimals (`7.56` instead of `4/9`); in `U-MASS`, it used $1\text{ т} = 100\text{ ц}$ instead of $10$, yielding `401` instead of `41`; in `N-DIVREM`, it used `/` instead of `//` (`5.333` instead of `5`); and in `P-PCT`, it multiplied $148 \times 10$ instead of $148 \times 5$. Only 4 of 36 errors matched `typical_errors` (`N-ROUND` truncation 3 times and `N-DIVTEST` divisibility-by-3 rule once).

Re-running the saved `weak_skills_errors.csv` outputs with a patched sandbox (`print` and `fractions` allowed plus `textwrap.dedent`) recovers 15 of the 36 errors, raising the upper bound on validation accuracy from 88.2% to **93.1%** (285/306). Because this sandbox bug was discovered after inspecting validation errors, I report 88.2% as the original notebook `02` result and verify the patched sandbox separately in notebook `05`.

## 3. Fine-tuning and synthetic data

To improve weak skills and reinforce tool-use formatting, I distilled verified trajectories from `Qwen/Qwen3-4B` (thinking disabled, greedy decoding, 480 tokens, using the same `TOOL_PROMPT`). Teacher solutions were kept only when both the executed Python code and the `Відповідь:` line matched the ground-truth answer. In addition, I generated 1,200 synthetic problems targeting the 9 weakest skills (`N-ROUND`, `F-MIXED`, `U-MASS`, `N-MUL-MULTI`, `P-PCT`, `F-REDUCE`, `U-TIME`, `N-DIVREM`, `N-DIVTEST`), extracting templates and numerical ranges strictly from `train.csv` and verifying answers by executing Python code. The first version of the synthetic generator produced problem structures inconsistent with `train.csv` (especially in `F-MIXED`) and had to be rewritten.

Using this dataset (3,947 training rows total, checked for zero overlap with `val_split.csv`), I fine-tuned `google/gemma-3-4b-it` with LoRA (`r=32`, `alpha=64`, dropout=0.05, targeting all attention and MLP projections `q/k/v/o/gate/up/down`) for 3 epochs (65 minutes on 1 GPU, final train loss `0.078`). The adapter is published on Hugging Face at [PapaJonas/ucu-hw4-gemma3-4b-all29-math-lora](https://huggingface.co/PapaJonas/ucu-hw4-gemma3-4b-all29-math-lora) and evaluated against the base model on `val_split.csv` in `05_eval_lora_val.ipynb` (**Table A3**).

## 4. Failed attempts and what I learned

* **Few-shot prompt collapse:** Adding 5 problem-answer examples without step-by-step solutions dropped validation accuracy to 2.9% on `Gemma-3-4B-it` and 36.3% on `MamayLM-4B` (vs 82.0% and 79.7% with CoT). Without reasoning chains, the model continued generating new `Задача: ... Відповідь: ...` pairs following the few-shot pattern, causing the parser to extract the final hallucinated answer instead of the target one.
* **MamayLM with tool prompt:** `MamayLM-4B` rarely produced valid Python blocks (1.6% execution rate), so switching from Ukrainian CoT to the structured code-generation prompt degraded its accuracy by 10.1 percentage points (79.7% to 69.6%).
* **`float16` overflow on T4:** Running Gemma-3 in standard `fp16` on T4 GPUs caused numerical overflow and empty generations (e.g., an early `val_predictions.csv` run produced 306 blank outputs, 0% accuracy). Switching to 4-bit NF4 with `compute_dtype=float32` for 4B (and `bfloat16` on Colab for 12B) fixed the issue.
* **Spending GPU budget on out-of-rules 12B experiments:** I built a two-pass PoT pipeline with `google/gemma-3-12b-it` (greedy pass 1 + `temp=0.35` fallback pass 2 + voting, reaching 91.0% code-verified answers on `test.csv`, **Table A5**) and trained a separate 12B LoRA checkpoint (`r=32`, `alpha=64`, 2 epochs, batch size 2, train loss `2.87 -> 0.08`). Since 12B models are not allowed for competition submissions and were not evaluated on `val_split.csv`, these runs consumed GPU time that should have gone to 4B fine-tuning and sandbox debugging. Frequent session disconnects on Colab and Kaggle also required building atomic JSON caching with resume support.

## 5. Final model, submissions and how to run

The best compliant pipeline is **`google/gemma-3-4b-it` + Python tool use** (88.2% on `val_split.csv` with the original sandbox, and evaluated alongside the fine-tuned LoRA adapter in `05_eval_lora_val.ipynb`). The compliant test submissions generated from the 4B notebooks are `submissions/submission_test_mamay_cot.csv` (`MamayLM-4B` CoT) and `submissions/sub_02_tool_use_gemma.csv` (`Gemma-3-4B-it` tool use) (**Table A4**).

### How to run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the notebooks sequentially on Kaggle (GPU T4, with `HF_TOKEN` set in secrets), where each stage consumes the outputs of the previous one:

```text
notebooks/01_baseline_prompting.ipynb    # creates train_split/val_split; zero-shot, CoT, few-shot for both models
notebooks/02_tool_use_and_errors.ipynb   # Python tool use for both models, per-skill errors, test submission
notebooks/03_distillation_synthetic.ipynb # Qwen3-4B teacher solutions + synthetic data -> sft_teacher_plus_synth.jsonl
notebooks/04_lora_sft.ipynb              # fine-tunes 4B LoRA adapter and pushes to Hugging Face
notebooks/05_eval_lora_val.ipynb         # evaluates LoRA and patched sandbox on the same val_split.csv
notebooks/experiments/x1_gemma3_12b_pot_OUT_OF_RULES.ipynb  # 12B experiment, not allowed for submissions
```

## Appendix

### Table A1. Prompting strategies on `val_split.csv` (306 problems)

| Model | Zero-shot | CoT | Few-shot (5, same skill) | Tool use (Python) |
| :--- | :---: | :---: | :---: | :---: |
| `google/gemma-3-4b-it` | 60.1% | 82.0% | 2.9% | **88.2%** (tool executed in 11.1%) |
| `MamayLM-Gemma-3-4B-IT-v1.0` | 67.3% | 79.7% | 36.3% | 69.6% (tool executed in 1.6%) |

Source: outputs of `01_baseline_prompting.ipynb` and `02_tool_use_and_errors.ipynb`. Greedy decoding everywhere.

### Table A2. Weakest skills, `google/gemma-3-4b-it` + tool use (`val_split.csv`)

| Skill | N | Accuracy | Tool execution rate |
| :--- | :---: | :---: | :---: |
| `N-ROUND` | 9 | 33.3% | 11.1% |
| `F-MIXED` | 8 | 50.0% | 0.0% |
| `U-MASS` | 8 | 50.0% | 0.0% |
| `N-MUL-MULTI` | 14 | 64.3% | 0.0% |
| `P-PCT` | 8 | 75.0% | 0.0% |
| `F-REDUCE` | 8 | 75.0% | 0.0% |
| `U-TIME` | 9 | 77.8% | 0.0% |
| `N-DIVREM` | 14 | 78.6% | 28.6% |
| `N-DIVTEST` | 11 | 81.8% | 45.5% |
| `WORD-2` | 19 | 89.5% | 15.8% |

### Table A3. Fine-tuning and sandbox fix on `val_split.csv`

| Model / Variant | Val accuracy | Tool execution rate |
| :--- | :---: | :---: |
| `gemma-3-4b-it` + tool use (original sandbox, notebook `02`) | 88.2% | 11.1% |
| `gemma-3-4b-it` + tool use (patched sandbox upper bound on `weak_skills_errors.csv`) | 93.1% | — |
| `gemma-3-4b-it` + LoRA (`ucu-hw4-gemma3-4b-all29-math-lora`) + tool use | evaluated in `05_eval_lora_val.ipynb` | — |

LoRA setup (from `train_meta.json` and `adapter_config.json` on Hugging Face): 3,947 training rows, 3 epochs, `r=32`, `alpha=64`, `dropout=0.05`, target modules `q/k/v/o/gate/up/down`, final train loss `0.078`, 65 min on one GPU.

### Table A4. Submissions

| File | Model | Notebook | Val acc. |
| :--- | :--- | :---: | :---: |
| `submissions/submission_test_mamay_cot.csv` | `MamayLM-4B`, CoT | `01` | 79.7% |
| `submissions/sub_02_tool_use_gemma.csv` | `Gemma-3-4B`, tool use | `02` | 88.2% |
| `submissions/out_of_rules_gemma3_12b/*.csv` | `Gemma-3-12B` (**not allowed**) | `x1` | not measured |

### Table A5. `Gemma-3-12B` experiment (outside the rules, for reference only)

| Source of the final answer | Problems |
| :--- | :---: |
| Pass 1 (greedy, Python verified) | 3,196 |
| Hard pass 2 (temperature 0.35) | 112 |
| Weak (no valid Python result) | 253 |
| Answers verified by executing code | 91.0% |