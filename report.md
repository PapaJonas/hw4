---
title: Homework 4 -- Grade-5 Ukrainian Math with Gemma-3-4B and MamayLM-4B
author: Василь Сольчаник
course: Artificial Intelligence · UCU 2026
date: 2026-12-16
---

<!--
ЯК ЗАПОВНЮВАТИ (цей коментар на сайті не видно, але перед пушем його краще видалити):
• Кожен блок "✍️ TODO" заміни СВОЇМИ реченнями. Звіт за правилами курсу пишеш ти, не ШІ.
• Під кожним TODO в коментарі <!- - ФАКТИ - -> лежать цифри й факти з твоїх ноутбуків, щоб не шукати.
• Ліміт: 1–2 сторінки ТЕКСТУ (розділи 1–6). Таблиці в Appendix не рахуються.
• Таблиці в Appendix уже заповнені цифрами з виводів ноутбуків. Перевір їх. Місця з [ ] заповни сам.
-->

## 1. Task and validation setup

> ✍️ TODO (2–3 речення): яка задача, яка метрика, як зробив валідаційний спліт і чому всі порівняння лише на ньому.

<!-- ФАКТИ:
- train.csv = 1526 задач; test.csv = 3561; метрика — exact match у канонічному форматі (1220 / 17.7 / 9/10).
- val_split.csv = 306 задач (20%), train_split.csv = 1220; train_test_split(random_state=42), стратифікація за типом відповіді (int / decimal / fraction).
- Спліт створюється один раз у 01_baseline_prompting і далі тільки перевикористовується (у 03 є assert, що train і val не перетинаються).
- Нормалізатор відповідей перевірено на всьому train.csv: 1526/1526 відповідей проходять без змін.
-->

## 2. Prompting and inference

> ✍️ TODO (4–6 речень): які стратегії порівнював на обох моделях (zero-shot, CoT, few-shot, tool use), що найкраще, і чому, на твою думку, Gemma виграла в MamayLM саме з інструментом. Посилайся на **Table A1**.

<!-- ФАКТИ:
- zero-shot: лише "Відповідь: <число>", 24 нові токени.
- CoT: інструкція українською "міркуй крок за кроком", 512 токенів, greedy.
- few-shot: 5 прикладів того ж skill з train_split (тільки умова + відповідь, без розв'язку).
- tool use: модель пише ```python``` з змінною ans; код виконується в пісочниці (обмежені builtins, Fraction, math, таймаут 1.5 с); якщо код не дав відповіді — береться рядок "Відповідь:".
- Точність: 01 — fp32 без квантизації на 2×T4; 02 — 4-bit NF4 з compute dtype float32 (fp16 у Gemma 3 переповнюється).
- Gemma + tool = 88.2% (найкраще). "Tool used 11.1%" (MamayLM 1.6%) — це НЕ те, як часто модель писала код:
  це частка задач, де код УСПІШНО ВИКОНАВСЯ. Пісочниця ноутбука 02 мала баг (див. Error analysis).
- Референс організаторів на тесті (CoT): Gemma 81.1%, MamayLM 84.3%. У тебе на val CoT: Gemma 82.0%, MamayLM 79.7%.
-->

### Error analysis

> ✍️ TODO (3–4 речення): на яких навичках модель помиляється найбільше (Table A2) і які типові помилки ти бачив у сирих відповідях. Наведи 1–2 конкретні приклади з `weak_skills_errors.csv`.

<!-- ФАКТИ (Gemma + tool, найслабші навички на val):
- N-ROUND 33% (9 задач), F-MIXED 50%, U-MASS 50%, N-MUL-MULTI 64%, P-PCT 75%, F-REDUCE 75%.
- ГОЛОВНЕ (scripts/sandbox_bug_check.py на weak_skills_errors.csv): у ВСІХ 36 помилках модель написала ```python```.
  Пісочниця впала в 35 з 36: NameError 24 (print не дозволений), IndentationError 9 (блок коду з відступом у списку),
  ImportError 2 (from fractions import ...). Парсер мовчки брав текстову "Відповідь:".
- З виправленою пісочницею (print/import дозволені + dedent) 15 з 36 помилок стають правильними.
  Верхня межа: 285/306 = 93.1%, але точну цифру треба перерахувати на всіх 306 (ноутбук 05 робить це з raw_output).
- N-MUL-MULTI: усі 5 помилок — код правильний, а у "Відповідь:" модель переписала СВОЮ неправильну усну арифметику
  (491bb1: 272×73, код дає 19856, текст 19312; 275e1a: 57×14, код 798, текст 868).
- Решта 21 помилка — справжні помилки міркування: F-MIXED (дробова частина 7.56 замість 4/9), U-MASS (1 т = 100 ц → 401
  замість 41), N-DIVREM (/ замість //: 5.333 замість 5), P-PCT (148×10 замість 148×5).
- Лише 4 з 36 неправильних відповідей точно збігаються з typical_errors: 3× N-ROUND cut_off, 1× N-DIVTEST rule_for_three.
- Важливо: баг знайдено ПІСЛЯ перегляду помилок на val — це виправлення бага, а не тюнінг, але напиши про це прямо.
-->

## 3. Fine-tuning and synthetic data

> ✍️ TODO (4–6 речень): як зібрав SFT-дані (розв'язки вчителя + синтетика), як фільтрував, як тренував LoRA, і що вийшло на val порівняно з найкращим промптингом (Table A3). Дай посилання на модель на Hugging Face.

<!-- ФАКТИ:
- Вчитель: Qwen/Qwen3-4B без thinking, той самий TOOL_PROMPT, greedy, 480 токенів (вчителем бути дозволено, відповідати на тест — ні).
- Розв'язок вчителя приймається, лише якщо і виконаний код, і рядок "Відповідь:" збігаються з еталоном.
- Синтетика: 1200 задач для 9 найслабших навичок (N-ROUND, F-MIXED, U-MASS, N-MUL-MULTI, P-PCT, F-REDUCE, U-TIME, N-DIVREM, N-DIVTEST), шаблони взяті ТІЛЬКИ з train.csv, відповідь рахує код і перевіряється повторним виконанням.
- Захист від витоку: синтетика і розв'язки не перетинаються з умовами val (assert у ноутбуці 03).
- Перша версія генератора робила задачі не того типу, що в train (напр. F-MIXED), і її переписали — це "failed attempt".
- Адаптер: https://huggingface.co/PapaJonas/ucu-hw4-gemma3-4b-all29-math-lora (база google/gemma-3-4b-it, PEFT 0.22).
- З train_meta.json / adapter_config.json на HF: 3947 навчальних рядків, 3 епохи, LoRA r=32, alpha=64, dropout 0.05,
  всі attention + MLP проєкції (q,k,v,o,gate,up,down), фінальний train loss 0.078, 65 хв тренування.
- ⚠️ 3947 > 1220 (train_split) + 1200 (синтетика). Перевір, звідки решта рядків, і що в них НЕМАЄ задач з val_split
  (ноутбук 05 це перевіряє, якщо дати йому jsonl з навчальними даними). Якщо val потрапив у тренування — так і напиши.
- [learning rate, batch size — з твого ноутбука тренування]
- Точність LoRA на val — з ноутбука 05_eval_lora_val.ipynb.
-->

## 4. Failed attempts and what I learned

> ✍️ TODO (4–6 речень): що не спрацювало і чому. Чесно про 12B і про те, на що пішли ресурси.

<!-- ФАКТИ:
- Few-shot катастрофічно впав: Gemma 2.9%, MamayLM 36.3% (проти CoT 82.0 / 79.7). Перевір у results/val_gemma_fewshot_scored.csv,
  що саме сталося (гіпотеза для перевірки: модель продовжує писати нові "Задача: … Відповідь: …" за зразком прикладів,
  і парсер бере ОСТАННЮ "Відповідь:").
- MamayLM майже не викликає інструмент (1.6%), і з tool-промптом падає нижче за свій CoT (69.6 vs 79.7).
- fp16 на T4: Gemma 3 переповнюється → порожні відповіді. Доказ: gemma3_sc5_backup_v2/val_predictions.csv —
  12B-прогін на val, усі 306 відповідей порожні (accuracy 0%). Рішення: compute dtype float32 (4B) / bfloat16 (12B).
- Окрема LoRA на gemma-3-12b-it (Drive: gemma3_sc5_backup_v2/sft_checkpoints): r=32, alpha=64, 2 епохи, 192 кроки,
  batch 2, train loss 2.87 → 0.08, token accuracy 0.64 → 0.97. Поза правилами (12B), точність на val не виміряна.
- Gemma-3-12B + Python (experiments/x1_...): 91.0% відповідей підтверджені виконанням коду, але 12B ЗАБОРОНЕНА для сабмішнів,
  і точність на val для неї не вимірювалась. Багато GPU-годин пішло на цей прогін, а не на 4B fine-tuning.
- Colab/Kaggle сесії обривались → додав кеш з атомарним збереженням і відновленням.
-->

## 5. Final model, submissions and how to run

> ✍️ TODO (2–3 речення): яка модель/пайплайн фінальна, які 2 сабмішни обрані на Kaggle і якою моделлю кожен згенерований (Table A4).

Notebooks run on Kaggle (GPU T4, secret `HF_TOKEN`), in this order; each one takes the previous one's output as an input:

```text
notebooks/01_baseline_prompting.ipynb   # creates train_split/val_split; zero-shot, CoT, few-shot for both models
notebooks/02_tool_use_and_errors.ipynb  # Python tool use for both models, per-skill errors, test submission
notebooks/03_distillation_synthetic.ipynb  # Qwen3-4B teacher solutions + synthetic data -> sft_teacher_plus_synth.jsonl
notebooks/04_lora_sft.ipynb             # [ДОДАЙ: твій ноутбук тренування LoRA]
notebooks/05_eval_lora_val.ipynb        # LoRA vs base on the same val split (old and fixed sandbox)
scripts/sandbox_bug_check.py            # re-executes the model code from the val errors of notebook 02
notebooks/experiments/x1_gemma3_12b_pot_OUT_OF_RULES.ipynb  # 12B experiment, not allowed for submissions
```

```bash
pip install -r requirements.txt
```

## Appendix

### Table A1. Prompting strategies on `val_split.csv` (306 problems)

| Model | Zero-shot | CoT | Few-shot (5, same skill) | Tool use (Python) |
|---|:---:|:---:|:---:|:---:|
| google/gemma-3-4b-it | 60.1% | 82.0% | 2.9% | **88.2%** (tool called in 11.1%) |
| MamayLM-Gemma-3-4B-IT-v1.0 | 67.3% | 79.7% | 36.3% | 69.6% (tool called in 1.6%) |

Source: outputs of `01_baseline_prompting.ipynb` and `02_tool_use_and_errors.ipynb`. Greedy decoding everywhere.

### Table A2. Weakest skills, Gemma-3-4B + tool use (val)

| Skill | N | Accuracy | Tool rate |
|---|:---:|:---:|:---:|
| N-ROUND | 9 | 33.3% | 11.1% |
| F-MIXED | 8 | 50.0% | 0% |
| U-MASS | 8 | 50.0% | 0% |
| N-MUL-MULTI | 14 | 64.3% | 0% |
| P-PCT | 8 | 75.0% | 0% |
| F-REDUCE | 8 | 75.0% | 0% |
| U-TIME | 9 | 77.8% | 0% |
| N-DIVREM | 14 | 78.6% | 28.6% |
| N-DIVTEST | 11 | 81.8% | 45.5% |
| WORD-2 | 19 | 89.5% | 15.8% |

### Table A3. Fine-tuning vs best prompting (val, same prompt and decoding)

| Model | Val accuracy | Tool rate |
|---|:---:|:---:|
| gemma-3-4b-it + tool (best prompting) | 88.2% | 11.1% |
| gemma-3-4b-it + LoRA (`ucu-hw4-gemma3-4b-all29-math-lora`) + tool | [з 05_eval_lora_val] | [ ] |

LoRA setup (from `train_meta.json` and `adapter_config.json` on Hugging Face): 3947 training rows, 3 epochs, r = 32, α = 64, dropout 0.05, target modules q/k/v/o/gate/up/down, final train loss 0.078, 65 min on one GPU.

### Table A4. Submissions

| File | Model | Notebook | Val acc. | Kaggle public / private | Selected |
|---|---|---|:---:|:---:|:---:|
| `submissions/submission_test_mamay_cot.csv` | MamayLM-4B, CoT | 01 | 79.7% | [ ] / [ ] | [ ] |
| `submissions/sub_02_tool_use_gemma.csv` | Gemma-3-4B, tool use | 02 | 88.2% | [ ] / [ ] | [ ] |
| `submissions/out_of_rules_gemma3_12b/*.csv` | Gemma-3-12B (**not allowed**) | x1 | not measured | [ ] / [ ] | [ ] |

### Table A5. Gemma-3-12B experiment (outside the rules, for reference only)

| Source of the final answer | Problems |
|---|:---:|
| pass 1 (greedy, Python verified) | 3196 |
| hard pass 2 (temperature 0.35) | 112 |
| weak (no valid Python result) | 253 |
| Answers verified by executing code | 91.0% |
