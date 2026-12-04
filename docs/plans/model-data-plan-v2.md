# План v2: модель 300M–1B + датасет под неё + обучение в облаке (текстовое пространственное понимание)

> **→ Актуальная версия: `docs/plans/model-data-plan-v3.md`** (финальный выбор ~1.75B × 35B токенов,
> budgets $1K/$5K/$10K, новая строка корпуса «классика + энциклопедия», mathgen v3).
> v2 остаётся исторической (вариант 790M × 15B).

Дата: 2026-12-04. Дополняет/заменяет по модельной части `docs/plans/dataset-plan-fresh3.md`
(датасетная развилка по источникам остаётся в v1; здесь — выбор модели, пересчёт корпуса под Chinchilla,
новые источники SPaRC/Text2Space, облачный план). Файл не коммитить. Токен — только в env.

Контекст: 58M модель (d_model 512, L=9, heads 8, kv 2, head_dim 64, swiglu hidden 896, vocab 16384,
max_seq 2048, train seq 512 × mb 4; GDN-2 + recurrent loop core 4–8 × R=4 + DCA), замер на RTX 4060 Ti 8GB:
**~2300 tok/s** (fresh1 train.log: 2214–2937 tok/s).

---

## 0. Резюме

| Вопрос | Ответ |
|---|---|
| **Модель** | **~790M параметров**: d_model **1536**, n_layers **28**, n_heads **24**, n_kv_heads **6** (GQA 4:1), head_dim **64**, swiglu hidden **4096**, vocab 16384, max_seq **4096** (train seq **2048**), tokens/step **65 536** (mb 4 × accum 8 × 2048), та же архитектура GDN-2 + loop R=4 (core 12–24) + DCA |
| **Датасет (Chinchilla 20 tok/param)** | **15B токенов** (790M × 20 = 15.8B) |
| **Пропорции** | web-edu 26% / web-math 22% / math CoT 20% / **spatial text QA 12%** / mathgen 12% / web3d+arXiv-3D 5% / резерв 3% |
| **Ближайший прогон** | Stage 1 локально: fresh3, 58M × 120M токенов (~15 ч на 4060 Ti) — sanity пайплайна; Stage 2 облако: **790M × 1B токенов на 4×H100 ≈ 7–24 ч, $38–132** |
| **Полный целевой прогон** | 15B на **8×H100 80GB ≈ 54–189 ч, $596–2087** (медиана ~$1.2K); A100 дороже по $/tok, 4090 — только отладка |
| **Новые train-источники** | **Text2Space** `ShiyuanHuang/Text2Space` (MIT, 20K, NL↔ASCII grid + relations QA — 6.6M токенов), **SPaRC** `lkaesberg/SPaRC` cfg `all` + все тематические конфиги, **train-сплиты** (CC-BY-SA-4.0, ~1.5K puzzles, `text_visualization` + `solutions.path`), **Surprise3D** (MIT, 190K) |
| **Eval-only** | SPaRC test, SpatialText (arXiv:2603.03002), SPACE Apple (ml-space-benchmark, CC-BY-NC-ND), GSU (arXiv:2603.17333, данных нет), MathSpatial, SPAR-Bench, SpatialScore, Real-3DQA, InternSpatial (ND) |
| **mathgen** | веса: Graphics3D .30 / Stereometry .20 / Planimetry .15 / LinAlg .15 / Vectors .12 / Trig .08; новые kinds: FrustumTest, RayBox, LookAt, Ortho, DepthOrder, ProjectBBox + новая категория SpatialRelations и GridNav; отдельный **spatialgen** (SPaRC-style pathfinding, Text2Space-style NL↔ASCII) |

---

## 1. Выбор размера модели и конфигурации

### 1.1 Почему ~790M, а не 300M или 1B

- Chinchilla: датасет = 20 × params. 300M → 6B токенов (быстро, но потолок качества ниже для пространственных рассуждений — им нужна ёмкость); 1B → 20B токенов (дороже на ~30% по времени при линейном росте FLOPs/token, а прирост пpl ниже по кривой). **790M × 15B — точка, где и датасет реалистичен для облака ($0.6–2.1K), и ёмкость достаточна.**
- Память на 80GB GPU: обучение mixed-precision ≈ 16 B/param → 790M × 16 = **12.6 GB** (веса bf16 + fp32 master + Adam m/v + grads) + активации с gradient checkpointing при seq 2048 × mb 4 (~4–8 GB) + CUDA overhead → **~20–25 GB, влезает в 80GB с большим запасом** (можно поднять batch/seq). 1B тоже влез бы (16 GB), но FLOPs/token растут линейно.
- Наша 58M на 8GB-картете уже "упирается" в compute, не в память — масштабирование вверх оправдано.

### 1.2 Конфигурация (сохраняем архитектуру, меняем scale)

```json
"model": {
  "vocab_size": 16384,
  "d_model": 1536,
  "max_seq_len": 4096,
  "n_layers": 28,
  "full_attention_interval": 4,
  "n_heads": 24,
  "n_kv_heads": 6,
  "head_dim": 64,
  "mlp": { "kind": "swi_glu", "hidden": 4096 },
  "gdn": { "n_heads": 24, "head_k_dim": 64, "head_v_dim": 64, "conv_kernel": 4, "chunk_size": 64, ... },
  "dca": { "enabled": true, "k_first": 2, "k_last": 2, "n_heads": 24, ... },
  "rec": { "enabled": true, "core_start": 12, "core_end": 24, "n_iter_train": 4, "n_iter_eval": 4, ... }
}
"train": { "seq_len": 2048, "micro_batch": 4, "grad_accum": 8, "tokens_per_step": 65536,
           "lr": 3e-4 (поднять для большей модели: ~2e-4 с cosine), "warmup_steps": 2000, "bf16": true, "recompute": "every_iteration" }
```

Считаем params: per layer ≈ attn (q 2.36M + k/v 2×0.59M + o 2.36M = 5.9M) + swiglu 3×1536×4096 = 18.9M + GDN ~1.5M + norms ≈ **27.3M**; ×28 слоёв = 765M + embed 16384×1536 = 25M (tied) ≈ **~790M**.

- head_dim 64 держим (как в 58M — проверено), n_heads 24 → d_model 1536; GQA 4:1 (kv 6) — KV-cache в 4 раза меньше, критично при seq 4096.
- full_attention_interval 4 сохраняем (гибрид 3:1 как у Qwen3.5, SPEC §вопрос 4 — для spatial рассуждений full attention критична регулярно).
- recurrent loop: core 12–24 (13 слоёв × R=4) — compute factor 2.39 (учтён в расчётах ниже).
- seq: train 2048 (как max сейчас), max_seq 4096 для длинных spatial-контекстов (ASCII-сцены, длинные CoT) на eval/inference; tokens/step 65 536 — комфортно для 80GB.

### 1.3 Пропускная способность (экстраполяция с замера)

Допущения: FLOPs/token(train) = 6·N·recFactor·3 (fwd+bwd); recFactor 58M = 2.67 (core 5 слоёв ×4), новой = 2.39. Замер 58M: 2300 tok/s → eff 6.4 TFLOPS на 4060 Ti (peak bf16 67) → **utilization 9.6%**. На H100/A100 при большем batch utilization выше (10–35%):

| GPU | peak bf16 | tok/s для 790M (util 10% → 35% H100; 10–25% A100; 10–20% 4090) |
|---|---|---|
| H100 80GB | 989 TFLOPS | **2.9K – 10.2K** |
| A100 80GB | 312 TFLOPS | **0.9K – 2.3K** |
| RTX 4090 24GB | 165 TFLOPS | **0.5K – 1.0K** (790M влезает: 12.6 GB + акт. с recompute) |

**$/Ktok (середина): H100 $0.21 < A100 $0.36 < 4090 $0.59 → H100 оптимален.**

---

## 2. Датасет под модель: 15B токенов

### 2.1 Состав и пропорции (в % и абсолютах)

| Класс | Доля | Токенов | Источники (сырьё ~100 ГБ кэша хватает) |
|---|---|---|---|
| web-edu | **26%** | 3.9B | FineWeb-Edu sample-10BT (int_score≥4, дедуп) |
| web-math | **22%** | 3.3B | OpenWebMath все 114 шардов + FineMath-4+ все 64 шарда (score-фильтр) |
| math CoT QA | **20%** | 3.0B | NuminaMath-CoT целиком (дроп aime/amc source) + OpenMathInstruct-2 целиком/срезы 5M |
| **spatial text QA** | **12%** | 1.8B | внешние: **Text2Space 20K (MIT, ~6.6M tok)**, **SPaRC train (~1.5K, CC-BY-SA)**, Surprise3D 190K (MIT, ~7M tok) ≈ 15M tok; **остальное ~1.79B — наш spatialgen** (генерация по паттернам SPaRC/Text2Space/GSU) |
| **mathgen** | **12%** | 1.8B | 20M задач × ~90 tok, новые веса/категории (§5) |
| web3d + arXiv-3D | **5%** | 0.75B | MDN/three.js/Blender/OpenCV/glTF + arXiv LaTeX по camera/projection/3D (CC-BY) |
| резерв | **3%** | 0.45B | новые источники 2026–2027 |
| **Итого** | 100% | **15B** | |

**Честный риск:** внешних text-only spatial QA найдено всего ~15M токенов — против 1.8B целевых. Недостаток закрываем **синтетикой с верификацией** (spatialgen + mathgen): суммарная синтетика ~24% корпуса — выше идеальных 15–20%, но других источников нет; mitigations: максимум разнообразия шаблонов, рандомизация формулировок, микс с реальными QA, контрольный сэмпл ответов модели после каждого stage.

### 2.2 Этапы освоения

| Этап | Модель × токены | Где | Время | Бюджет |
|---|---|---|---|---|
| Stage 0 | заготовка сырого кэша ~100 ГБ в `/tmp/hf_datasets` | локально, фон | ~14 ч скачивания при 2 МБ/с | $0 (диск 316 ГБ хватает) |
| **Stage 1 (ближайший)** | 58M × **120M** (fresh3, состав v1 §5) | локальная 4060 Ti | ~15 ч при 2300 tok/s | $0 |
| Stage 2 | **790M × 1B** (пропорции §2.1) | облако 4×H100 | 6.8–23.9 ч | **$38–132** |
| Stage 3 (цель) | **790M × 15B** | облако 8×H100 | **54–189 ч** | **$596–2087** (медиана ~$1.2K) |
| Stage 4 (опц.) | +repetition 3–5B качественного подмножества + vision-датасеты (CLEVR CC-BY-4.0) | облако | ~10–30 ч | ~$150–500 |

### 2.3 Ближайший прогон (fresh3, детали в v1)

120M токенов: web-edu 25% / web-math 23% / CoT 19% / spatial QA 6% (Surprise3D + Text2Space + SPaRC train) / mathgen 17% / web3d 2% / резерв 8%. Шаблоны: CoT → `Problem/Solution/Answer`; Text2Space → `Layout (ASCII grid):\n<grid>\nDescription: <desc>\nQuestion: <query>\nAnswer: <label>`; SPaRC → `Puzzle grid:\n<text_visualization>\nFind a valid path from start to end.\nSolution path: (x,y) → …`; Surprise3D → `Scene objects: …\nQuestion: …\nAnswer: …`.

---

## 3. Новые источники: проверка (HF API, 2026-12-04)

| Источник | Репо/статус | Лицензия | Доступ | Вердикт |
|---|---|---|---|---|
| **Text2Space** (arXiv:2604.14641) | `ShiyuanHuang/Text2Space` — **найден на HF**, 20 000 строк, 26.6 МБ, 1 файл `spatial_data.jsonl` | **MIT** | публичный | ✅ **train** (весь): поля `description` (NL spatial relations), `ascii.grid/simple/panel`, `query_relation`, `query_type`, `label`, `detailed_relations`. Идеальный формат для text-only spatial. (Заказчик думал, что данных нет — они есть.) |
| **SPaRC** (EMNLP 2025) | `lkaesberg/SPaRC` — найден, конфиги `all` (500 train + 500 test) + 9 тематических (dots, gaps, polys, stars, stones, triangles, …) по 50/50 | **CC-BY-SA-4.0** | публичный | ✅ **train-сплиты всех конфигов** (~1.5K puzzles; поля `text_visualization`, `puzzle_array`, `solutions[].path[]`, `grid_size`) → spatial text QA; **test-сплиты — только eval** |
| Surprise3D | `hhllzz/surprise-3d` | MIT | публичный | ✅ train (190K) — как в v1 |
| SpatialText (arXiv:2603.03002) | на HF нет; pure-text cognitive bench, 100 real + 80 synthetic | paper only | arXiv/GitHub | ⚠️ **eval only** (слишком мал для train) |
| GSU (arXiv:2603.17333) | публичных данных нет (проверено поиском) | — | — | ⚠️ eval-резерв + паттерн для GridNav в генераторе |
| SPACE (Apple) | `apple-aiml-research/ml-space-benchmark` (arXiv:2410.06468) | **CC-BY-NC-ND** | GitHub | ⚠️ **eval only** (NC-ND) |
| Text2Space paper | arXiv:2604.14641, CC BY 4.0 | CC BY | — | данные уже на HF (см. выше) |

### 3.1 Итоговые списки

**TRAIN (в корпус):** FineWeb-Edu (ODC-BY) · OpenWebMath (ODC-BY) · FineMath-4+ (ODC-BY) · NuminaMath-CoT (Apache-2.0, gated, без aime/amc) · OpenMathInstruct-2 (CC-BY-4.0, gated) · **Text2Space (MIT)** · **SPaRC train (CC-BY-SA-4.0)** · Surprise3D (MIT) · mathgen + spatialgen (наш код) · web3d-доки + arXiv-3D (CC-BY/CC-BY-SA/MIT/Apache).

**EVAL only (никогда в train):** SPaRC test · SpatialText · SPACE (NC-ND) · GSU · MathSpatial (NC-SA) · SPAR-Bench · SpatialScore · Real-3DQA · InternSpatial (ND) · SAT val/test · ViewSpatial · MindCube · + запрещённые GSM8K/MATH/AIME/MATH-500/GSM1k/OlympiadBench (не качаем вовсе).

---

## 4. План обучения в облаке (vast.ai, декабрь 2026)

Цены (vast.ai, диапазоны из задания + поиск: A100 80GB от $0.34, 4090 от $0.36, H100 до $1.79–1.87): берём **медианы: 4090 $0.43/ч, A100 $0.57/ч, H100 $1.38/ч**.

### 4.1 Конфигурация

- **8× H100 80GB** для Stage 3 (цель), **4× H100** для Stage 2. H100 выбран по $/Ktok (§1.3): $0.21 vs $0.36 (A100) vs $0.59 (4090).
- Throughput 790M: **2.9K–10.2K tok/s на одной H100** → 8×H100 = **23K–81K tok/s**.
- **Stage 3: 15B токенов → 54–189 ч → $596–2087** (8×H100 × часы × $1.38). Медиана ~$1.2K.
- **Stage 2: 1B токенов на 4×H100 → 6.8–23.9 ч → $38–132.**
- Spot-инстансы vast.ai прерываются → **checkpoint/resume обязателен** (в si train уже есть: ckpt_every, resume из runs/*/ckpt).

### 4.2 Single-GPU vs data-parallel

`si train` пока **single-GPU**. На одной H100 полный 15B занял бы **432–1512 ч** ($600–2100 только за одну карту — и в 8 раз дольше по времени) — приемлемо только для Stage 2. Поэтому:

1. **Сейчас:** цепочка прогонов single-GPU с `--resume` (Stage 2 на 1×H100: 27–96 ч, $37–132 — столько же по деньгам, но дольше; 4×H100 выгоднее по времени).
2. **Параллельно готовим DDP в si train** (оценка: gradient all-reduce (NCCL), bucketed, + ZeRO-1 опционально; модель 790M × 16B = 12.6GB на GPU — DDP без ZeRO влезает в 80GB): ~1–2 недели разработки + отладка на 2×H100.
3. Stage 3 — только после DDP: 8×H100, 54–189 ч.

Альтернатива без DDP: pipeline/sequence-parallel — не рассматриваем, DDP проще для одной модели.

---

## 5. mathgen v2: рекомендации под новую цель

Текущие веса (mod.rs): Vectors .20 / Trig .15 / LinAlg .15 / Planimetry .15 / Stereometry .15 / Graphics3D .20.

**Новые веса:** Graphics3D **.30**, Stereometry **.20**, Planimetry **.15**, LinearAlgebra **.15**, Vectors **.12**, Trigonometry **.08**.

**Добавить в Graphics3D:** `FrustumTest` (точка в frustum: |x|≤z·tan(fovX/2), near≤z≤far), `RayBox` (slab-method, t_min/t_max — точные Rational), `LookAt` (матрица вида eye/target/up), `OrthoProjection`, `DepthOrder` (сортировка по глубине), `ProjectBBox` (2D bbox проекции 3D-бокса), `FovX_from_FovY`.
**Новые категории:** `SpatialRelations` (объекты с координатами → left/right/above/below/between/behind, nearest/farthest, count-in-radius — целые ответы точные) и `GridNav` (GSU-style: сетка W×H, препятствия, агент с направлением, turn/move → позиция/клетка/проходимость; SPaRC-style pathfinding как частный случай — path как список (x,y)).
**Убрать/понизить:** DegToRad, Pythagoras, CircleArea, SphereVolume, ConeVolume (формульная память, а не пространственный вывод).

**Отдельный spatialgen** (новый модуль рядом с mathgen): генерация Text2Space-style (NL relations ↔ ASCII grid, label = relation) и SPaRC-style (генерация grid-головоломки + валидный путь, верификация обратным проходом). Все ответы верифицируемы — το, чего нет у внешних spatial QA.

**Доля синтетики в новом корпусе:** mathgen 12% + spatialgen ~11.9% = **~24% суммарно** (вынужденно — внешних text-spatial ~15M tok). Потолок 25%; держим шаблоны разнообразными.

---

## 6. Decontamination и лицензии (без изменений)

- Английский only, без кириллицы.
- **Не скачиваем и не держим рядом с корпусом:** GSM8K, MATH, AIME, MATH-500, GSM1k, OlympiadBench.
- **NC/ND — только eval:** MathSpatial (NC-SA), InternSpatial (ND), SPACE (NC-ND), Spatial-DISE (NC-SA), PhysResponse (NC), EmbodiedMemoryBench (NC).
- **Без license tag — research-only, не в корпус:** Geo170K, RealMobility-117K, haoningwu/SpatialCorpus, ScanQA.
- **Train-бенчи никогда в train:** SPaRC test, SpatialText, SPACE, GSU, MathSpatial-Bench, SPAR-Bench, SpatialScore, Real-3DQA, SAT val/test. NuminaMath: дроп `source` с aime/amc. OMI-2: ок при внутренней eval; при eval на MATH/GSM8K — фильтровать `problem_source`.
- В корпусе только ODC-BY / Apache-2.0 / CC-BY-4.0 / MIT / CC-BY-SA (с атрибуцией в README).
- Фильтры документов: 50–2048 токенов (длинные CoT дропаем целиком), дедуп FNV + minhash LSH (Jaccard≥0.8).

---

## 7. Чек-лист

- [ ] Stage 0: скачать сырой кэш ~100 ГБ (OWM 114 шардов, finemath-4plus 64, OMI-2 32 шарда gated, Numina 5 шардов gated, fineweb-edu ~10 файлов, Surprise3D, **Text2Space** `spatial_data.jsonl`, **SPaRC все train-сплиты**) → `/tmp/hf_datasets/`.
- [ ] fresh3 локально: 58M × 120M токенов (v1 §5), включая Text2Space + SPaRC train в spatial QA.
- [ ] Написать extract-скрипты: Text2Space → шаблон §2.3; SPaRC → path-шаблон; дедуп; бюджеты токенов.
- [ ] mathgen v2: новые веса + kinds (FrustumTest, RayBox, LookAt, ProjectBBox, SpatialRelations, GridNav); spatialgen v0.
- [ ] Stage 2: 4×H100 (vast.ai, H100 80GB, spot + resume), 790M × 1B, конфиг §1.2; цель — best val ppl и сэмпл spatial-ответов.
- [ ] DDP в si train (all-reduce NCCL, bucketed grads), smoke-test 2×H100.
- [ ] Stage 3: 8×H100 × 15B, чекпоинты каждые N шагов, eval-список §3.1.
- [ ] Eval-скамейка: SPaRC test, SpatialText, GSU (когда данные появятся), SPACE, Real-3DQA — отдельно от train, после каждого stage.
