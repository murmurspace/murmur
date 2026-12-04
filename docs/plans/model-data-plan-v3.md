# План v3: финальный размер модели, корпус 35B токенов, классика+энциклопедия, staging под $1K/$5K/$10K

Дата: 2026-12-04. Развивает `docs/plans/model-data-plan-v2.md` (v2: ~790M × 15B). Не коммитить. Токен — только в env.
Цель заказчика: **качественная модель на большом датасете** ("получше дешёвых малюток"), английский only.

---

## 0. Резюме (таблицы)

### Модель vs бюджет (8×H100 80GB, vast.ai дек. 2026, H100 $1.38/ч; замер: 58M → 2300 tok/s на 4060 Ti)

| Вариант | Конфиг | Params | Память train (80GB GPU) | Chinchilla датасет (20×) | tok/s на 1×H100 (util 15–40%) | Полный прогон 8×H100 | Влезает в бюджет |
|---|---|---|---|---|---|---|---|
| A (эконом) | d_model 1536, L 28, heads 24, kv 6, hd 64, swiglu 4096 | **~0.86B** | 13.7 GB | 17B | 4.2K–11.2K | 53–141 ч, **$585–1560** | ✅ $1K |
| **B (РЕКОМЕНДУЮ)** | d_model 2048, L 32, heads 32, kv 8, hd 64, swiglu 5632 | **~1.75B** | 28.1 GB | 35B | 2.0K–5.4K | 225–599 ч, **$2480–6614** | ✅ **$5K** |
| C (максимум) | d_model 2560, L 40, heads 40, kv 10, hd 64, swiglu 7168 | **~3.4B** | 55 GB (влезает с recompute) | 69B | 1.0K–2.7K | 877–2339 ч, **$9685–25825** | ⚠️ $10K только при высоком util, риск по времени |

**Рекомендация: вариант B, ~1.75B параметров × 35B токенов, бюджет ~$5K** (реалистично $2.5–6.6K). Почему: A даёт заметно меньше ёмкости для пространственных рассуждений при почти той же цене за токен; C в 2.6× дороже B по FLOPs/token и его Chinchilla (69B) в $10K — на грани, плюс 1–3 месяца wall-time. B — sweet spot «качество/деньги».

### Целевой датасет: 35B токенов, пропорции

| Класс | Доля | Токенов | Источники |
|---|---|---|---|
| web-edu | 22% | 7.7B | FineWeb-Edu (ODC-BY) |
| web-math | 20% | 7.0B | OpenWebMath (ODC-BY) + FineMath-4+ (ODC-BY) |
| math CoT QA | 18% | 6.3B | NuminaMath-CoT (Apache-2.0, gated, без aime/amc) + OpenMathInstruct-2 (CC-BY-4.0, gated) |
| **spatial text QA** | 12% | 4.2B | Text2Space (MIT, 20K), SPaRC train (CC-BY-SA), Surprise3D (MIT, 190K) + **spatialgen** (наш, верифицируемый) — внешних ~15M tok, остальное синтетика |
| **mathgen + spatialgen** | 12% | 4.2B | наш генератор (~45M задач × ~90 tok), новые веса/категории §4 |
| web3d + arXiv-3D | 4% | 1.4B | MDN/three.js/Blender/OpenCV/glTF + arXiv LaTeX (CC-BY) |
| **классика + энциклопедия/законы (NEW)** | **10%** | 3.5B | Project Gutenberg PD (Euclid, Principia, Archimedes, Hilbert…) + ProofWiki (CC BY-SA) + Wikipedia math/physics/geometry subset (CC BY-SA 4.0) + Math.SE dump (CC BY-SA 4.0) |
| резерв | 2% | 0.7B | новые источники 2026–2027 |
| **Итого** | 100% | **35B** | сырьё ~150 ГБ кэша |

### Staging

| Stage | Что | Где | Время | Деньги |
|---|---|---|---|---|
| 0 | кэш ~150 ГБ (web + CoT + spatial + классика/энциклопедия) | локально, фон | ~1–2 суток скачивания | $0 |
| **1 = fresh3 (ближайший)** | 58M × **120M токенов** (sanity данных/пайплайна; 58M — макс влезающий в 8GB) | локальная 4060 Ti | ~15 ч | $0 |
| 2 | 1.75B × 2B токенов (валидация scale-up, гиперы) | облако 4–8×H100 | 13–68 ч | $141–375 |
| **3 = цель** | **1.75B × 35B** | 8×H100 spot + resume | 225–599 ч | **$2480–6614 (~$5K)** |
| 4 (опц.) | repetition 5B качественного подмножества + vision (CLEVR CC-BY-4.0) | облако | ~40–100 ч | ~$500–1200 |

---

## 1. Выбор модели: детали расчёта

Допущения: FLOPs/token(train) = 6·N·recFactor·3; recFactor ≈ 2.3 (recurrent loop R=4 на ~45% слоёв); замер 58M на 4060 Ti: 2300 tok/s → eff 6.4 TFLOPS = util 9.6% от peak 67 TFLOPS; на H100/A100 при tokens/step 65K util берём 15–40% (H100) / 15–30% (A100). Throughput = peak·util / FLOPs/token. Все модели влезают в 80GB (16 B/param: 13.7 / 28.1 / 55 GB + активации с `recompute: every_iteration`).

- За **$1K** на 8×H100 (91 ч) осваиваем 11–29B токенов → покрывает Chinchilla A (17B). Вариант A — «быстрый качественный baseline».
- За **$5K** (453 ч) — 26–71B → покрывает Chinchilla B (35B) с запасом. **Вариант B — рекомендация.**
- За **$10K** (906 ч) — 27–141B, но для C tok/s вдвое ниже: 26.6–71B → Chinchilla C (69B) еле-еле на верхней грани; консервативно $26K. Вариант C — только если бюджет вырастет.
- A100 (312 TFLOPS) и 4090 (165) дороже по $/Ktok при той же задаче → используем только для отладки/Stage 1 на локальной карте.

**Финальный выбор: B = d_model 2048, n_layers 32, n_heads 32, n_kv_heads 8 (GQA 4:1), head_dim 64, swiglu hidden 5632, vocab 16384, max_seq 4096 (train seq 2048), tokens/step 65 536 (mb 4 × accum 8)**, архитектура как у 58M (GDN-2 + loop R=4 core 14–32 + DCA, full_attention_interval 4). ~1.75B params. lr ~2e-4 cosine, warmup 2000.

## 2. Датасет 35B: состав и новые источники (проверено 2026-12-04)

### 2.1 Новая строка «классика + энциклопедия/законы» (10% = 3.5B токенов)

| Источник | Доступ | Лицензия | Что берём | Оценка объёма |
|---|---|---|---|---|
| **Project Gutenberg** (PD in US по policy) | `gutenberg.org/cache/epub/<id>/pg<id>.txt.utf-8` (сейчас maintenance — fallback: зеркала `cand.pglaf.org`, gutendex API, archive.org) | **Public domain** ✅ | Euclid *Elements* (Heath, ebook **21076**, 13 книг, propositions+proofs), Newton *Principia* (Motte/Cajori 1846, ebook **76404**), Works of Archimedes (Heath), Hilbert *Foundations of Geometry*, + PD science books по поиску | ~50–150M tok |
| **Archive.org** fallback | `archive.org/details/<id>` + `_djvu.txt` (OCR) | PD (old editions) ✅ | Principia 1687, Euclid 1745/1751, Hilbert Foundations — только с OCR-фильтром (доля слов из en-словаря ≥ 0.8, нет HTML) | страховка |
| **ProofWiki** | dump/API `proofwiki.org` | **CC BY-SA** ✅ | теоремы+доказательства по геометрии/линейной алгебре (~50K pages) | ~50–100M tok |
| **Wikipedia** subset | dumps/API по категориям Mathematics, Physics, Geometry, 3D graphics, Computer graphics | **CC BY-SA 4.0** ✅ (Wikimedia перешёл на CC BY-SA 4.0 с 2023) | статьи-определения/законы/объяснения (limits: только текст, без infobox-мусора) | ~1–2B tok |
| **Math StackExchange** dump | archive.org StackExchange dump, `math.stackexchange.com/Posts.xml` | **CC BY-SA 4.0** ✅ | Q&A с принятыми ответами по тегам geometry/physics/math (score ≥ 3) — «обычные знания + объяснения» | ~1–1.5B tok |
| **OpenStax** | openstax.org | ❌ **CC BY-NC-SA 4.0** (проверено help.openstax.org) — по политике NC **не в корпус**, research/eval only | — | 0 |
| Kiselev/Prasolov/Sharygin | русские оригиналы; англ. переводы под копирайтом | ❌ english-only + копирайт | — | 0 (идеи — в mathgen) |

Парсинг классики в jsonl: chunk по Book/Proposition (regex `Book I{0,3}V?\.?\s*PROPOSITION|Proposition \d+`), фильтры: printable-ASCII ≥ 0.97, средняя длина слова 3–12, нет `<html>` тегов, дедуп FNV; шаблон: `Classic text (Euclid, Elements, Book I, Prop. 1): …` — как обычный текст, source=`gutenberg_classics` / `proofwiki` / `wikipedia` / `math_se`.

### 2.2 Остальные классы — как в v2, с итоговыми train/eval списками

**TRAIN:** FineWeb-Edu (ODC-BY) · OpenWebMath (ODC-BY) · FineMath-4+ (ODC-BY) · NuminaMath-CoT (Apache-2.0, gated, **дроп source с aime/amc**) · OpenMathInstruct-2 (CC-BY-4.0, gated) · Text2Space (MIT, 20K) · SPaRC **train** (CC-BY-SA-4.0) · Surprise3D (MIT, 190K) · mathgen+spatialgen (наш код) · web3d-доки + arXiv-3D (CC-BY/SA/MIT/Apache) · **Gutenberg PD + ProofWiki + Wikipedia subset + Math.SE** (PD / CC BY-SA 4.0).

**EVAL only (никогда в train):** SPaRC test · SpatialText (arXiv:2603.03002) · SPACE Apple (CC-BY-NC-ND) · GSU (arXiv:2603.17333) · MathSpatial (NC-SA) · SPAR-Bench · SpatialScore · Real-3DQA · InternSpatial (ND) · SAT val/test · ViewSpatial · MindCube · **MATH / MATH-500 / GSM8K / AIME / GSM1k / OlympiadBench — чёрный список, не качаем** · IPhO — research, только идеи/eval.

Decontamination: как раньше + дедуп FNV/minhash LSH; фильтр 50–2048 токенов (длинные CoT дропаем целиком).

## 3. Staging и ближайший прогон

- **Stage 0 (сейчас):** докачать кэш до ~150 ГБ: + Gutenberg IDs (21076, 76404, + Archimedes/Hilbert и ~50 PD science books по поиску), ProofWiki dump, Wikipedia subset (категории math/physics/geometry), Math.SE Posts.xml (фильтр по тегам/score).
- **Stage 1 = fresh3 (ближайший, локально):** 58M × 120M токенов, ~15 ч на 4060 Ti; состав: web-edu 25% / web-math 23% / CoT 19% / spatial QA 6% (Surprise3D+Text2Space+SPaRC train) / mathgen 17% / web3d 2% / **classics+encyclopedia 6%** / резерв 2%. Цель: sanity новых классов данных и пайплайна перед облаком.
- **Stage 2:** 1.75B × 2B на 4–8×H100 (13–68 ч, $141–375) — валидация scale-up; DDP к этому моменту должен быть готов (v2 §4.2: ~1–2 нед, NCCL all-reduce; 28GB на GPU — влезает в 80GB без ZeRO).
- **Stage 3 (цель):** 1.75B × 35B на 8×H100 spot с checkpoint/resume: 225–599 ч, **$2480–6614**.
- **Stage 4 (опц.):** repetition 5B + vision-датасеты.

## 4. mathgen v3

**Веса категорий:** Graphics3D **.28**, Stereometry **.18**, Planimetry **.14**, LinearAlgebra **.14**, Vectors **.10**, Trigonometry **.06**, **GeometryProof (AlphaGeometry-style) .05**, **PhysicsSpatial .05** = 1.00.

**Graphics3D (добавить):** FrustumTest, RayBox (slab, точные Rational), LookAt, OrthoProjection, DepthOrder, ProjectBBox, FovX_from_FovY.
**Новые категории:**
- `SpatialRelations` — объекты с координатами → left/right/above/below/between/behind, nearest/farthest, count-in-radius (целые ответы, точная верификация).
- `GridNav` — GSU/SPaRC-style: сетка W×H, препятствия, агент (позиция+направление), turn/move, path (список (x,y)); верификация обратным проходом.
- `GeometryProof` — **портировать defs+rules из `google-deepmind/alphageometry` (Apache-2.0 ✅, 4.9K stars)**: формальные конструкции (points/lines/circles/angles/triangles), дедуктивные шаги, каждый шаг верифицируется правилом; LLM не нужен — вариативность нашими шаблонами; фильтр по числу шагов (сложность). Даёт "formal proofs" текстом — ядро пространственного вывода.
- `PhysicsSpatial` — движение точки (s = v0·t + a·t²/2 в 1D/2D/3D, встреча тел), projectile (дальность, макс. высота), проекции скорости/ускорения на ось, равновесие сил 2D/3D (ΣF = 0 → натяжение/угол), относительная скорость. Ответы — Rational/f64 с допуском, верификация отдельным пересчётом.

**Убрать:** DegToRad, Pythagoras, CircleArea, SphereVolume, ConeVolume.
**Доля синтетики:** mathgen+spatialgen = 12% корпуса (4.2B токенов, ~45M задач) + spatial QA внешние; суммарная синтетика ~24% — потолок 25% (вынуждено: внешних text-spatial ~15M tok); mitigations: разнообразие шаблонов, рандомизация, микс с реальными QA.

## 5. Чек-лист v3

- [ ] Кэш: +Gutenberg (21076 Euclid, 76404 Principia, Archimedes, Hilbert, ~50 science PD) → парсер §2.1 → `gutenberg_classics.jsonl`.
- [ ] ProofWiki dump → `proofwiki.jsonl` (CC BY-SA). Wikipedia subset по категориям (CC BY-SA 4.0) → `wikipedia_mathphys.jsonl`. Math.SE dump, фильтр tags/score → `math_se.jsonl` (CC BY-SA 4.0).
- [ ] Text2Space (MIT) + SPaRC train (CC-BY-SA) + Surprise3D (MIT) → spatial QA шаблоны.
- [ ] mathgen v3: новые веса, kinds (FrustumTest, RayBox, LookAt, ProjectBBox, SpatialRelations, GridNav, GeometryProof, PhysicsSpatial); порт alphageometry defs/rules.
- [ ] fresh3: 58M × 120M локально (~15 ч), с новыми классами.
- [ ] DDP в si train; Stage 2: 1.75B × 2B на 4–8×H100 ($141–375).
- [ ] Stage 3: 8×H100 × 35B, spot+resume, **$2.5–6.6K**; eval-список §2.2 после каждого stage.
