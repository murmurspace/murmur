# План датасетов для текстового обучения пространственному пониманию (fresh3 и далее)

> **→ Актуальная версия плана по модели/облаку: `docs/plans/model-data-plan-v2.md`** (выбор ~790M модели,
> датасет 15B токенов под Chinchilla, новые источники Text2Space/SPaRC, облачный бюджет).
> Этот файл (v1) остаётся детализацией по train/eval-источникам и fresh3.

Дата: 2026-12-04. Автор: разметка данных / senior pretraining-специалист.
Проверено через HF API (curl, с `Authorization: Bearer $HF_TOKEN` для gated) + web-поиск.
Токен в этом файле НЕ хранится — только в env.

Цель проекта: текстовая модель 58M параметров учится **пониманию пространства**
(3D-геометрия, положение, расстояния, проекции, пространственные отношения) без картинок.

---

## 0. Резюме

### Итоговый список источников (в corpus идут ТОЛЬКО эти)

| # | Источник | HF-репо | Лицензия | Доступ | Зачем | Объём в fresh3 |
|---|---|---|---|---|---|---|
| 1 | FineWeb-Edu (новый срез) | `HuggingFaceFW/fineweb-edu` (sample-10BT) | ODC-BY | публичный | общий образовательный web-текст, язык | 30M токенов (25%) |
| 2 | OpenWebMath (шарды 1–5) | `open-web-math/open-web-math` | ODC-BY | публичный | web-математика (форумы, конспекты, LaTeX) | ~14M токенов |
| 3 | FineMath-4+ (шарды 0–3, фильтр score) | `HuggingFaceTB/finemath` cfg `finemath-4plus` | ODC-BY | публичный | web-математика высокого качества | ~14M токенов |
| 4 | NuminaMath-CoT (сэмпл, без amc_aime) | `project-numina/NuminaMath-CoT` | Apache-2.0 | gated (токен есть) | math CoT QA | ~14M токенов |
| 5 | OpenMathInstruct-2 (срез train_1M, сэмпл) | `nvidia/OpenMathInstruct-2` | CC-BY-4.0 | gated (токен есть) | math CoT QA (синтетические решения) | ~8M токенов |
| 6 | **Surprise3D** (целиком) | `hhllzz/surprise-3d` | **MIT** | публичный | **единственный найденный text-only spatial QA**: сцена = список объектов, вопрос про scene, ответ = объекты | ~7M токенов (6%) |
| 7 | **mathgen** (наш генератор, новый seed, новые веса категорий) | локальный `rust/crates/si-data/src/mathgen/` | свой код | локально | пространственная синтетика: Graphics3D/Stereometry/Planimetry + новые kinds | ~20M токенов (17%) |
| 8 | Web3D-доки (расширение: камеры, проекции, frustum, glTF) | MDN WebGL, three.js, Blender Manual, OpenCV calib3d, glTF spec | CC-BY-SA / MIT / Apache-2.0 | публичные сайты | "словарь" 3D-графики текстом | ~3M токенов (2%) |

**Сумма fresh3: ~120M токенов** — это ближайший транш (15 ч на локальной RTX 4060 Ti при ~2300 ток/с), **не потолок**: идеальный целевой корпус проекта — **~1.2B токенов** (§4), заготавливаем с избытком и осваиваем этапами на облаке.

### Что ОТБРОШЕНО из входного списка (с причинами)

| Датасет | Вердикт | Причина |
|---|---|---|
| MathSpatial `shuolucs/MathSpatial` | ❌ | CC-BY-NC-SA (политика: NC не в корпус) + multimodal benchmark (26K диаграмм) + eval-набор |
| InternSpatial `Yeshenglong/InternSpatial` | ❌ (см. ниже) | CC-BY-ND 4.0 — ND, research-only по политике. 1.57M текстовых QA, 673 ГБ (с image binary) — потенциально ценный, см. рекомендацию §3 |
| SPAR-7M `jasonzhango/SPAR-7M` | ❌ для text-only | MIT и 16.3M QA, НО **все 16 276 960 строк содержат `<image>`** в question (проверено /filter API) — чисто vision-language; годится только на будущий vision-этап (аннотации MIT, сцены третьих сторон — ScanNet и др. под non-commercial ToU, не редистрибутятся) |
| Surprise3D `hhllzz/surprise-3d` | ✅ | MIT, 190K строк текстом (object_name list + question), 30 МБ |
| GSU (arXiv:2603.17333) | ⚠️ eval-резерв | Text-only grid dataset (navigation / object localization / structure composition, "3D shapes from coordinate lists") — ИДЕАЛЬНАЯ тематика, но публичных данных не найдено (только статья, 18.03.2026, Sidhu & Hockenmaier); это eval-бенч, в train не кладём |
| AutoGeo-100k | ❌ | 100K **image-text** пар (генерация геометрических диаграмм) — без картинок текст бесполезен; vision-этап |
| Geo170K `Luckyjhg/Geo170K` и семейство (SynthGeo228K, FormalGeo, VGPR) | ❌ | image+text с диаграммами, лицензия не указана (all-rights-reserved по умолчанию) — не в корпус |
| RealMobility-117K `yypx123/RealMobility-117K` | ⚠️ | 117K articulated objects, но modality:3d (glb/json/tar) + **лицензия не указана**; текстовые метаданные (index.csv: размеры, масса, joints) могли бы дать "свойства объектов", но без лицензии — research-only |
| Physical Scenes / PhysInOne / PhysScene | ❌ | video/3D-сцены, multimodal |
| FUNES Open 3D Architecture | ❌ | 10 594 фото + COLMAP позы + OBJ по 20 зданиям — чистая 3D-реконструкция, текстовой части нет |
| SpatialScore `haoningwu/SpatialScore` + SpatialCorpus 331K QA | ❌ | benchmark (image) + training-corpus zip **без указанной лицензии** и multimodal — не в корпус |
| Spatial-DISE `TACPS-liv/Spatial-DISE` | ❌ | CC-BY-NC-SA |
| OpenPhysics-Bench `OpenPhysics-Bench/*` | ❌ | gated auto, license "other"; это **agent-бенчмарк** (50 задач, 6 ч), не обучающий корпус; держать подальше (decontamination) |
| PhysResponse `aliensco2025/PhysResponse` | ❌ | CC-BY-NC-4.0 + video |
| array/SAT, SAT-v2 (218K QA, MIT) | ❌ для text-only | сцены рендерятся в картинки (`image_bytes`), текст вопроса без сцены бессмысленен |
| Oliver-Ma/Real-3DQA | ⚠️ eval | CC-BY-4.0, text-only (situation = текст сцены с позициями x/y/z + rotation), но всего 4 485 вопросов (test) — eval-резерв, в train мало |
| ReasonCore/open-spatial-reasoning | ❌ | CC-BY-4.0, но 50 сэмплов с driving-scene images |
| thanhqt2002/embodied-spatial-reasoning | ⚠️ мало | Apache-2.0, 6 000 QA, но сцена — image_url; можно взять текстовую часть, объём ничтожен |
| jwgcurrie/synthetic-distance, NavQA, SpartQA (mteb), 3DSRBench, SuperCLEVR, ScanQA | ❌ | image-based или <1K примеров |

---

## 1. Что было в fresh1/fresh2 и чего не хватало

По `runs/fresh1/data/meta.json` и `runs/fresh2/data/meta.json`:

| прогон | всего токенов | jsonl (web) | mathgen | доля mathgen |
|---|---|---|---|---|
| fresh1 | 96.4M | 66.1M (68.6%) | 30.3M | **31.4%** |
| fresh2 | 77.9M | 69.3M (88.9%) | 8.6M | 11.1% |

Кумулятивно до fresh2: **174.3M токенов**. Состав web-части: open-web-math (2 среза), fineweb-edu (2 среза), ~10 web3d-страниц. **Чего не хватало:**

1. **CoT-математики с рассуждениями** — в корпусе только web-текст с формулами и наш mathgen; нет длинных пошаговых решений (NuminaMath/OpenMathInstruct-2 запланированы, но не закачаны).
2. **Качественного web-math в достатке** — open-web-math брали 1 шард; finemath-4+ не трогали.
3. **Любых внешних spatial QA** — только наш mathgen и 10 web3d-страниц. Публичных text-only spatial QA мало (см. §0) — этот пробел закрывает mathgen + Surprise3D.
4. **Общего web-edu** — fineweb-edu брали малыми срезами (25 МБ текста за прогон).

## 2. Проверка доступов (факты, 2026-12-04)

- `project-numina/NuminaMath-CoT` — gated, **доступ с токеном подтверждён**; train 859 494 строк, 2.48 ГБ, 5 шардов `data/train-0000{0..4}-of-00005.parquet`; поля `source, problem, solution, messages`; Apache-2.0.
- `nvidia/OpenMathInstruct-2` — gated, **доступ подтверждён**; train 13.97M строк (15.4 ГБ, 32 шарда) + готовые срезы `train_1M` (3 файла, 1.34 ГБ), `train_2M` (6 файлов, 2.7 ГБ), `train_5M` (14 файлов, 6.5 ГБ); поля `problem, generated_solution, expected_answer, problem_source`; CC-BY-4.0.
- `HuggingFaceTB/finemath` — публичный; конфиги `finemath-3plus/4plus`, `infiwebmath-3plus/4plus`; `finemath-4plus`: 6.7M доков, 36.3 ГБ, 64 шарда `finemath-4plus/train-XXXXX-of-00064.parquet`; поля `text, url, score, int_score, token_count, char_count, content_mime_type`; ODC-BY.
- `open-web-math/open-web-math` — публичный; 114 шардов `data/train-XXXXX-of-00114-<hash>.parquet` по ~236–245 МБ (имена с хешем получены через API, напр. `train-00001-of-00114-e32fc2813a15f61c.parquet`); ODC-BY.
- `hhllzz/surprise-3d` — публичный; 2 файла `surprise-3d-train.json` (179 974 строк, 28.7 МБ) + `surprise-3d-val.json` (10 198, 1.7 МБ); MIT; поля `object_id[], object_name[], description (=вопрос), scene_id, question_type, reference_id`.
- Gated-репо без токена вернут 401 — с токеном из env всё ок.

## 3. Противоречие, которое надо явно зафиксировать: InternSpatial

`Yeshenglong/InternSpatial` — **CC-BY-ND 4.0**, 1 569 800 примеров (parquet, поле `conversations` + `image` binary, 673 ГБ), modality помечена как text. По нашей политике ND-лицензии — research-only, **в обучающий корпус не кладём**. Это самый большой найденный text-only spatial QA (12M заявлено, по факту 1.57M строк в HF-версии). **Рекомендация:** используем как **offline benchmark/ablation** (eval на сэмпле 1–2K вопросов, без записи в корпус), а в train — Surprise3D (MIT) + mathgen. Если владелец сменит лицензию на permissive — пересмотрим.

## 4. Идеальный целевой корпус проекта (не занижен под локальное железо)

Заказчик: данные подбираем **по полезности для проекта, с избытком** — железо (облако, этапы) подстраиваем на этапе обучения, а не наоборот. Локальная RTX 4060 Ti (~2300 ток/с) используем только для ближайшего транша (fresh3); дальше — облачные прогоны.

**Целевой объём: ~1.2B токенов** = Chinchilla-оптимум для 58M параметров (20 × 58M ≈ 1.16B). Это «идеальный» корпус; осваиваем поэтапно (§4.2), не всё сразу.

### 4.1 Состав и абсолютные объёмы идеального корпуса (1.2B токенов)

| Класс | Источники (сколько реально доступно) | Берём в корпус | Токенов | Доля |
|---|---|---|---|---|
| Общий образовательный web | FineWeb-Edu sample-10BT (~10B токенов всего в sample) | ~1.4B сырых → после int_score≥4 и дедупа | **336M** | 28% |
| Web-математика | OpenWebMath все 114 шардов (~27 ГБ сырых); FineMath-4+ все 64 шарда (36 ГБ, int_score≥4 проходит ~10–15%) | ~55 ГБ сырых → фильтры | **264M** | 22% |
| Math CoT QA | NuminaMath-CoT целиком (860K задач, ~2.5 ГБ, после max-2048 дропа ~550M токенов); OpenMathInstruct-2 целиком 14M задач (15.4 ГБ, есть срезы 1M/2M/5M) | Numina ~40% сэмпл + OMI-2 train_5M сэмпл | **240M** | 20% |
| **Spatial text QA** | Surprise3D целиком (190K, 7M токенов) + RealMobility-117K текстовые метаданные (index.csv: 117K объектов, размеры/масса/joints — **только если подтвердится лицензия**) + новые text-only spatial по мере выхода + наш расширенный spatial-генератор | **120M** | 10% |
| **mathgen** (синтетика) | без потолка — генерируем сколько надо | **1.6M задач** × ~90 токенов (с новыми категориями §7) | **144M** | 12% |
| Web3D/техдоки + arXiv-тексты по 3D | MDN/three.js/Blender/OpenCV/glTF + arXiv LaTeX-источники по camera/projection/3D geometry (CC-BY) | **60M** | 5% |
| Резерв | новые источники 2026–2027 гг. | **36M** | 3% |
| **Итого** | | | **~1.2B** | 100% |

**Сырой кэш «с избытком»** (скачать целиком, фильтровать уже при сборке корпуса): OWM 27 ГБ + finemath-4plus 36 ГБ + OMI-2 15.4 ГБ + Numina 1.24 ГБ + fineweb-edu ~20 ГБ (несколько файлов sample-10BT) + Surprise3D 30 МБ + web3d ~50 МБ ≈ **~100 ГБ** — помещается в свободные 316 ГБ.

### 4.2 Поэтапное освоение (железо подстраиваем, данные не режем)

| Этап | Прогоны | Cumulative токенов | Что осваиваем | Где учим |
|---|---|---|---|---|
| Stage 1 | fresh1 (96M, сделан) + fresh2 (78M, сделан) + **fresh3 (~120M, ближайший)** | **~294M** | состав §5 | локальная 4060 Ti (fresh3 ≈ 15 ч при 2300 ток/с) |
| Stage 2 | fresh4–fresh6 | **~600M** | +finemath-4plus все 64 шарда, +OMI-2 train_5M, +OWM 30–60 шардов, +fineweb-edu 150M, +mathgen 500K, +web3d/arXiv 20M | облако (напр. 4–8×A100/H100): 300M токенов — дни, не месяцы |
| Stage 3 | fresh7–fresh12 | **~1.2B (цель)** | добираем остаток: OWM целиком, OMI-2 целиком, Numina целиком, fineweb-edu 336M, mathgen 1.6M задач, spatial 120M | облако; полный прогон 1.2B на 8×H100 для 58M модели — порядка суток чистого времени, плюс чекпоинты/ablation |
| Stage 4 (опц.) | repetition / upsample | до ~1.5B | 1–2 прохода по качественному подмножеству (finemath top + mathgen + spatial QA) + vision-датасеты (CLEVR CC-BY-4.0, COCO/VisualGenome по SPEC §7.3), когда откроем vision | облако |

Оценка: на одной 4060 Ti 1.2B заняло бы ~145 дней непрерывно (нереально, SPEC §13.3); на облаке 8×H100/A100 (эффективно сотни K tok/s для 58M модели) полный корпус осваивается за дни — поэтому данные заготавливаем сразу с избытком.

### 4.3 Идеальное соотношение целевого корпуса (в % токенов) — то же, что и для fresh3

| Класс | Доля | Почему |
|---|---|---|
| Общий образовательный web (fineweb-edu и др.) | **28%** | языковая база, рассуждение, "здравый смысл"; самый большой и дешёвый источник |
| Web-математика (open-web-math + finemath-4+) | **22%** | плотность математических рассуждений в "диком" тексте; finemath-4+ — отфильтрованный top |
| Math CoT QA (NuminaMath + OpenMathInstruct-2) | **20%** | учит пошаговому решению; 2 независимых источника, разный стиль решений |
| **Spatial text QA** (Surprise3D + новые text-only spatial + spatial-генератор) | **10%** | прямая цель проекта; внешних text-only данных мало, докручиваем генератором |
| **mathgen** (синтетика) | **12%** | единственный источник с гарантированно верными ответами и пространственными категориями; потолок ~15%, выше риск шаблонного языка |
| Web3D/техдоки/arXiv-3D | **5%** | "словарь" концептов 3D-графики текстом |
| Резерв | **3%** | гибкость под новые 2026–2027 источники |

## 5. fresh3 конкретно: ближайший транш (~120M токенов ≈ 15 ч локально)

Это **первый транш** из §4 (Stage 1), собранный под один локальный прогон; все источники ниже в Stage 2–3 берём в полном объёме (§4.1). Пропорции fresh3 = пропорции целевого корпуса (§4.3).

| Источник | Документов (после фильтров) | Токенов | Доля | Шаблон текста |
|---|---|---|---|---|
| fineweb-edu, новый срез (int_score ≥ 4, ≥200 симв., бюджет 120 МБ текста) | ~25K | 30M | 25% | как есть, `source:"fineweb_edu"` |
| open-web-math, шарды 1–5 (бюджет 55 МБ текста) + finemath-4plus, шарды 0–3 (int_score ≥ 4, бюджет 60 МБ) | ~15K + ~12K | 28M | 23% | как есть, `source:"openwebmath"` / `"finemath4plus"` |
| NuminaMath-CoT, сэмпл ~20K, **дроп `source` содержащих `aime`/`amc`**, длина 50–2048 токенов | ~20K | 14M | 12% | `Problem: …\nSolution:\n  - шаг…\nAnswer: …` (поля problem/solution; solution уже CoT) |
| OpenMathInstruct-2 train_1M, сэмпл ~25K, длина 50–2048 токенов | ~25K | 8M | 7% | `Problem: {problem}\nSolution:\n{generated_solution}\nAnswer: {expected_answer}` |
| **Surprise3D** целиком (train+val) | 190K | 7M | 6% | `Scene objects: bottle, bottle, sink, …\nQuestion: Which objects can be used to store liquids?\nAnswer: bottle, bottle, …` (description→Question, object_name→Answer; валидация: answer ⊆ object_name) |
| **mathgen**, 250K задач, seed 777, новые веса (§7) | 250K | 20M | 17% | существующий формат `Условие…`→ англ.: `Problem: …\nSolution:\n  - …\nAnswer: …` (mathgen уже англ., см. шаблоны) |
| web3d-доки, расширенные (MDN camera/projection, three.js, glTF spec, OpenCV calib3d, Blender) | ~200 страниц | 3M | 2% | как есть, `source:"web3d_docs"` |
| Резерв: доп. срез open-web-math / fineweb | — | 10M | 8% | как есть |
| **Итого** | ~530K документов | **~120M** | 100% | |

Обоснование цифр: 2300 ток/с × 15 ч = 124M — берём 120M с запасом. Почему spatial-QA внешних только 6%: публичных text-only spatial QA промышленного размера не существует (все крупные — image-based: SPAR-7M 100% `<image>`, SAT, SpatialCorpus multimodal), поэтому spatial покрываем mathgen (17%) + Surprise3D (6%) + web3d (2%) + web-math с геометрией. CoT 19% — чтобы модель училась рассуждать, а не только читать формулы. Web 48% — языковая база не должна проседать.

## 6. Форматы перегонки (все jsonl `{"text","source"}`)

- **QA/CoT →** `Problem: <q>\nSolution:\n<шаги>\nAnswer: <a>` — единый шаблон для Numina, OMI-2, mathgen (у mathgen уже такой).
- **Surprise3D →** scene-объекты списком + Question/Answer (см. выше). Фильтры: len(answer objects) ≥ 1, все answer-имена ∈ object_name сцены, 50 ≤ len ≤ 2048 токенов.
- **web-тексты** — как есть; фильтры: UTF-8 strict, ≥200 символов, дедуп по FNV-1a от нормализованного текста (пробелы/регистр), для больших объёмов — minhash LSH (Jaccard ≥ 0.8 → дубль).
- **Длина:** min 50 токенов (дропаем), max 2048 (для CoT — дропаем целиком, не режем: обрезка ломает хвост `Answer:`; для web-текстов — можно chunk по 2048).

## 7. Мнение по нашему генератору mathgen

Текущее (mod.rs): 6 категорий, веса Vectors .20 / Trig .15 / LinAlg .15 / Planimetry .15 / Stereometry .15 / Graphics3D .20; 30 шаблонов; ответы проверяемые (Rational точные / f64 с допуском) — это правильно, оставляем.

**Рекомендуемые веса под цель "понимание пространства" (fresh3):**

| Категория | Было | Стало | Почему |
|---|---|---|---|
| Graphics3D | 0.20 | **0.35** | ядро цели: матрицы поворота, однородные координаты, проекция, интринсики камеры, кватернионы |
| Stereometry | 0.15 | **0.20** | объёмы, диагонали, расстояния в 3D |
| Planimetry | 0.15 | **0.15** | база: площади, подобие, шнуровка |
| LinearAlgebra | 0.15 | **0.15** | det/inverse/solve — инструмент для 3D |
| Vectors | 0.20 | **0.10** | dot/cross/norm — нужны, но базово; часть уйдёт в spatial relations |
| Trigonometry | 0.15 | **0.05** | наименее "пространственная"; оставить sin/cos/tan углов и закон косинусов |

**Добавить kinds (по приоритету):**
1. `Graphics3D::FrustumTest` — точка внутри frustum камеры (|x| ≤ z·tan(fovX/2), |y| ≤ z·tan(fovY/2), near ≤ z ≤ far); `FovX_from_FovY` (aspect ratio).
2. `Graphics3D::RayBox` — пересечение луча с AABB (slab method, t_min/t_max, целые коэффициенты → точный Rational).
3. `Graphics3D::LookAt` — матрица вида по eye/target/up; `OrthoProjection` (параллельная проекция, z→глубина).
4. `Graphics3D::DepthOrder` — кто из точек ближе к камере (сравнение z), `ProjectBBox` — 2D bbox проекции 3D-бокса (min/max по 8 вершинам).
5. Новая категория **`SpatialRelations`**: дан список объектов с координатами (x,y,z) → вопросы `left_of/right_of/above/below/behind/in front of/between`, `nearest to point P`, `count within radius r` — с целыми координатами ответы точные.
6. Новая категория **`GridNav`** (GSU-style, arXiv:2603.17333): сетка W×H с препятствиями, агент (позиция + направление), команды turn left/right/move forward → "где агент после команд", "что на клетке (x,y)", "проходим ли путь" — text-only navigation, embodied frames of reference.
7. `Stereometry::PointPlaneDist` — расстояние точка–плоскость (целые коэффициенты плоскости → точная дробь); `ShapeFromCoords` — по списку вершин сказать "это куб / пирамида / тетраэдр" (по числу вершин/рёбер).

**Убрать или понизить:** `TrigKind::DegToRad` (тривиальная подстановка), `Pythagoras`, `PlaneKind::CircleArea`, `SolidKind::SphereVolume/ConeVolume` — чистая формульная память, пространственного вывода почти нет; заменить на отношения и расстояния.

**Доля синтетики:** в целевом корпусе **10–12%**, в fresh3 допустимо **17%** (внешних spatial QA мало). Никогда выше ~20%: 30 шаблонов → риск выучить шаблонные формулировки; mitigations — вариативность шаблонов, перефразы, микс с реальными QA (Numina/OMI-2/Surprise3D). В fresh1 было 31% — это выше потолка, в fresh2 снизили до 11%, в fresh3 держим 17% с новым упором категорий.

## 8. План скачивания

Всё в `/tmp/hf_datasets/<имя>/`, сырые parquet/json. Сеть ~2 МБ/с к CDN HF локально (в облаке — быстрее).

### 8.0 Stage 0: заготовка сырого кэша «с избытком» (один раз, ~100 ГБ, диск позволяет — свободно 316 ГБ)

Качаем датасеты **целиком**, фильтры применяем только при сборке корпуса (этапы §4.2):

| Что | Объём сырой | Команда (схема) |
|---|---|---|
| OpenWebMath все 114 шардов | ~27 ГБ | `curl -sL -o data/train-XXXXX-of-00114-<hash>.parquet https://huggingface.co/datasets/open-web-math/open-web-math/resolve/main/data/…` (имена с хешами — через `/api/datasets/open-web-math/open-web-math`) |
| FineMath-4+ все 64 шарда | ~36 ГБ | `…/HuggingFaceTB/finemath/resolve/main/finemath-4plus/train-XXXXX-of-00064.parquet` |
| OpenMathInstruct-2 целиком (32 шарда) | ~15.4 ГБ | gated, `-H "Authorization: Bearer $HF_TOKEN"`, `…/nvidia/OpenMathInstruct-2/resolve/main/data/train-XXXXX-of-00032.parquet` |
| NuminaMath-CoT целиком (5 шардов) | ~1.24 ГБ | gated, токен, `…/project-numina/NuminaMath-CoT/resolve/main/data/train-XXXXX-of-00005.parquet` |
| FineWeb-Edu sample-10BT, первые ~10 файлов | ~21 ГБ | публичный, `…/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_0000X.parquet` (или range-читать как в fresh1) |
| Surprise3D целиком | 30 МБ | публичный MIT, 2 json |
| Web3D-доки + arXiv-3D тексты | ~50 МБ | curl |

При 2 МБ/с: ~100 ГБ ≈ 14 ч в фоне (можно параллелить 4–8 потоками по range/shard'ам — ранее держали ~2 МБ/с суммарно на CDN). На облачном этапе — часы.

### 8.1 fresh3: порядок для ближайшего прогона (маленькое и критичное — первым)

| Шаг | Что | Команда (схема) | Объём | Время при 2 МБ/с | Куда |
|---|---|---|---|---|---|
| 1 | Surprise3D (публичный, MIT) | `curl -sL -o surprise-3d-train.json https://huggingface.co/datasets/hhllzz/surprise-3d/resolve/main/surprise-3d-train.json` (+ `-val.json`) | 30 МБ | ~15 с | `/tmp/hf_datasets/surprise3d/` |
| 2 | NuminaMath-CoT (gated, токен) | `curl -sL -H "Authorization: Bearer $HF_TOKEN" -o train-0000X.parquet https://huggingface.co/datasets/project-numina/NuminaMath-CoT/resolve/main/data/train-0000X-of-00005.parquet` (X=0..4) | 1.24 ГБ (5 шардов) | ~10 мин | `/tmp/hf_datasets/numina/` |
| 3 | OpenMathInstruct-2 train_1M (gated, токен) | `…/nvidia/OpenMathInstruct-2/resolve/main/data/train_1M-0000{0,1,2}-of-00003.parquet` | 1.34 ГБ | ~11 мин | `/tmp/hf_datasets/omi2/` |
| 4 | FineMath-4+ шарды 0–3 (публичный) | `…/HuggingFaceTB/finemath/resolve/main/finemath-4plus/train-0000{0..3}-of-00064.parquet` | ~2.3 ГБ (или range-читать по row-group, бюджет 60 МБ текста) | ~19 мин (или ~5 мин range) | `/tmp/hf_datasets/finemath4plus/` |
| 5 | OpenWebMath шарды 1–5 (публичный) | `…/open-web-math/open-web-math/resolve/main/data/train-0000{1..5}-of-00114-<hash>.parquet` (хеши из API, напр. `train-00001-of-00114-e32fc2813a15f61c.parquet`) | ~1.2 ГБ (или range, бюджет 55 МБ) | ~10 мин | `/tmp/hf_datasets/owm/` |
| 6 | FineWeb-Edu новый срез (публичный) | как в fresh1: seekable range-чтение `sample/10BT/*.parquet`, колонки `text,int_score`, фильтр `int_score>=4`, бюджет 120 МБ текста | ~900 МБ просмотрено | ~30–40 мин | `/tmp/hf_datasets/fineweb/` (только извлечённый jsonl) |
| 7 | Web3D-доки | `curl` текстовых страниц MDN WebGL (camera, projection, matrices), three.js docs, glTF 2.0 spec, OpenCV calib3d, Blender manual (CC-BY-SA/MIT/Apache) → сразу в jsonl | ~3 МБ | минуты | `data/corpus-fresh3/web3d_docs2.jsonl` |
| 8 | mathgen 250K, seed 777, новые веса | `cargo run --release -p si-cli -- …` (mathgen в prepare-data) | генерация локально, секунды | — | через prepare-data |

**Парсинг parquet → jsonl** (в системе нет pip/pyarrow, есть `uv`):

```bash
uv run --with pyarrow python3 extract.py /tmp/hf_datasets/numina/train-00000-of-00005.parquet \
  --out data/corpus-fresh3/numina.jsonl --source numina \
  --fields problem,solution --template cot --min-tokens 50 --max-tokens 2048 --token-budget 14000000
```

`extract.py` пишем один раз: читает parquet по row-group батчами (pyarrow), применяет фильтры
(длина, дедуп FNV, source-фильтры), считает токены через наш tokenizer.json, останавливается по бюджету токенов, пишет `{"text","source"}`.
Готовые данные: `si prepare-data --corpus data/corpus-fresh3 --out runs/fresh3/data`.

Суммарно качаем ~6.3 ГБ сырых → после фильтров ~120M токенов (~480 МБ текста).

## 9. Риски

1. **Decontamination.** Наши eval-бенчи: GSU, MathSpatial-Bench, SpatialScore, SPAR-Bench, Real-3DQA, SAT val/test, ViewSpatial, MindCube — **только eval, никогда в train**. Запрещённые датасеты (GSM8K, MATH, AIME, MATH-500, GSM1k, OlympiadBench) не качаем. NuminaMath содержит `source` с `amc_aime` — **дропаем эти строки из train**. OMI-2 имеет `problem_source` (gsm8k/math train-seed) — при нашей внутренней eval (val ppl) это ок; если будем мерить на GSM8K/MATH test — фильтруем `problem_source ∈ {gsm8k, math}`.
2. **Дубли.** Внутри fresh3 — дедуп FNV по нормализованному тексту; для больших web-объёмов — minhash LSH (Jaccard ≥ 0.8). Дубли с fresh1/2 допустимы (continuation training), но не более 1 прохода.
3. **Шум разметки.** OMI-2 `generated_solution` — решения от Llama-3.1-405B, ~5–10% с ошибками; дёшевой верификации нет — mitig: эвристики (есть `Answer`, длина в пределах, expected_answer непустой) + наш mathgen остаётся "чистым" ядром. Surprise3D: валидируем answer ⊆ object_name сцены, дропаем пустые.
4. **Длинные документы.** max_seq 2048 / min 50 токенов: CoT-длиннее 2048 **дропаем** (не режем — ломается хвост), web-тексты можно chunk'ать по 2048. По meta fresh1/fresh2: dropped 14.6K/4.2K документов — фильтры уже работают.
5. **Лицензии.** NC/ND (MathSpatial, InternSpatial, Spatial-DISE, PhysResponse, EmbodiedMemoryBench, MathPile, Scratchapixel) — не в корпус. Без license tag (Geo170K, RealMobility, SpatialCorpus haoningwu, ScanQA) — research-only, не в корпус без письменного разрешения. В корпусе только ODC-BY / Apache-2.0 / CC-BY-4.0 / MIT / CC-BY-SA (web3d-доки, с атрибуцией в README).
6. **Дисбаланс.** mathgen 17% при 30 шаблонах — следить, чтобы модель не начинала отвечать "шаблоном"; kontrolный сэмпл после fresh3 (100 ручных проверок ответов модели).

## 10. Чек-лист: что качать первым

**Stage 0 (фон, «с избытком»):**
- [ ] 0a. OpenWebMath все 114 шардов (~27 ГБ) → `/tmp/hf_datasets/owm_full/`
- [ ] 0b. FineMath-4+ все 64 шарда (~36 ГБ) → `/tmp/hf_datasets/finemath4plus_full/`
- [ ] 0c. OpenMathInstruct-2 целиком, 32 шарда (~15.4 ГБ, gated+токен) → `/tmp/hf_datasets/omi2_full/`
- [ ] 0d. NuminaMath-CoT целиком, 5 шардов (~1.24 ГБ, gated+токен) → `/tmp/hf_datasets/numina_full/`
- [ ] 0e. FineWeb-Edu sample-10BT ~10 файлов (~21 ГБ) → `/tmp/hf_datasets/fineweb_full/`

**fresh3 (первым, маленькое/критичное):**
- [ ] 1. `hhllzz/surprise-3d` — 2 json, 30 МБ, MIT, публичный — **сегодня, первым** (единственный внешний spatial QA).
- [ ] 2. `project-numina/NuminaMath-CoT` — 5 шардов, 1.24 ГБ, gated (токен из env), Apache-2.0.
- [ ] 3. `nvidia/OpenMathInstruct-2` срез `train_1M` — 3 файла, 1.34 ГБ, gated, CC-BY-4.0.
- [ ] 4. `HuggingFaceTB/finemath` cfg `finemath-4plus`, шарды 0–3 — публичный, ODC-BY (range-читать по row-group).
- [ ] 5. `open-web-math/open-web-math` шарды 1–5 — публичный, ODC-BY.
- [ ] 6. FineWeb-Edu новый срез через range-чтение (int_score ≥ 4, бюджет 120 МБ).
- [ ] 7. Web3D-доки (MDN/three.js/glTF/OpenCV/Blender) — curl, атрибуция в README.
- [ ] 8. mathgen: новый вес категорий (§7) + новые kinds (FrustumTest, RayBox, LookAt, SpatialRelations, GridNav) → 250K задач, seed 777.
- [ ] 9. `extract.py` (pyarrow через `uv run --with pyarrow`): фильтры 50–2048 токенов, дедуп FNV, source-дроп aime/amc, budget по токенам на источник.
- [ ] 10. `mkdir -p data/corpus-fresh3`, сложить jsonl, `si prepare-data` → `runs/fresh3/data`, проверить meta.json (цель ~120M токенов).
- [ ] 11. Eval-резерв (не в train!): GSU (arXiv:2603.17333), Real-3DQA (CC-BY-4.0 text), сэмпл InternSpatial (ND — только offline-оценка).
