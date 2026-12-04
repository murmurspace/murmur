# План v4: роадмап Text → Vision → Text+Vision glue → RL (утверждён заказчиком)

Дата: 2026-12-04. Развивает `docs/plans/model-data-plan-v3.md` (модель **~1.75B**, текстовый корпус **35B токенов**).
Не коммитить. Токен — только в env. Английский only. Decontamination-чёрный список прежний.

Архитектура (из `rust/crates/si-core/src/config.rs`, пресет `research()`): SigLIP-2 base patch16-512
(**~91M, заморожен**, `freeze_encoder: true`) + обучаемый projector (pixel_shuffle 2, hidden 1024)
+ text core. В пресете 1.75B: encoder 91M frozen, обучаем text ~1.66B + projector ~8M.
Image tokens: 512px / patch16 = 32×32 = 1024 patches → pixel_shuffle 2 → **256 image tokens** на картинку.

---

## 0. Резюме

| Этап | Что учим | Данные | Токенов | 8×H100 часы | Бюджет |
|---|---|---|---|---|---|
| 1. Text (fresh1-3 → Stage 2) | text core 1.75B с нуля | 35B корпус (v3 §2.1) | 35B | 224–598 | **$2475–6599** |
| 1a. fresh3 (ближайший) | 58M × 120M, sanity | v3 §3 | 0.12B | локально ~15 ч | $0 |
| 2. Vision alignment | projector + **последние 4 слоя SigLIP-2** (разморозка), text core заморожен/low-lr | CLEVR (CC-BY-4.0, 100K img / ~853K QA) + CLEVR-Math (CC-BY-4.0, ~300K) + COCO Captions + Visual Genome 30–60K + **наши Blender-сцены** (data/scenes-pilot, 10K→150K, ground truth) | ~1.2B | 8–21 | $85–226 |
| 3. Text+Vision glue | text core + projector; encoder полностью заморожен | Geometry3K train (MIT, 2101), GeoQA train (Apache-2.0, ~2K), MechVQA (Apache-2.0, 13.5K), **CLEVR/CLEVR-Math QA**, + **наши синтетические image+text+question** (рендеры mathgen/spatialgen + Blender QA) — целим **2M примеров** | ~0.9B | 6–15 | $64–170 |
| 4. RL (RLVR/GRPO) | вся модель (policy), ref = frozen copy | верифицируемые задачи: mathgen/spatialgen (бесконечные) + Numina/OMI-2 train (без aime/amc/gsm/math-source) + Blender-QA для vision | эквив. ~1.5B | 10–26 | $106–283 |
| **ИТОГО (облако)** | | | | **~10–28 дней на 8×H100** | **≈ $2.7K–7.3K** |

---

## 1. Vision-этап (этап 2 роадмапа)

### 1.1 Учить ли vision tower с нуля?

**Нет.** Рекомендация под 1.75B total: **разморозка последних 4 слоёв SigLIP-2 (из 12) + projector**, остальной encoder заморожен. Обоснование: SigLIP-2 уже знает объекты/отношения; spatial-пробел закрывается на наших синтетических сценах с ground truth; полное обучение encoder с нуля (~91M) на 8×H100 возможно, но дороже и для spatial не даёт выигрыша над pretrained+LoRA-style разморозкой. Если после Stage 2 качество по 3D-сценам будет низким — then разморозить ещё 4 слоя или добавить LoRA (rank 16–32) на encoder.

### 1.2 Датасеты чистого vision-этапа (train) — проверено через HF API 2026-12-04

| Датасет | HF | Лицензия | Объём | Что берём |
|---|---|---|---|---|
| CLEVR | `HuggingFaceM4/clevr`, `laion/clevr-webdataset`, `dali-does/clevr-math` (CC-BY-4.0) | **CC-BY-4.0** ✅ | 100K images, 70k train, ~853K unique QA (CLEVR); CLEVR-Math ~300K | все train: image + question + answer + scene graph (координаты!) — идеален для spatial |
| COCO Captions | HF mirrors | CC-BY-4.0 (images CC) | ~1.03M captions | captions (image→text выравнивание) |
| Visual Genome | HF mirrors | custom (academic, permissive-ish) — SPEC §7.3 допускает 30–60K | 108K images, region descriptions + отношения | 30–60K отобранных (отношения/позиции) |
| **Наши Blender-сцены** | `data/scenes-pilot/` (валидировано, rejected=0) + gen-data до 150K сцен | наш код ✅ | 10K→150K сцен, ground truth: координаты, камера, depth, masks | рендеры + QA (счёт, расстояния, отношения, "что ближе") с верифицируемыми ответами |
| VSR / AI2D | HF (`chauhanik/ai2d-diagram-dataset` и др.) | mixed | 65 типов spatial relations; 5K diagrams | по возможности, license check на месте |

**Eval-only (vision):** MathVista `AI4Math/MathVista` (CC-BY-SA-4.0, testmini 1000 / test 5141), MechVQA test, MMScan, MathSpatial-Bench (NC-SA), SPAR-Bench, SpatialScore, ViewSpatial.

## 2. Text+Vision glue-этап (этап 3)

**Объём: целим 2M примеров (оптимум 1–5M; больше — риск переобучения на малых реальных датасетах, наш синтетик покрывает остальное).**

Состав glue (image + text + question, верифицируемый ответ где возможно):

| Источник | Лицензия | Кол-во | Примечание |
|---|---|---|---|
| Geometry3K train | MIT (`hiyouga/geometry3k`: 2101 train, images+problem+answer) | 2.1K | реальные геометрические задачи image+text — ядро glue |
| GeoQA train | Apache-2.0 (`yiqingliang/geoqav-problems-dataset`: 1969, image+problem+solution) | 2K | + cot-step версии |
| MechVQA train | Apache-2.0 (`XiaofengAlg/MechVQA`, 13.5K QA / 3.4K images) | ~10K | механика по картинкам |
| CLEVR / CLEVR-Math | CC-BY-4.0 | ~1.1M QA | scene-graph верификация |
| **Наши синтетические** | наш код | ~0.9M | рендеры геометрических задач из mathgen/spatialgen (условие → рендер диаграммы/сцены → вопрос → ответ, верификация нашим solve) + Blender-сцены 150K × 5 QA |
| UniGeo/Geo170K, IconQA | нет license / CC-BY-NC-SA | ❌ | research/eval only |

**Формат промпта (glue):** image tokens в начало (prefix, как в конфиге `prefix: true`):
```
<256 image tokens>
Problem: <текст условия с картинкой>
Question: <вопрос>
Solution:
  - <шаги>
Answer: <ответ>
```
Токен `<image>` раскрывается энкодером; projector маппит 256 patch-токенов в d_model. На glue заморожен **encoder полностью**; учим text core + projector.

## 3. RL-этап (этап 4, RLVR)

- **Алгоритм:** GRPO (arXiv:2402.03300, как в DeepSeek-R1), 8 rollouts/prompt, генерация до 512–1024 токенов, advantage нормализован по группе, KL к ref (β=0.04), reward = **верифицируемая правильность**.
- **Верификатор:** наш `mathgen verify` (точные Rational/f64) для синтетики + SymPy/math-verify (HF Math-Verify) для Numina/OMI-2 ответов; для vision-задач — точный match с ground truth сцены.
- **Env/датасеты (train):** mathgen/spatialgen (бесконечный поток верифицируемых задач — основной env), NuminaMath-CoT train minus aime/amc (Apache-2.0), OMI-2 train_5M (CC-BY-4.0), Blender-QA (наши сцены). **Eval-бенчи — только для оценки**, никогда в RL-train.
- **Объём:** ~20K prompts × 8 rollouts ≈ 160K генераций/итерация; 50–100 итераций ≈ 64M токенов генерации + столько же на update → эквивалент ~1.5B токенов compute → **10–26 ч на 8×H100, $106–283**.
- **Стабильность для 1.75B:** GRPO на 1.75B стабилен (стандартная зона); следим за KL/entropy collapse, клиппинг 0.2, reward-hacking контролируем верификатором (у нас ответы машиночитаемые — награда честная).
- **Text-only петля:** prompt = `Problem: …` из mathgen → 8 samples → verify → GRPO update → чекпоинт каждые N.
- **Text+vision петля:** prompt = image tokens + `Question: …` (Blender-QA, CLEVR-QA, Geometry3K train) → генерация → match с ground truth → GRPO. Vision encoder заморожен, RL идёт по text+projector.

## 4. Staging и итоговый бюджет (8×H100, $1.38/ч/карта; tok/s суммарно 16.3K–43.4K для 1.75B)

| Stage | содержание | tok | часы 8×H100 | деньги |
|---|---|---|---|---|
| 0. Data prep | кэш ~150 ГБ + рендер Blender 150K сцен | — | локально | $0 |
| 1a. fresh3 | 58M × 120M (text sanity) | 0.12B | 15 ч локально | $0 |
| 1b. Text pretrain | 1.75B × 35B | 35B | 224–598 | $2475–6599 |
| 2. Vision alignment | projector + 4 слоя SigLIP | 1.2B | 8–21 | $85–226 |
| 3. Glue | 1.75B × 2M image+text QA | 0.9B | 6–15 | $64–170 |
| 4. RLVR | GRPO 20K prompts × 8 × 50–100 iter | ~1.5B эквив. | 10–26 | $106–283 |
| **ИТОГО** | | **~38B** | **~10–28 дней** | **≈ $2.7K–7.3K** (медиана ~$5K) |

Все stage — spot-инстансы с checkpoint/resume (обязательно). DDP обязателен до Stage 1b (v2 §4.2).

## 5. Лицензии/доступ: итоговые списки (дополнение к v3)

**Vision train:** CLEVR/CLEVR-Math (CC-BY-4.0), COCO Captions, Visual Genome subset (per SPEC), наши Blender-сцены, Geometry3K (MIT), GeoQA (Apache-2.0), MechVQA (Apache-2.0).
**Vision eval only:** MathVista (CC-BY-SA), MechVQA test, MMScan, MathSpatial-Bench (NC-SA), SPAR-Bench, SpatialScore, ViewSpatial, GSU, SPACE (NC-ND), UniGeo/Geo170K (нет лицензии), IconQA (NC-SA).
**RL train:** mathgen/spatialgen (наш), Numina minus aime/amc (Apache-2.0), OMI-2 train_5M (CC-BY-4.0), Blender-QA (наш).
**RL eval:** чёрный список GSM8K/MATH/AIME/MATH-500/GSM1k/OlympiadBench (не качаем), + все eval-бенчи выше.

См. также обновлённый реестр `docs/datasets.md` (добавлены вижен/RL-источники).

## 6. Чек-лист v4

- [ ] DDP в si train; Stage 1b: 1.75B × 35B на 8×H100 ($2.5–6.6K).
- [ ] Blender-пайплайн: 10K → 150K сцен (headless), ground truth (координаты/камера/depth/masks), QA-генератор с верификацией.
- [ ] Vision stage: разморозить 4 верхних слоя SigLIP + projector; CLEVR/COCO/VG + Blender 1.2B токенов ($85–226).
- [ ] Glue: 2M image+text+QA (Geometry3K/GeoQA/MechVQA/CLEVR + синтетика), формат §2; encoder frozen ($64–170).
- [ ] RL: GRPO + наш verify/math-verify, 20K prompts × 8 rollouts, text-only петля → затем text+vision петля ($106–283).
- [ ] Eval после каждого stage: MathVista testmini, MechVQA, SPaRC test, GSU/SPACE когда доступны, + внутренняя val ppl.
