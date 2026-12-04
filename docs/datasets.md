# Датасеты проекта: где лежат, откуда брать, как качать

Центральный реестр данных. Детали по каждому прогону — в `corpus*/README*.md` рядом.

## Где что хранится

| путь | что |
|---|---|
| `data/corpus/` | база текстового корпуса (fresh1): `openwebmath.jsonl`, `openwebmath_2.jsonl`, `fineweb_edu.jsonl` + `README.md` |
| `data/corpus-fresh2/` | корпус fresh2: копия базы + `fineweb_edu_en_2.jsonl` (новые доки fineweb-edu) + `web3d_docs.jsonl` + `README-fresh2.md` |
| `data/scenes-pilot/` | провалидированные 3D-сцены (гейт `render_validation.json`, rejected=0) |
| `runs/<run>/data/` | подготовленные данные прогона: `tokens.bin` + `tokenizer.json` + `meta.json` (sha256 в meta) |
| `/tmp/finemath/`, `/tmp/hf_datasets/` | **временный кэш** сырых parquet-шардов HF; скачивание остановлено по решению, не продолжать без команды |

Формат корпуса: jsonl, один документ на строку, `{"text": "…", "source": "…"}` —
`si prepare-data` читает поле `text`, остальное игнорирует.

## Маппинг прогонов

| прогон | корпус | mathgen |
|---|---|---|
| `runs/fresh1` | `data/corpus` | 350 000 задач, seed 2031 |
| `runs/fresh2` | `data/corpus-fresh2` | 100 000 задач, seed 4242 |
| следующий (fresh3) | `data/corpus-fresh3` (собирать из реестра ниже) | TBD |

## Источники (HuggingFace) и статус доступа

| датасет | репо | лицензия | доступ | статус |
|---|---|---|---|---|
| OpenWebMath | `open-web-math/open-web-math` | ODC-BY | публичный | в корпусе (2 среза) |
| FineWeb-Edu (sample-10BT) | `HuggingFaceFW/fineweb-edu` | ODC-BY | публичный | в корпусе + доп. срез `fineweb_edu_en_2` |
| FineMath-4+ | `HuggingFaceTB/finemath` (config `finemath-4plus`) | ODC-BY | публичный | 64 шарда `finemath-4plus/train-XXXXX-of-00064.parquet`; 4 шарда лежат в `/tmp/finemath` |
| NuminaMath-CoT | `project-numina/NuminaMath-CoT` | Apache-2.0 | **gated** — нужен токен | 5 шардов `data/train-XXXXX-of-00005.parquet`, ~1.2 ГБ |
| OpenMathInstruct-2 | `nvidia/OpenMathInstruct-2` | CC-BY-4.0 | **gated** — нужен токен | 32 шарда `data/train-XXXXX-of-00032.parquet`, ~12.6 ГБ (брать срез) |
| FineWeb2-HQ rus_Cyrl | `epfml/FineWeb2-HQ` | ODC-BY+CC terms | публичный | **не используем**: решено английский-only, без кириллицы |
| stackv2_edu / peS2o | см. локальный конфиг data-mix (вне репо) | permissive/open | публичные | пока не качали |

Web-3D текст (в `web3d_docs.jsonl`): MDN WebGL (CC-BY-SA), three.js docs (MIT),
Blender Manual (CC-BY-SA), OpenCV calib3d (Apache-2.0).

## Как качать (токен)

Экспортируйте токен в окружение — значение нигде в репо не хранится
(см. `.env.example` и `SECURITY.md`; в CI — через secret store): `export HF_TOKEN=...`

```bash
curl -sL -H "Authorization: Bearer $HF_TOKEN" \
  -o shard.parquet \
  "https://huggingface.co/datasets/<org>/<repo>/resolve/main/<path>.parquet"
```

Публичные датасеты качаются и без токена. Небольшие срезы удобно брать через
rows API: `https://datasets-server.huggingface.co/rows?dataset=<org>%2F<repo>&config=<cfg>&split=train&offset=N&length=100`.

Parquet → jsonl: `uv run --with pyarrow python3 extract.py …` (в системе нет pip/pyarrow,
`uv` есть). Поля CoT-датасетов: Numina — `problem`/`solution`; OpenMathInstruct-2 —
`problem`/`generated_solution`/`expected_answer`. Собирать в текст вида
`Условие: …\nРешение:\n…\nОтвет: …` (как наш mathgen).

## Decontamination (жёстко)

**GSM8K, MATH, AIME, MATH-500, GSM1k, OlympiadBench** и производные — не скачивать
и не класть на диск рядом с корпусом (оценкаなる неинформативной).

NC-лицензии — только research, в обучающий корпус не класть:
`common-pile/stackv2_edu` (CC-BY-NC-SA в части), MathPile (CC-BY-NC-SA), Scratchapixel (CC-ND).

## Вижен-датасеты (роадмап v4, этапы Vision / Text+Vision / RL) — проверено 2026-12-04

| датасет | репо | лицензия | доступ | статус для нас |
|---|---|---|---|---|
| CLEVR / CLEVR-Math | `HuggingFaceM4/clevr`, `laion/clevr-webdataset`, `dali-does/clevr-math` | CC-BY-4.0 | публичный | **train** (vision-этап + glue): 100K img, ~853K QA + scene graphs |
| COCO Captions | HF mirrors | CC-BY-4.0 (контент) | публичный | train (caption alignment) |
| Visual Genome | HF mirrors | custom academic | публичный | train subset 30–60K (отношения/позиции) по SPEC §7.3 |
| Geometry3K | `hiyouga/geometry3k` (MIT), `xyliu6/geometry3k` (Apache-2.0) | MIT / Apache-2.0 | публичный | **train** glue (2101 train, image+problem+answer); test — eval |
| GeoQA | `yiqingliang/geoqav-problems-dataset` (Apache-2.0), `stzhao/MVR-GeoQA` | Apache-2.0 | публичный / gated manual | train glue (~2K, image+problem+solution) |
| MechVQA | `XiaofengAlg/MechVQA` | Apache-2.0 | публичный | train glue (~10K) + test eval (13 515 QA / 3 371 img всего) |
| **наши Blender-сцены** | `data/scenes-pilot/` (валидировано) + gen-data до 150K | наш код | локально | train vision/glue/RL, ground truth (координаты, камера, depth, masks) |
| MathVista | `AI4Math/MathVista` | CC-BY-SA-4.0 | публичный | **eval only** (testmini 1000 / test 5141) |
| MMScan | `rbler/MMScan-llava-form` (CC-BY-4.0), `3dllm/MMScan-beta` | mixed | публичный | eval |
| UniGeo / Geo170K | `Luckyjhg/Geo170K` | не указана | публичный | research/eval only (нет лицензии) |
| IconQA | `lmms-lab-encoder/ICON-QA`, `tasksource/iconqa-text` | нет / CC-BY-NC-SA | публичный | research/eval only (NC) |
| MathSpatial-Bench, SPAR-Bench, SpatialScore, ViewSpatial, GSU, SPACE | см. выше | NC/ND/нет данных | — | **eval only** |

## RL-датасеты (роадмап v4, этап RLVR/GRPO)

| источник | лицензия | использование |
|---|---|---|
| mathgen + spatialgen (наш генератор) | наш код | основной RL env: бесконечные верифицируемые задачи, награда = `verify` |
| NuminaMath-CoT train minus `aime`/`amc` source | Apache-2.0 (gated, токен) | RL prompts, награда = math-verify/SymPy против `answer` |
| OpenMathInstruct-2 train_5M | CC-BY-4.0 (gated, токен) | RL prompts, награда против `expected_answer` |
| Blender-QA (наши сцены) | наш код | text+vision RL, награда = match с ground truth сцены |
| eval-бенчи (чёрный список + SPaRC test, MathVista, GSU, SPACE…) | — | только оценка, никогда в RL-train |
