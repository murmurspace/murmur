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
| stackv2_edu / peS2o | см. `~/repos/murmur-science/configs/data/base_mix_v0_1.toml` | permissive/open | публичные | пока не качали |

Web-3D текст (в `web3d_docs.jsonl`): MDN WebGL (CC-BY-SA), three.js docs (MIT),
Blender Manual (CC-BY-SA), OpenCV calib3d (Apache-2.0).

## Как качать (токен)

Токен лежит в `HF_TOKEN` (`~/.zshrc`, `~/.bashrc` — новые шеллы подхватят сами):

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
