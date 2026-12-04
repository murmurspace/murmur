# Реестр датасетов

**Версия:** v1.1 · **Дата:** 2026-12-04 · **Статус:** названные источники, не список файлов в git
**Это перевод** [datasets.md](datasets.md) от 2026-12-04. При расхождении
верить английской версии.

`data/` в gitignore, кроме `data/README.md`. Ничего в таблицах ниже не является
файлом этого коммита, если строка прямо не говорит, что код есть. Пути — это
раскладка, которую ждут скрипты подготовки.

## Где файлы ожидаются

| Путь | Роль |
| --- | --- |
| `data/corpus/` | Текстовый корпус fresh1. Реестр называет `openwebmath.jsonl`, `openwebmath_2.jsonl`, `fineweb_edu.jsonl`. В git нет. |
| `data/corpus-fresh2/` | Корпус fresh2. Названо: копия базы плюс `fineweb_edu_en_2.jsonl` и `web3d_docs.jsonl`. В git нет. |
| `data/scenes-pilot/` | Раньше реестр называл это проверенным 3D-набором (`render_validation.json`, rejected=0). Каталога в git нет, поэтому результат проверки отсюда не подтвердить. |
| `runs/<run>/data/` | `tokens.bin`, `tokenizer.json`, `meta.json` от `si prepare-data`. В git нет. |
| `/tmp/finemath/`, `/tmp/hf_datasets/` | Локальная заметка автора реестра. Не часть репозитория. |

Строки корпуса — JSON-объекты с полем `text`. `si prepare-data` читает `text`
(`si-cli/src/commands/prepare_data/`).

## Прогоны, на которые указывают скрипты

| Прогон | Аргумент корпуса | Умолчание mathgen в скрипте |
| --- | --- | --- |
| `runs/fresh1` | `data/corpus` (`fresh1.sh`) | 350000 задач, seed 2031 |
| `runs/fresh2` | `data/corpus-fresh2` (`fresh2.sh`) | 100000 задач, seed 4242 |
| fresh3 | `data/corpus-fresh3` был следующим планом | скрипта с таким именем в `rust/scripts/` нет |

## Источники Hugging Face, которые называет реестр

Доступ и лицензия — запись реестра об этих датасетах. Для этой правки их
заново не скачивали.

| Датасет | Репозиторий | Лицензия | Доступ | Статус в реестре |
| --- | --- | --- | --- | --- |
| OpenWebMath | `open-web-math/open-web-math` | ODC-BY | публичный | назван как уже нарезанный в корпус (два среза). Файлов в git нет. |
| FineWeb-Edu (sample-10BT) | `HuggingFaceFW/fineweb-edu` | ODC-BY | публичный | назван как в корпусе, плюс `fineweb_edu_en_2`. Файлов в git нет. |
| FineMath-4+ | `HuggingFaceTB/finemath` config `finemath-4plus` | ODC-BY | публичный | 64 train-шарда. Реестр говорил, что 4 шарда лежали в `/tmp/finemath`. Путь вне git. |
| NuminaMath-CoT | `project-numina/NuminaMath-CoT` | Apache-2.0 | gated | 5 шардов. В git нет. |
| OpenMathInstruct-2 | `nvidia/OpenMathInstruct-2` | CC-BY-4.0 | gated | 32 шарда. В git нет. |
| FineWeb2-HQ rus_Cyrl | `epfml/FineWeb2-HQ` | ODC-BY плюс условия CC | публичный | **не используется**. ADR-0003: обучающий текст только английский. |
| stackv2_edu / peS2o | вне этого репозитория | permissive / open | публичный | реестр: не скачивали |

Веб-3D-текст, названный для `web3d_docs.jsonl`: MDN WebGL (CC-BY-SA), документация
three.js (MIT), Blender Manual (CC-BY-SA), OpenCV calib3d (Apache-2.0). Самого
jsonl в git нет.

## Скачивание

Токен кладётся в окружение. Значение в репозитории не хранится
(`.env.example`, `SECURITY.md`).

```bash
export HF_TOKEN=...
curl -sL -H "Authorization: Bearer $HF_TOKEN" \
  -o shard.parquet \
  "https://huggingface.co/datasets/<org>/<repo>/resolve/main/<path>.parquet"
```

Публичным датасетам токен не нужен. Заметка реестра про `uv` и pyarrow — про
локальную машину, не зависимость проекта.

Поля CoT, которые называет реестр: Numina `problem` / `solution`;
OpenMathInstruct-2 `problem` / `generated_solution` / `expected_answer`.

## Деконтаминация

Не скачивать и не класть рядом с обучающим корпусом: **GSM8K, MATH, AIME,
MATH-500, GSM1k, OlympiadBench** и производные. ADR-0004.

Лицензии NC в обучающий корпус не входят. Реестр называет
`common-pile/stackv2_edu` (частично CC-BY-NC-SA), MathPile (CC-BY-NC-SA),
Scratchapixel (CC-ND).

## Датасеты зрения (план, не журнал скачивания)

SPEC §7.3 и план v4 их называют. `si train` картинки не читает. Eval загрузит
локальный JSONL, если он есть (`si-eval` `load_benchmark`), и вернёт ошибку,
если его нет.

| Датасет | Репозиторий в реестре | Названная лицензия | Задуманное использование |
| --- | --- | --- | --- |
| CLEVR / CLEVR-Math | `HuggingFaceM4/clevr`, `laion/clevr-webdataset`, `dali-does/clevr-math` | CC-BY-4.0 | обучение, когда появится этап зрения |
| COCO Captions | зеркала HF | CC-BY-4.0 на содержимое | выравнивание подписей, позже |
| Visual Genome | зеркала HF | custom academic | подмножество 30–60K, позже |
| Geometry3K | `hiyouga/geometry3k` (MIT), `xyliu6/geometry3k` (Apache-2.0) | MIT / Apache-2.0 | позже |
| GeoQA | `yiqingliang/geoqav-problems-dataset`, `stzhao/MVR-GeoQA` | Apache-2.0 | позже |
| MechVQA | `XiaofengAlg/MechVQA` | Apache-2.0 | позже; SPEC называет 13 515 QA / 3 371 изображение |
| Сцены Blender | `si gen-data` пишет их локально | код проекта | код есть; сцен в git нет |
| MathVista | `AI4Math/MathVista` | CC-BY-SA-4.0 | только eval (реестр: testmini 1000 / test 5141) |
| MMScan | `rbler/MMScan-llava-form`, `3dllm/MMScan-beta` | смешанная | eval |
| UniGeo / Geo170K | `Luckyjhg/Geo170K` | не указана | только research/eval |
| IconQA | `lmms-lab-encoder/ICON-QA`, `tasksource/iconqa-text` | none / CC-BY-NC-SA | только research/eval (NC) |
| MathSpatial-Bench, SPAR-Bench, SpatialScore, ViewSpatial, GSU, SPACE | см. SPEC §7 | NC/ND или неизвестно | только eval |

## Источники RL (план)

| Источник | Лицензия | Задуманное использование |
| --- | --- | --- |
| mathgen + генератор сцен | код проекта | проверяемые награды. Проверяльщик mathgen в `si-data`. У GRPO нет CLI. |
| NuminaMath-CoT train, без `aime` / `amc` | Apache-2.0, gated | промпты. SymPy не подключён. |
| OpenMathInstruct-2 | CC-BY-4.0, gated | промпты |
| Blender QA | код проекта | `si train` это не читает |
| Eval-бенчи | — | не для обучения RL |
