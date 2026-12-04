# Воспроизводимость

**Версия:** v1.1 · **Дата:** 2026-12-04 · **Статус:** что есть в git и что только запись
**Это перевод** [reproducibility.md](reproducibility.md) от 2026-12-04.
При расхождении верить английской версии.

## Что можно собрать из этого репозитория

| Компонент | Пин | Файл |
| --- | --- | --- |
| Rust | канал 1.100 | `rust/rust-toolchain.toml` |
| Зависимости Rust | lock-файл | `rust/Cargo.lock` |
| Burn / CubeCL | 0.22.1 / 0.11.4 | `rust/Cargo.toml`, `rust/Cargo.lock` |
| Lean | v4.36.0, mathlib v4.36.0 | `lean/spatial_intel/lean-toolchain`, `lakefile.toml`, `lake-manifest.json` |

```bash
cd rust && cargo build --release
cd rust && CUDA_PATH=/opt/cuda cargo build --release -p si-cli --no-default-features --features cuda
cd lean/spatial_intel && lake exe cache get && lake build
```

```bash
cd rust
cargo test --workspace
cargo run --release -p si-cli -- verify-math
```

Пока правились эти документы, `cargo test` не запускался. Статический счёт
`#[test]` говорит, что сборка воркспейса по умолчанию компилирует 367 тестов,
один из них пропущен. Метод —
[IMPLEMENTATION_STATUS.ru.md](IMPLEMENTATION_STATUS.ru.md). Раньше этот файл
писал «365 passed».

`verify-math` сравнивает f64-эталон с chunked- и рекуррентной формами и с
реестром ядер. В сводке 14 строк. Прошедший CPU-прогон печатает OK=8, SKIP=6.
Прошедший CUDA-прогон с устройством печатает OK=12, SKIP=2. Арифметика — в
`si-cli/src/commands/verify_math.rs` и `verify_kernels.rs`. Здесь она не
перезапускалась. `FAIL > 0` — ненулевой код выхода (`gate_result`).

## Чего из одного git не собрать

`runs/` в gitignore. Единственный отслеживаемый файл —
[../runs/README.md](../runs/README.md). `data/` в gitignore, кроме
[../data/README.md](../data/README.md).

Таблица ниже — **запись, которую делали прежние документы**. Чисел нет в
скриптах, нет в закоммиченном JSON и нет в `runs/`. Не считайте их
проверенными этим деревом. Они оставлены, чтобы запись не исчезла молча.
Строки sha256 из той же записи тоже не проверить.

| Прогон | Скрипт, который есть | Запись о модели | Запись о данных | Запись о шагах | Запись о токенах | Запись о времени | Запись о лучшей val ppl | Запись о пропусках | Запись о non-finite градиентах |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fresh1` | `rust/scripts/fresh1.sh` | текстовый пресет research | `data/corpus`, 369 105 док / 96 406 563 ток, seed 2031 | 32 378 | 66 054 404 | 470.7 мин | 12.64 | 0 | 0 |
| `fresh2` | `rust/scripts/fresh2.sh` | старт с fresh1, lr 1e-4 | `data/corpus-fresh2`, 132 569 док / 77 945 957 ток, seed 4242 | 8 085 | 16 530 465 | 123.9 мин | 36.48 на своём сплите | 0 | 0 |

Записанный sha256 `tokens.bin`, здесь тоже непроверяемый:

- fresh1: `571d3c24cee74cb08179f417ac726c41b1af5dab9c9c6ef35bcd0432ec53740a`
- fresh2: `69ce738bbc6f7e80d9584939385bf38c17e66b3c06ddb211b4667c7b3b3ee399`

Записанная оговорка, что валидационный сплит fresh2 — не сплит fresh1, была
частью той же записи. `summary.json`, который это подтвердил бы, нет.

Записанный пик памяти «1 361 051 648 B» — цифра того же рода.

### Что на самом деле ставят скрипты

`fresh1.sh` / `fresh2.sh` порождают JSON, запуская пример `night_config` у
`si-cli`, и затем правят поля бюджета через `jq`. `night_config.rs`:

- стартует с `ModelConfig::research()` и ставит **`vision = None`**
- seq 512, micro-batch 4, warmup 1000, AdamW, cosine, `recompute: EveryIteration`
- `bf16: false`, `rl: None`

`fresh1.sh` затем ставит lr `0.0003`, seed из `MATHGEN_SEED` (по умолчанию
2031), `ckpt_every` 1000, `ckpt_keep` 5, `eval_every` 500. Умолчание
`TOKENS_PER_SEC` в этом скрипте — 1842, `MATHGEN` — 350000. Эти умолчания — не
строка «66 054 404 токенов» из записи. Строка токенов зависит от бюджета по
часам (`HOURS`, по умолчанию 8), умноженного на умолчание ток/с. Скрипт здесь
не запускался.

Комментарий у `ModelConfig::research` говорит про около 58M обучаемых **с**
визуальным адаптером. Эти скрипты адаптер выключают. Называть прогон «58M» —
фраза старых документов, не `estimate_params` от JSON, который пишет скрипт.
`estimate_params` здесь не вызывался.

`fresh1.sh` не передаёт `--init-from`. `fresh2.sh` передаёт: `TRAIN_ARGS`
включает `--init-from` на `runs/fresh1/ckpt` (см. скрипт), а правка jq ставит
`.train.lr = 0.0001`. Самого каталога чекпоинта в git нет, поэтому флаг
настоящий, а весов, которые он загрузил бы, нет.

## Детерминизм

Из кода, не из эксперимента на побитовое совпадение:

- mathgen и сэмплер сцен принимают seed (`si-data`).
- `TrainConfig.seed` лежит в конфиге прогона (`night_config.rs` его пишет).
- `verify-math` принимает `--seed` (по умолчанию `0xC0FFEE` в `VerifyMathArgs`)
  и допуск (по умолчанию `1e-10` для f64-ворот чанка).
- Порядок редукций на GPU побитово стабильным не объявляется. Допуски ядер в
  `si-kernels/src/plan.rs` — это контракт (2e-3 или 5e-3).

Законченный прогон описывался бы конфигом, seed и хешем `tokens.bin`.
`si prepare-data` пишет `meta.json` с sha256
(`si-cli/src/commands/prepare_data/meta.rs`). Такого файла в репозитории нет.
