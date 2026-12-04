# Воспроизводимость

**Версия:** v1.0 · **Дата:** 2026-12-04 · **Статус:** final
**English version:** [reproducibility.md](reproducibility.md) (основная, source of truth)

Как воспроизвести прогоны и проверки репозитория: тулчейны, lock-файлы, siды,
чек-суммы данных, ожидаемые метрики.

## Тулчейны и lock-файлы (зekomмичены)

| Компонент | Пин | Файл |
|---|---|---|
| Rust | 1.100 (через rustup) | `rust/rust-toolchain.toml` |
| Зависимости Rust | точные версии | `rust/Cargo.lock` |
| Lean | v4.36.0 + mathlib v4.36.0 | `lean/spatial_intel/lean-toolchain`, `lake-manifest.json` |

```bash
cd rust && cargo build --release                                        # CPU (flex) — дефолт
cd rust && CUDA_PATH=/opt/cuda cargo build --release -p si-cli --no-default-features --features cuda   # GPU
cd lean/spatial_intel && lake exe cache get && lake build               # доказательства
```

## Проверки (регрессионные гейты)

```bash
cd rust
cargo test --workspace                              # 365 passed, 0 failed, 1 ignored (2026-12-04)
cargo run --release -p si-cli -- verify-math        # CPU: OK=8 FAIL=0 SKIP=6; CUDA: OK=12 FAIL=0 SKIP=2
```

`verify-math` — исполняемый гейт теоремы T2.MAIN из Lean (chunked ≡ recurrent):
сверка реализации с f64-эталоном `si-core` на случайных конфигах. При `FAIL > 0`
процесс завершается с ненулевым кодом.

## Прогоны обучения

`runs/` gitignored. Внутри каждого `runs/<имя>/`: `config.json`,
`data/meta.json` (sha256 от `tokens.bin`/`tokenizer.json`), `summary.json`,
`history.json`, `train.log`, `ckpt/`.

| Прогон | Скрипт | Данные | Шаги | Токенов | Время | best val ppl | skipped | nonfinite |
|---|---|---|---|---|---|---|---|---|
| `fresh1` | `rust/scripts/fresh1.sh` | `data/corpus`: 369 105 док / 96 406 563 ток (jsonl 68.6% + mathgen 31.4%, seed 2031) | 32 378 | 66 054 404 | 470.7 мин | **12.64** | 0 | 0 |
| `fresh2` | `rust/scripts/fresh2.sh`, init от fresh1, lr 1e-4 | `data/corpus-fresh2`: 132 569 док / 77 945 957 ток (jsonl 88.9% + mathgen 11.1%, seed 4242) | 8 085 | 16 530 465 | 123.9 мин | 36.48 (свой val-сплит) | 0 | 0 |

- ppl у `fresh2` **не сравним** с `fresh1`: замер на собственном val-сплите fresh2.
- sha256 `tokens.bin`: fresh1 `571d3c24…53740a`, fresh2 `69ce738b…3ee399`
  (полные значения — в `runs/<run>/data/meta.json`).
- Пиковая память обоих прогонов: 1 361 051 648 Б.

### Ключевые поля конфига

Модель 58M: vocab 16384 (BPE), d_model 512, 9 слоёв, full attention каждый 4-й
слой, 8 голов / 2 KV; GDN-2 chunk 64 / sub-chunk 16, state f32, beta_guard; DCA;
recurrent loop по слоям 4–8, R=4 (рандомизация ∈ {2,3,4}), AdaLN, lag-1 history;
`vision: null`. Обучение: seq 512, micro-batch 4, lr 3e-4 (fresh1) / 1e-4
(fresh2), cosine, **warmup 1000** (жёсткий минимум для loop-модели, ADR-0006),
recompute `every_iteration`, seed 2031 / 4242.

### Env-переменные скриптов

```bash
HOURS=10 TOKENS_PER_SEC=2300 MATHGEN=100000 MATHGEN_SEED=4242 SEQ_LEN=512 MICRO_BATCH=4 \
  bash rust/scripts/fresh2.sh --dry-run
```

## Детерминизм и siды

Детерминировано при фиксированном seed: генерация синтетики (mathgen),
init весов, порядок данных, LR-schedule. Не бит-детерминировано: CUDA atomics
и порядок редукций на GPU. Поэтому `verify-math` использует допуски, а метрики
прогонов сравниваются с допуском, а не бит-в-бит. Прогон воспроизводим из
тройки (конфиг, seed, sha256 данных).
