# Murmur — сертифицированная малая LM для пространственных рассуждений

**Версия:** v0.1.0 · **Дата:** 2026-12-04 · **Статус:** research preview
**English version:** [README.md](README.md) (основная, source of truth)

Murmur (SPATIAL INTELLIGENCE) — исследовательский стек на Rust для небольшой
мультимодальной языковой модели, понимающей **пространство, математику и
геометрию**. Рабочая гипотеза (явно помечена в спеке): *архитектурные механизмы,
а не масштаб параметров, улучшают пространственное рассуждение малой модели*
([docs/spec.md](docs/spec.md), `[HYPOTHESIS]`).

Линейно-внимательное ядро (GDN-2) **формально доказано в Lean 4** (чанковая WY-форма
обучения тождественна рекуррентной форме декодирования при любом размере чанка,
границы state, причинность loop-а, тождество DCA при init — 0 `sorry`), а
реализация на Rust/CubeCL сверяется с f64-эталоном исполняемым гейтом
(`si verify-math`).

[![CI](https://github.com/orkrs/spatial-intelligence/actions/workflows/rust.yml/badge.svg)](https://github.com/orkrs/spatial-intelligence/actions/workflows/rust.yml)
[![Lean](https://github.com/orkrs/spatial-intelligence/actions/workflows/lean.yml/badge.svg)](https://github.com/orkrs/spatial-intelligence/actions/workflows/lean.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

## Статус

| Проверка | Результат (2026-12-04) |
|---|---|
| `cargo test --workspace` | 365 passed, 0 failed, 1 ignored |
| `si verify-math` (исполняемая проверка chunked ≡ recurrent) | CPU-сборка: OK=8, FAIL=0, SKIP=6 · CUDA-сборка: OK=12, FAIL=0, SKIP=2 |
| `lake build` (Lean 4, `lean/spatial_intel`) | 0 `sorry`; аксиомы ⊆ {propext, Classical.choice, Quot.sound} |
| Прогон `fresh1` (58M, 66.0M токенов) | лучшая val ppl **12.64**, 0 пропусков, 0 non-finite шагов |
| Прогон `fresh2` (+16.5M токенов, init от fresh1) | завершён штатно, см. [docs/reproducibility.md](docs/reproducibility.md) |

Известные ограничения: инференс пока выполняет полный forward на токен (нет
KV-cache decode, ≈165 мс/токен при 58M на RTX 4060 Ti); визуальный энкодер
(SigLIP-2) подключён, но ещё не обучался; чекпоинты — исследовательские, не
production. Детали: [docs/reproducibility.md](docs/reproducibility.md),
[rust/README.md](rust/README.md).

## Быстрый старт

```bash
git clone https://github.com/orkrs/spatial-intelligence.git
cd murmur/rust
cargo build --release                 # по умолчанию CPU-бэкенд (flex)
cargo test --workspace                # полный набор тестов
cargo run --release -p si-cli -- verify-math   # CPU: OK=8 FAIL=0 SKIP=6
cargo run --release -p si-cli -- train --help  # CLI обучения
```

Сборка под GPU (CUDA):

```bash
CUDA_PATH=/opt/cuda cargo build --release -p si-cli --no-default-features --features cuda
./target/release/si verify-math       # дополнительно проверяет #[cube]-ядра
```

Для обучения нужны подготовленные корпуса (gitignored `data/`, сборка через
`si prepare-data`; реестр источников — [docs/datasets.md](docs/datasets.md)):

```bash
rust/scripts/fresh2.sh --dry-run      # проверка конфига прогона без обучения
```

Формальные доказательства:

```bash
cd lean/spatial_intel && lake exe cache get && lake build   # 0 sorry
```

## Структура репозитория

```
murmur/
├── README.md            этот файл (en) · README.ru.md (ru-зеркало)
├── LICENSE              Apache-2.0 (весь код, вкл. lean/)
├── rust/                воркспейс Rust: 7 крейтов + бинарь `si`
├── lean/spatial_intel/  доказательства уравнений ядер на Lean 4 (0 sorry)
├── docs/                spec, теория, реестр датасетов, воспроизводимость, ADR, планы
├── data/  runs/         gitignored корпуса и чекпоинты (внутри — README-заглушки)
└── .github/workflows/   CI: rust, lean, security, docs
```

## Документация

- [docs/spec.md](docs/spec.md) — исследовательская спецификация (факты и гипотезы помечены)
- [docs/reproducibility.md](docs/reproducibility.md) — прогоны, siды, конфиги, метрики
- [docs/datasets.md](docs/datasets.md) — реестр датасетов: источники, лицензии, decontamination
- [lean/spatial_intel/STATUS.md](lean/spatial_intel/STATUS.md) — карта сертификации теорема ↔ код
- [rust/README.md](rust/README.md) — подробно про Rust-стек
- [docs/README.md](docs/README.md) — полный индекс документации

## Цитирование

Если вы используете проект, пожалуйста, цитируйте его — см. [CITATION.cff](CITATION.cff).

## Лицензия

- Код (включая `lean/`): **Apache-2.0** — [LICENSE](LICENSE)
- Документация: **CC BY-SA 4.0** — [docs/LICENSE.md](docs/LICENSE.md)
- Данные: по лицензиям источников, см. [docs/datasets.md](docs/datasets.md);
  NC/ND-источники никогда не редистрибутятся. Веса моделей на HF Hub имеют
  лицензию, указанную в их model card.

## Как участвовать

См. [CONTRIBUTING.md](CONTRIBUTING.md) (Conventional Commits, чек-лист PR,
правило ADR для архитектурных решений) и [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
Уязвимости: [SECURITY.md](SECURITY.md) — пожалуйста, не заводите публичные issue
для уязвимостей.
