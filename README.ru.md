<!-- markdownlint-disable MD041 -->

<!-- Шапка Murmur Labs. Файлы баннера лежат в .github/assets/. -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/readme-banner-dark.png">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/readme-banner-light.png">
  <img alt="Murmur Labs: depth from iteration, not from parameters." src=".github/assets/readme-banner-dark.png" width="100%">
</picture>

<p align="center">
  <a href="https://orkrs.github.io/murmur-site-preview/">превью сайта</a> ·
  <a href="https://github.com/murmurspace">GitHub</a>
</p>

<!-- Анимация (цикл, меньше 2 МБ) лежит в .github/assets/header.gif и здесь не показана. -->
<!-- <img alt="" src=".github/assets/header.gif" width="100%"> -->

**Версия:** v0.1.0 · **Дата:** 2026-12-04 · **Статус:** исследовательский предварительный выпуск
**Это перевод** [README.md](README.md) от 2026-12-04. При расхождении верить
английской версии.

Murmur (SPATIAL INTELLIGENCE) — исследовательский стек на Rust для небольшой
языковой модели, нацеленной на пространство, математику и геометрию. Строка
на баннере, «Depth from iteration, not from parameters.», называет гипотезу,
и в спецификации она помечена как гипотеза: пространственное рассуждение малой
модели двигают архитектурные механизмы, а не число параметров
([SPEC.md](SPEC.md), раздел 2, `[HYPOTHESIS]`; по-русски [SPEC.ru.md](SPEC.ru.md)).
То, что цикл даёт больше, чем рост числа параметров, остаётся этой гипотезой.
У абляций A–I есть harness и нет сданных результатов.

Формально проверено **ядро**, а не качество рассуждения модели. Исходники
Lean 4 формулируют тождества над вещественными числами: chunked WY-форма
обучения против рекуррентного шага (любая длина чанка), граница роста
состояния при явной гипотезе сжатия, причинность цикла и тождество DCA при
инициализации. Поиск по исходникам Lean не находит `sorry`. Команда
`si verify-math` сверяет f64-эталон (`si-core`) с этими уравнениями в пределах
допусков. Она не сертифицирует обученный чекпоинт и не сертифицирует балл на
бенчмарке. Карта: [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md)
([русская](docs/IMPLEMENTATION_STATUS.ru.md)).

Репозиторий пока закрытый. Картинки бейджей GitHub Actions не стоят: их не
видит тот, кто не видит закрытый репозиторий. Файлы workflow:
[.github/workflows/rust.yml](.github/workflows/rust.yml),
[.github/workflows/lean.yml](.github/workflows/lean.yml).
Лицензия: [Apache-2.0](LICENSE).

## Статус

Цифры ниже — из чтения дерева 2026-12-04, а не из свежего `cargo test` или
`lake build` на машине, где правились документы (воркспейс пинит Rust 1.100;
установлен был не он).

| Проверка | Что поддерживают исходники |
| --- | --- |
| Число `#[test]` для `cargo test --workspace` по умолчанию | Собираются **367** функций, **1** из них `#[ignore]`, зелёный прогон напечатал бы **366 passed, 0 failed, 1 ignored**. Метод: [docs/IMPLEMENTATION_STATUS.ru.md](docs/IMPLEMENTATION_STATUS.ru.md). Раньше писали 365 и 299. |
| Логика строк `si verify-math` | 14 строк сводки. CPU-сборка, все посчитанные проверки в допуске: **OK=8, SKIP=6**. CUDA-сборка с живым устройством при том же допущении: **OK=12, SKIP=2** (у `chunk_wu` и `chunk_out` нет `#[cube]`-ядра). Здесь не перезапускалось. |
| Исходники Lean | В `lean/spatial_intel` нет текста `sorry` / `admit`. Аудит аксиом — `#print axioms` в `MainTheorem.lean`, здесь заново не исполнялся. |
| Прогоны `fresh1` / `fresh2` | Скрипты есть (`rust/scripts/fresh1.sh`, `fresh2.sh`). **Логов, конфигов и чекпоинтов в репозитории нет** (кроме README, `runs/` в gitignore). Perplexity и суммы токенов из старых README по этому дереву не проверить. |

Ограничения, которые видны в коде:

- `si generate` по умолчанию идёт пошаговым декодом (`forward_logits_decode`,
  `ModelState`): состояние GDN, кэши свёртки и KV-кэш attention. `--no-cache`
  — полный forward на токен. «165 мс/токен» в исходнике константой не
  является и здесь не повторяется.
- Пресет research включает башню формы SigLIP-2. Конфиг текстового прогона
  ставит `vision: None` (`night_config.rs`). `si train` картинки не читает.
  Загрузчика опубликованных весов SigLIP-2 нет.
- GRPO — библиотека (`si-train/src/grpo.rs`) без подкоманды CLI.
- У абляций A–I и пространственных бенчмарков есть harness и нет сданных
  результатов.

## Быстрый старт

```bash
git clone https://github.com/murmurspace/murmur.git
cd murmur/rust
cargo build --release
cargo test --workspace
cargo run --release -p si-cli -- verify-math
cargo run --release -p si-cli -- train --help
```

URL клона — git remote этого репозитория. Пока репозиторий закрыт, для клона
нужен доступ.

Сборка GPU (CUDA):

```bash
CUDA_PATH=/opt/cuda cargo build --release -p si-cli --no-default-features --features cuda
./target/release/si verify-math
```

Скрипты обучения ждут корпуса в `data/`. Каталог в gitignore. Собрать заново:
`si prepare-data`. Реестр: [docs/datasets.md](docs/datasets.md).

```bash
rust/scripts/fresh2.sh --dry-run
```

`--dry-run` всё равно требует каталог данных, на который указывает скрипт.

Исходники Lean:

```bash
cd lean/spatial_intel && lake exe cache get && lake build
```

## Раскладка

```text
murmur/
├── README.md            этот файл по-английски · README.ru.md
├── SPEC.md              спецификация с пометками · SPEC.ru.md
├── THEORY.md            обзор исследований · THEORY.ru.md
├── LEAN_PLAN.md         состояние Lean и исходный план · LEAN_PLAN.ru.md
├── LICENSE              Apache-2.0 (весь код, включая lean/)
├── rust/                воркспейс: 7 крейтов и бинарь `si`
│   ├── crates/si-core       эталон f64, без ML-зависимостей
│   ├── crates/si-model      Burn: GDN-2, цикл, DCA, адаптер формы SigLIP
│   ├── crates/si-kernels    ядра CubeCL (4) и SIMT-эталоны (6)
│   ├── crates/si-data       данные, mathgen, сцены Blender, политика датасетов
│   ├── crates/si-train      цикл SFT, чекпоинты, библиотека GRPO
│   ├── crates/si-eval       harness бенчмарков и метрики
│   ├── crates/si-cli        prepare-data, train, bench, eval, gen-data,
│   │                        verify-math, generate, export
│   └── scripts/             fresh1.sh, fresh2.sh, supervise-*.sh, night*.sh
├── lean/spatial_intel/  исходники Lean 4 для тождеств ядра
├── docs/                матрица статуса, воспроизводимость, датасеты, ADR, планы
├── data/  runs/         корпуса и чекпоинты в gitignore (в git только README)
├── .github/workflows/   CI: rust, lean, security, docs
└── .github/assets/      баннер README и справочные изображения
```

## Документация

- [docs/IMPLEMENTATION_STATUS.ru.md](docs/IMPLEMENTATION_STATUS.ru.md) — пункт, статус, файл
- [SPEC.ru.md](SPEC.ru.md) — спецификация
- [docs/reproducibility.ru.md](docs/reproducibility.ru.md) — что воспроизводится и какие числа в git не лежат
- [docs/datasets.ru.md](docs/datasets.ru.md) — реестр датасетов
- [lean/spatial_intel/STATUS.ru.md](lean/spatial_intel/STATUS.ru.md) — список теорем
- [rust/README.ru.md](rust/README.ru.md) — стек Rust
- [docs/README.ru.md](docs/README.ru.md) — указатель

## Как цитировать

См. [CITATION.cff](CITATION.cff):

```bibtex
@software{murmur2026,
  title  = {Murmur: Lean-checked GDN-2 kernel identities and a small Rust LM stack},
  author = {Lukyanov, Dmitry and {SPATIAL INTELLIGENCE project contributors}},
  year   = {2026},
  url    = {https://github.com/murmurspace/murmur}
}
```

## Лицензия

- Код (включая `lean/`): **Apache-2.0** — [LICENSE](LICENSE)
- Документация: **CC BY-SA 4.0** — [docs/LICENSE.md](docs/LICENSE.md)
- Данные: лицензии источников, [docs/datasets.md](docs/datasets.md). Источники
  NC/ND не распространяются. Веса, если их выпустят, несут лицензию карточки
  модели. Весов в этом репозитории нет.

## Участие

[CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
Безопасность: [SECURITY.md](SECURITY.md). Уязвимость не оформляйте issue,
который видят все, у кого есть доступ к репозиторию. Репозиторий закрытый;
«публичный issue» всё равно неверный канал.
