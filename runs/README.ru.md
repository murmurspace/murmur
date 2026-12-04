# `runs/` — прогоны обучения вне git

**Это перевод** [README.md](README.md) от 2026-12-04. При расхождении верить
английской версии.

Каталог **намеренно не отслеживается** в git (см. `.gitignore`). У законченного
прогона ожидаются `config.json`, `meta.json` (sha256 данных), `summary.json`
(шаги / токены / val ppl / счётчики NaN) и веса в `ckpt/`. Ни одного из этих
файлов в этом коммите нет.

Раньше страница говорила, что опубликованные чекпоинты выкладываются на
Hugging Face Hub. URL карточки модели в репозитории не записан.

- Запись о прогонах, включая числа, которых нет файлами в git:
  [`docs/reproducibility.md`](../docs/reproducibility.md)
  ([ru](../docs/reproducibility.ru.md))
- Скрипты: `rust/scripts/fresh1.sh`, `rust/scripts/fresh2.sh`,
  `rust/scripts/supervise-*.sh`
