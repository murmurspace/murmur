# Поддержка

**Версия:** v1.0 · **Дата:** 2026-12-04
**Это перевод** [SUPPORT.md](SUPPORT.md) от 2026-12-04. При расхождении верить
английской версии.

Репозиторий сейчас приватный. Ссылки на шаблоны issue ведут на
`murmurspace/murmur`. Открыть их может тот, у кого есть доступ.

## Куда писать

| Тема | Канал |
| --- | --- |
| Баги | [шаблон bug](https://github.com/murmurspace/murmur/issues/new?template=bug.md) |
| Идеи | [шаблон feature](https://github.com/murmurspace/murmur/issues/new?template=feature.md) |
| Результаты обучения и eval, воспроизводимость | [шаблон experiment](https://github.com/murmurspace/murmur/issues/new?template=experiment.md) |
| Общие вопросы | [шаблон question](https://github.com/murmurspace/murmur/issues/new?template=question.md) или Discussions |
| Безопасность | **Приватно** — см. [SECURITY.md](SECURITY.md), не публичный issue |

## Перед issue

1. Прогоните проверки из [CONTRIBUTING.md](CONTRIBUTING.md) (`cargo test`,
   `verify-math`, clippy/fmt) и приложите вывод.
2. По данным сначала смотрите [docs/datasets.md](docs/datasets.md) и
   [docs/reproducibility.md](docs/reproducibility.md). Числа прогонов в этих
   файлах, которых нет в `runs/`, отсюда не подтверждаются.
3. Поищите существующие issue. Дубликаты закрываются со ссылкой.

## Срок ответа

Это исследовательский проект волонтёров: цель — разобрать issue за неделю, SLA
нет. Для сообщений о безопасности цель подтверждения — 72 часа, см.
[SECURITY.md](SECURITY.md).
