# Указатель документации

**Версия:** v1.1 · **Дата:** 2026-12-04
**Это перевод** [README.md](README.md) от 2026-12-04. При расхождении верить
английской версии.
**Политика:** [plans/docs-style-guide.md](plans/docs-style-guide.md) — основной
язык английский. Русское зеркало — `<name>.ru.md` рядом с файлом.
**Что делает код:** [IMPLEMENTATION_STATUS.ru.md](IMPLEMENTATION_STATUS.ru.md).

## Ядро

| Документ | Что это |
| --- | --- |
| [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) ([ru](IMPLEMENTATION_STATUS.ru.md)) | пункт спецификации, статус, файл, почему иначе |
| [SPEC.md](../SPEC.md) ([ru](../SPEC.ru.md)) | спецификация, пункты помечены, запланированное не удалено |
| [THEORY.md](../THEORY.md) ([ru](../THEORY.ru.md)) | обзор; раздел стека совпадает с Cargo.toml |
| [LEAN_PLAN.md](../LEAN_PLAN.md) ([ru](../LEAN_PLAN.ru.md)) | текущее состояние Lean; исходный план сохранён как история |
| [статус Lean](../lean/spatial_intel/STATUS.md) ([ru](../lean/spatial_intel/STATUS.ru.md)) | список теорем |
| [стек Rust](../rust/README.md) ([ru](../rust/README.ru.md)) | крейты, поведение цикла, ядра, число тестов |

## Эксплуатация

| Документ | Что это |
| --- | --- |
| [reproducibility.md](reproducibility.md) ([ru](reproducibility.ru.md)) | пины и таблица прогонов, которую **не** подтверждают файлы в `runs/` |
| [datasets.md](datasets.md) ([ru](datasets.ru.md)) | реестр источников; файлы в gitignore |
| [adr/](adr/) | ADR-0001 … ADR-0007, по-английски, с зеркалами `.ru.md` |
| [security-audit-2026-12-04.md](security-audit-2026-12-04.md) ([ru](security-audit-2026-12-04.ru.md)) | разовый поиск секретов; для этой правки заново не запускался |
| [LICENSE.md](LICENSE.md) | лицензия документации (CC BY-SA 4.0) |

## Планы и заметки

Файлы в `plans/`, `nan-*.md` и `rust/docs/` — рабочая история или выписки API.
Это не вторая спецификация. Указатель — раздел выше: если они расходятся с
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md), верна матрица статуса.
Некоторые цитируют perplexity и ток/с, которых нет в `runs/`. Внутренние планы
остаются по-русски: стиль-гайд это разрешает. CI документов эти пути не линтует.

| Документ | Что это |
| --- | --- |
| [plans/model-data-plan-v4.md](plans/model-data-plan-v4.md) | поздний роадмап (не текущий пресет research из комментария про 58M) |
| [plans/model-data-plan-v2.md](plans/model-data-plan-v2.md), [v3](plans/model-data-plan-v3.md) | более ранние роадмапы |
| [plans/dataset-plan-fresh3.md](plans/dataset-plan-fresh3.md) | план корпуса |
| [plans/cto-checklist-v1.md](plans/cto-checklist-v1.md) | чеклист выпуска; цитирует непроверяемую запись fresh1/fresh2 |
| [plans/repo-restructure-plan.md](plans/repo-restructure-plan.md) | перенос в монорепо |
| [plans/preprint-outline.md](plans/preprint-outline.md) | план статьи; питч цитирует ppl 12.64, которого в git нет |
| [plans/code-cleanup-plan.md](plans/code-cleanup-plan.md) | заметки о чистке |
| [plans/docs-style-guide.md](plans/docs-style-guide.md) | стиль |
| [plans/hosting-platforms.md](plans/hosting-platforms.md), [org-naming-shortlist.md](plans/org-naming-shortlist.md) | заметки о хостинге |
| [nan-findings.md](nan-findings.md), [nan-decisions.md](nan-decisions.md) | журнал численных сбоев |

## Образцы

[samples/](samples/) — текстовый образец mathgen и один пример синтетической сцены.
