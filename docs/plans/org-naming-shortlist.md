# Шортлист имени GitHub org для проекта Murmur (SPATIAL INTELLIGENCE)

**Дата:** 2026-12-04. **Статус:** v1, final — все статусы проверены live-запросами в день составления.
**Цель:** выбрать имя GitHub organization, которое: (1) содержит `murmur` (GitHub case-insensitive); (2) свободно в namespace GitHub (ни org, ни user); (3) дружит с доменом `murmur.tech` — короткое, читаемое, без дефиса в идеале; (4) свободно в Hugging Face orgs (веса/датасеты).
**Репо:** `orkrs/spatial-intelligence` (приватный staging), ветка `master`.

---

## 1. Методология проверок (все — реальные запросы, 2026-12-04)

- **GitHub org:** `gh api /orgs/<name> -i --silent | head -1` → `404` = свободно, `200` = занято.
- **GitHub user-конфликт:** `gh api /users/<name> -i --silent | head -1` → `200` = имя занято user'ом; GitHub не позволит создать org с таким именем (org и user — единый namespace). Sanity: `/orgs/microsoft` = 200, `/orgs/definitely-not-exist-zzz` = 404.
- **Hugging Face org:** `curl -s -o /dev/null -w '%{http_code}' https://huggingface.co/api/organizations/<name>` по ТЗ. **Важно:** этот endpoint на 2026-12-04 возвращает `404` даже для заведомо существующих org (`huggingface`, `mistralai`, `openai`, `murmuras`), т.е. как есть он ничего не проверяет. Поэтому дополнительно прогнан page-check `https://huggingface.co/<name>` (`200` = namespace занят user/org, `404` = свободен; sanity: `huggingface.co/huggingface` = 200). В таблице HF-колонка — по page-check.
- **Домены:** `curl -s https://rdap.org/domain/<domain>` (RDAP); для `.so`/`.sh` RDAP в IANA bootstrap отсутствует — проверено через whois port 43 (`whois.nic.sh`, `whois.nic.so`).

## 2. Домены murmur.* (глобальный результат)

| Домен | Источник | Статус |
|---|---|---|
| murmur.tech | RDAP | **registered, active** — основной домен проекта (сайт будет здесь) |
| murmur.ai | RDAP | registered (client transfer/update prohibited) — занят |
| murmur.dev | RDAP | registered — занят |
| murmur.app | RDAP | registered — занят |
| murmur.so | whois.nic.so | registered, active (Dynadot, created 2026-07-11, NS afternic — aftermarket) — занят |
| murmur.run | RDAP | registered — занят |
| murmur.sh | whois.nic.sh | registered (GoDaddy, created 2020-06-26) — занят |
| murmur.xyz | RDAP | registered — занят |

**Вывод:** все `murmur.*` TLD заняты, бренд живёт на `murmur.tech`; имя org не должно опираться на владение другим `murmur.<tld>`.

## 3. Таблица проверки имён

GH org / GH user: `404` = свободно, `200` = занято. HF: page-check `huggingface.co/<name>`, `404` = свободно, `200` = занят.

| Имя | GH org свободна | user-конфликт | HF org свободна | Домены | Вердикт |
|---|---|---|---|---|---|
| murmur | да (404) | **да (200)** | **нет (200)** | — | bad: user-конфликт + HF занят |
| murmurlabs | нет (200) | да (200) | нет (200) | — | bad: занято везде |
| murmur-ai | нет (200) | да (200) | да (404) | — | bad: занято на GH |
| murmurhq | нет (200) | да (200) | да (404) | — | bad: занято на GH |
| murmur-intelligence | нет (200) | да (200) | да (404) | — | bad: занято на GH |
| murmur-labs | да (404) | **да (200)** | да (404) | — | bad: user-конфликт |
| murmurlab | да (404) | **да (200)** | да (404) | — | bad: user-конфликт |
| murmur-ml | да (404) | нет (404) | да (404) | — | ok (дефис, «ml»generic) |
| spatial-intelligence | да (404) | **да (200)** | **нет (200)** | — | bad: нет «murmur» + конфликты |
| murmur-science | да (404) | нет (404) | да (404) | — | ok (дефис; совпадает с именем локального репо) |
| murmurai | да (404) | **да (200)** | да (404) | — | bad: user-конфликт |
| murmurtech | да (404) | **да (200)** | да (404) | — | bad: user-конфликт |
| **murmur-tech** | **да (404)** | **нет (404)** | **да (404)** | зеркалит murmur.tech | **recommended** |
| murmurdev | да (404) | **да (200)** | да (404) | — | bad: user-конфликт |
| murmur-dev | да (404) | **да (200)** | да (404) | — | bad: user-конфликт |
| murmurcloud | да (404) | нет (404) | да (404) | — | bad: «cloud» вводит в заблуждение (репо не про облако) |
| murmur-cloud | да (404) | **да (200)** | да (404) | — | bad: user-конфликт |
| murmurworks | нет (200) | да (200) | да (404) | — | bad: занято на GH |
| murmurous | да (404) | **да (200)** | да (404) | — | bad: user-конфликт |
| murmur-os | да (404) | нет (404) | да (404) | — | ok (дефис; «os» двусмысленно с operating system) |
| murmurapp | да (404) | **да (200)** | да (404) | — | bad: user-конфликт |
| murmur-app | нет (200) | да (200) | да (404) | — | bad: занято на GH |
| murmurly | да (404) | **да (200)** | да (404) | — | bad: user-конфликт |
| murmurbase | да (404) | нет (404) | да (404) | — | ok |
| **murmurcore** | **да (404)** | **нет (404)** | **да (404)** | — | **recommended** |
| murmurforge | да (404) | нет (404) | да (404) | — | ok |
| murmurstack | нет (200) | да (200) | да (404) | — | bad: занято на GH |
| murmurmind | да (404) | нет (404) | да (404) | — | ok («mind» — мягкая ассоциация, не мешает) |
| **murmurspace** | **да (404)** | **нет (404)** | **да (404)** | — | **recommended** |
| murmurio | да (404) | **да (200)** | **нет (200)** | — | bad: user-конфликт + HF занят |
| murmurx | да (404) | **да (200)** | **нет (200)** | — | bad: user-конфликт + HF занят |
| murmuring | да (404) | **да (200)** | да (404) | — | bad: user-конфликт |
| murmursys | да (404) | нет (404) | да (404) | — | ok |

Итого полностью свободны (GH org + user + HF): `murmur-ml`, `murmur-science`, `murmur-tech`, `murmurcloud`, `murmur-os`, `murmurbase`, `murmurcore`, `murmurforge`, `murmurmind`, `murmurspace`, `murmursys`. Из них без дефиса: `murmurcloud`, `murmurbase`, `murmurcore`, `murmurforge`, `murmurmind`, `murmurspace`, `murmursys`.

## 4. Рекомендация: топ-3

Setup для любого из топ-3: **GitHub org `<name>` + сайт `murmur.tech` + HF org `<name>`** (веса и датасеты — `huggingface.co/<name>`).

1. **murmurspace** — recommended. Без дефиса, короткое, читаемое; «space» прямо рифмуется с позиционированием SPATIAL INTELLIGENCE; свободно на GitHub (org+user 404/404) и на HF (404). `github.com/murmurspace` + `huggingface.co/murmurspace` + `murmur.tech`.
2. **murmurcore** — recommended. Без дефиса; «core» точно описывает маленькую сертифицированную LM-ядро (Rust-реализация + Lean 4 доказательства); свободно везде. `github.com/murmurcore` + `huggingface.co/murmurcore` + `murmur.tech`.
3. **murmur-tech** — recommended (с оговоркой на дефис). Идеально дружит с доменом: org `murmur-tech` зеркалит `murmur.tech` 1:1; свободно на GitHub и HF. Единственный минус — дефис, который по ТЗ «в идеале» нежелателен. `github.com/murmur-tech` + `huggingface.co/murmur-tech` + `murmur.tech`.

Запасные (ok): `murmurbase`, `murmurforge`, `murmursys`, `murmur-os`, `murmur-ml`, `murmur-science`.

Не рассматривать: все имена с user-конфликтом на GH (`murmur`, `murmurtech`, `murmurdev`, `murmur-labs`, `murmurlab`, `murmurai`, `murmur-cloud`, `murmurous`, `murmurapp`, `murmurly`, `murmurio`, `murmurx`, `murmuring`, `spatial-intelligence`) и занятые org (`murmurlabs`, `murmur-ai`, `murmurhq`, `murmur-intelligence`, `murmurworks`, `murmurstack`, `murmur-app`); `murmurcloud` — свободно, но connotation «облако» вводит в заблуждение.

---

*Проверено скриптами через `gh api` (auth: orkrs), `curl` (HF), RDAP/whois — 2026-12-04. См. также: [hosting-platforms.md](hosting-platforms.md) — выбор хостинг-платформы под этот org.*
