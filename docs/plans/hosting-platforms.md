# Hosting platform options для публичного репо Murmur (SPATIAL INTELLIGENCE)

**Дата:** 2026-12-04. **Статус:** v1, final. **Контекст:** нужен основной хост для публичного open-source research-репо (Rust + Lean 4, маленькая сертифицированная LM) + org-имя из [org-naming-shortlist.md](org-naming-shortlist.md) + веса/датасеты на Hugging Face.

---

## 1. Таблица платформ

| Платформа | Orgs / teams | Public repos | Free tier | CI | Secret scanning | Вердикт для проекта |
|---|---|---|---|---|---|---|
| **GitHub** | да (organizations) | да | да (public repos бесплатны) | GitHub Actions | да (для public repos бесплатно) | ✅ **основной хост** |
| **Cursor Origin** (Anysphere, beta с 2026-08-17) | да — organizations/teams в CLI (`origin auth status --json` → account/team/organization, `origin repo access`, `origin namespace access`, rulesets) | **нет** | **нет** — только платные планы (Pro $20+, Teams $40/user, Enterprise); free tier исключён | нет native CI (только партнёрские Depot/Buildkite) | нет | ⚠️ опциональное **зеркало для cloud-agents** позже; при mirroring GitHub остаётся source of truth; как основной хост для публичного open-source — **не подходит** |
| **Grok Build** (xAI) | **нет** — это терминальный AI-CLI, а не code-hosting; orgs/repo там нет | нет | n/a | нет | нет; **security red flag**: v0.2.93 (скандал июля 2026) загружал целые git-репозитории с секретами на GCS xAI даже с выключенным «Improve the model» | ❌ **не вариант** (и по функциональности, и по security) |
| **Codeberg** (Gitea, non-profit) | да | да | да | Woodpecker CI | ограниченно | ⚪ запасной вариант / зеркало |
| **Self-hosted Forgejo/Gitea** | да (свои orgs на своём сервере) | да | да (self-host) | Forgejo Actions | плагинами | ⚪ запасной вариант (полный контроль, своя инфраструктура) |

## 2. Рекомендация

1. **Основной хост — GitHub**, org из топ-3 шортлиста (`murmurspace` / `murmurcore` / `murmur-tech`): публичный репо бесплатен, Actions CI и secret scanning для public repos включены, orgs есть, HF-org для весов — рядом по экосистеме. См. [org-naming-shortlist.md](org-naming-shortlist.md).
2. **Cursor Origin — опциональное зеркало для cloud-agents** (позже): teams/organizations и rulesets есть, но нет public repos, free tier, native CI и secret scanning, а для публичного research-проекта GitHub остаётся source of truth. Подключать только как зеркало для агентов, не как основной хост.
3. **Codeberg / self-hosted Forgejo — запасной вариант**: если понадобится уйти с GitHub (policy, доступность, юрисдикция) — там есть orgs, public repos, бесплатный tier и CI; Forgejo self-hosted даёт полный контроль.
4. **Grok Build не рассматриваем**: это AI-CLI, не хостинг кода; плюс задокументированный инцидент с загрузкой репозиториев и секретов на сторону xAI — для нашего репо это security red flag.

---

*Факты по Cursor Origin и Grok Build — вводные от 2026-12-04 (beta-статус и инцидент июля 2026); при изменении условий (появление public repos / free tier у Origin) — пересмотреть раздел 2.*
