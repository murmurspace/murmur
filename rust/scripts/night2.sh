#!/usr/bin/env bash
# Ночь #2 — продолжение обучения на обновлённом корпусе.
#
# Зачем отдельный скрипт, а не `night1.sh` с другими числами: продолжение
# обучения меняет бюджет шагов и корпус, то есть `cfg_hash`. `--resume` такое
# продолжение запрещает (и правильно — он про прерванный прогон, а не про новый
# этап). Поэтому веса переносятся через `--init-from` (warm start): модель
# берётся из последнего чекпоинта ночи #1, а оптимизатор, счётчики и расписание
# начинаются заново.
#
# Что обновляется в корпусе:
#   * `--seed 2027` у mathgen — новые задачи, а не повтор вчерашних: генератор
#     детерминирован от seed, поэтому 350 000 задач с другим seed не совпадают
#     с 250 000 задачами ночи #1;
#   * текстовые корпуса берутся те же (`data/corpus`), сети нет — докачать нечего;
#   * токенизатор **переиспользуется** из ночи #1 (`--tokenizer`): новый BPE дал
#     бы другие id токенов, и warm start стал бы бессмысленным.
#
# Использование:
#   scripts/night2.sh                # данные (если нужно) + обучение с warm start
#   scripts/night2.sh --prepare-only # только данные
#   scripts/night2.sh --dry-run      # проверка конфигурации

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/log.sh
source "$HERE/lib/log.sh"
RUST_DIR="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$RUST_DIR/.." && pwd)"
cd "$RUST_DIR"

RUN1="$ROOT/runs/night1"
RUN2="$ROOT/runs/night2"
DATA1="$RUN1/data"
DATA2="$RUN2/data"
CORPUS_DIR="$ROOT/data/corpus"
CONFIG="$RUN2/config.json"
BIN="$RUST_DIR/target/release/si"

# 350 000 задач с новым seed ≈ 30M токенов при ~86 токенах на задачу.
# Доля генератора в объединённом корпусе: 30M / (67M jsonl + 30M) ≈ 31%,
# то есть в запрошенных пользователем 25–30% (сверху — сознательно: во второй
# фазе нужен именно свежий материал, а текст уже был в первой эпохе).
MATHGEN=350000
MATHGEN_SEED=2027

MODE="${1:-train}"

export CUDA_PATH="${CUDA_PATH:-/opt/cuda}"

step() { printf '\n=== %s ===\n' "$*"; }

step "проверка, что ночь #1 закончилась"
if pgrep -f "release/si train .*runs/night1" >/dev/null 2>&1 \
   || pgrep -f "release/si train .*runs/night1b" >/dev/null 2>&1; then
    echo "ночь #1 (или её продолжение) ещё учится — фазу 2 запускать рано" >&2
    exit 0
fi
# Повторный вызов из монитора не должен поднимать вторую копию: оба процесса
# упёрлись бы в одну видеокарту и один каталог чекпоинтов.
if pgrep -f "release/si train .*runs/night2" >/dev/null 2>&1; then
    echo "фаза 2 уже идёт — второй запуск не нужен" >&2
    exit 0
fi

# Источник весов: продолжение ночи #1 обучено дальше, чем сама ночь #1, поэтому
# предпочитаем его. Оба каталога лежат рядом; берём тот, где есть чекпоинты.
if [ -n "$(ls -A "$ROOT/runs/night1b/ckpt" 2>/dev/null)" ]; then
    SRC_CKPT="$ROOT/runs/night1b/ckpt"
elif [ -n "$(ls -A "$ROOT/runs/night1/ckpt" 2>/dev/null)" ]; then
    SRC_CKPT="$ROOT/runs/night1/ckpt"
else
    echo "нет чекпоинтов ни в night1, ни в night1b — warm start невозможен" >&2
    exit 1
fi
echo "источник весов: $SRC_CKPT"
if [ -z "$(ls -A "$RUN1/ckpt" 2>/dev/null)" ]; then
    echo "в $RUN1/ckpt нет чекпоинтов — warm start невозможен" >&2
    exit 1
fi
LAST_STEP="$(ls -1 "$RUN1/ckpt" 2>/dev/null | grep -o '[0-9]\+\.meta\.json' | grep -o '[0-9]\+' | sort -n | tail -1)"
echo "последний чекпоинт ночи #1: шаг ${LAST_STEP:-?}"

step "сборка release (cuda)"
cargo build --release -p si-cli --no-default-features --features cuda

if [ ! -f "$CONFIG" ]; then
    step "генерация конфигурации фазы 2"
    mkdir -p "$RUN2"
    # Бюджет 30M токенов: при измеренных ~2800–3700 ток/с это 2.3–3.0 ч.
    # lr ниже ночного (2.5e-4 против 3e-4): веса уже обучены, нужен дообучающий
    # шаг, а не повторный разгон. warmup короткий — оптимизатор новый, но
    # модель нет. ckpt_every 500: фаза короче, терять 1000 шагов дорого.
    jq '.name = "night2-text"
        | .out_dir = "runs/night2"
        | .train.tokens_budget = 30000000
        | .train.max_steps = 14648
        | .train.lr = 0.00025
        | .train.warmup_steps = 1000
        | .train.ckpt_every = 500
        | .train.eval_every = 500
        | .train.seed = 2027' "$RUN1/config.json" > "$CONFIG"
fi

if [ ! -f "$DATA2/tokens.bin" ]; then
    step "подготовка данных фазы 2 (BPE переиспользуется)"
    mkdir -p "$DATA2"
    "$BIN" prepare-data \
        --corpus "$CORPUS_DIR" \
        --out "$DATA2" \
        --tokenizer "$DATA1/tokenizer.json" \
        --mathgen "$MATHGEN" \
        --seed "$MATHGEN_SEED" \
        --min-tokens 50
else
    step "данные уже готовы: $DATA2/tokens.bin"
fi

if [ "$MODE" = "--prepare-only" ]; then
    step "готово (только данные)"
    exit 0
fi

if [ "$MODE" = "--dry-run" ]; then
    step "проверка конфигурации"
    "$BIN" train --config "$CONFIG" --data "$DATA2" --device gpu --dry-run
    exit 0
fi

step "обучение фазы 2 (warm start с шага ${LAST_STEP:-?})"
mkdir -p "$RUN2"
LOG="$RUN2/train.log"
rotate_log "$LOG"
echo "лог: $LOG"
# `--init-from` и `--resume` взаимоисключающи: первый переносит веса в новый
# прогон, второй продолжает прерванный. Если фаза 2 уже успела создать свои
# чекпоинты (падение и повторный запуск), продолжаем её, иначе — warm start.
if [ -n "$(ls -A "$RUN2/ckpt" 2>/dev/null)" ]; then
    echo "в $RUN2/ckpt есть чекпоинты — продолжаем фазу 2, а не начинаем заново"
    RESUME_ARGS=(--resume)
else
    RESUME_ARGS=(--init-from "$SRC_CKPT")
fi
# Как и в ночи #1: запуск из корня репозитория, иначе относительный `out_dir`
# из конфига уведёт чекпоинты в `rust/runs/night2`.
cd "$ROOT"
"$BIN" train \
    --config "$CONFIG" \
    --data "$DATA2" \
    --device gpu \
    "${RESUME_ARGS[@]}" \
    2>&1 | tee -a "$LOG"

step "готово"
tail -n 40 "$LOG" || true
