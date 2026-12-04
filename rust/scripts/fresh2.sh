#!/usr/bin/env bash
# Продление fresh1: ещё 1-2 ч на НОВЫХ данных.
#
# Что нового относительно fresh1:
#   * новый каталог runs/fresh2;
#   * датасет: тот же корпус + mathgen с ДРУГИМ seed (новые задачи), а
#     токенизатор копируется готовый из runs/fresh1/data/tokenizer.json —
#     веса fresh1 остаются совместимы ( --tokenizer отключает обучение BPE );
#   * старт с весов fresh1 через --init-from runs/fresh1/ckpt (шаг 0, свежий
#     оптимизатор, новое расписание); при наличии своих чекпоинтов в
#     runs/fresh2/ckpt — обычный --resume;
#   * lr снижен 3e-4 → 1e-4 (продолжение, пик позади), warmup 1000 (loop-модель
#     требует warmup >= 1000, иначе exit-gate схлопывается — THEORY §2);
#
# Использование:
#   scripts/fresh2.sh                  # данные (если нужно) + обучение
#   scripts/fresh2.sh --prepare-only   # только данные
#   scripts/fresh2.sh --dry-run        # проверка конфигурации без модели
#   scripts/fresh2.sh --fresh-config   # перегенерировать config.json
#
# Переменные окружения:
#   HOURS           длительность продления, по умолчанию 2
#   TOKENS_PER_SEC  замеренная скорость fresh1 (средняя за ночь ~2340), по умолчанию 2300
#   MATHGEN         сколько новых задач генератора, по умолчанию 100000 ("немного")
#   MATHGEN_SEED    корневой seed генератора (новый!), по умолчанию 4242
#   SEQ_LEN, MICRO_BATCH — форма батча для пересчёта бюджета в шаги

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/log.sh
source "$HERE/lib/log.sh"
RUST_DIR="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$RUST_DIR/.." && pwd)"
cd "$RUST_DIR"

RUN_DIR="$ROOT/runs/fresh2"
DATA_DIR="$RUN_DIR/data"
CORPUS_DIR="$ROOT/data/corpus-fresh2"
CONFIG="$RUN_DIR/config.json"
BIN="$RUST_DIR/target/release/si"
SRC_CKPT="$ROOT/runs/fresh1/ckpt"
SRC_TOKENIZER="$ROOT/runs/fresh1/data/tokenizer.json"

HOURS="${HOURS:-2}"
TOKENS_PER_SEC="${TOKENS_PER_SEC:-2300}"
MATHGEN="${MATHGEN:-100000}"
MATHGEN_SEED="${MATHGEN_SEED:-4242}"
SEQ_LEN="${SEQ_LEN:-512}"
MICRO_BATCH="${MICRO_BATCH:-4}"

MODE="${1:-train}"
export CUDA_PATH="${CUDA_PATH:-/opt/cuda}"

step() { printf '\n=== %s ===\n' "$*"; }

TOKENS_PER_STEP=$((SEQ_LEN * MICRO_BATCH))
read -r BUDGET STEPS <<<"$(awk \
    -v tps="$TOKENS_PER_SEC" -v h="$HOURS" -v ts="$TOKENS_PER_STEP" \
    'BEGIN { b = tps * h * 3600; printf "%d %d", b, b / ts }')"

step "бюджет продления"
printf '  скорость:      %s ток/с (средняя fresh1 за ночь)\n' "$TOKENS_PER_SEC"
printf '  длительность:  %s ч\n' "$HOURS"
printf '  бюджет:        %s токенов = %s шагов (%s ток/шаг)\n' \
    "$BUDGET" "$STEPS" "$TOKENS_PER_STEP"
printf '  старт:         --init-from %s (или --resume своих чекпоинтов)\n' "$SRC_CKPT"

step "сборка release (cuda)"
cargo build --release -p si-cli --no-default-features --features cuda

if [ ! -f "$CONFIG" ] || [ "$MODE" = "--fresh-config" ]; then
    step "генерация конфигурации с нуля"
    mkdir -p "$RUN_DIR"
    cargo run -q -p si-cli --example night_config | jq \
        --argjson budget "$BUDGET" \
        --argjson steps "$STEPS" \
        --argjson seed "$MATHGEN_SEED" \
        '.name = "fresh2-cont"
         | .out_dir = "runs/fresh2"
         | .train.tokens_budget = $budget
         | .train.max_steps = $steps
         | .train.seed = $seed
         | .train.lr = 0.0001
         | .train.warmup_steps = 1000
         | .train.ckpt_every = 1000
         | .train.ckpt_keep = 5
         | .train.eval_every = 500' >"$CONFIG"
fi

if [ ! -f "$DATA_DIR/tokens.bin" ]; then
    step "подготовка НОВЫХ данных (тот же токенизатор, новый seed mathgen)"
    mkdir -p "$DATA_DIR"
    "$BIN" prepare-data \
        --corpus "$CORPUS_DIR" \
        --out "$DATA_DIR" \
        --tokenizer "$SRC_TOKENIZER" \
        --mathgen "$MATHGEN" \
        --seed "$MATHGEN_SEED" \
        --min-tokens 50
else
    step "данные уже готовы: $DATA_DIR/tokens.bin"
fi

if [ "$MODE" = "--prepare-only" ]; then
    step "готово (только данные)"
    jq -r '"токенов: \(.tokens)  документов: \(.documents)"' "$DATA_DIR/meta.json"
    exit 0
fi

if [ "$MODE" = "--dry-run" ]; then
    step "проверка конфигурации"
    "$BIN" train --config "$CONFIG" --data "$DATA_DIR" --device gpu --dry-run
    exit 0
fi

step "обучение (продолжение fresh1)"
mkdir -p "$RUN_DIR"
LOG="$RUN_DIR/train.log"
rotate_log "$LOG"
echo "лог: $LOG"

if [ -n "$(ls -A "$RUN_DIR/ckpt" 2>/dev/null)"; then
    TRAIN_ARGS=(--resume)
    echo "есть чекпоинты fresh2 — продолжаем с последнего"
else
    TRAIN_ARGS=(--init-from "$SRC_CKPT")
    echo "чекпоинтов fresh2 нет — веса из $SRC_CKPT"
fi

cd "$ROOT"
exec "$BIN" train \
    --config "$CONFIG" \
    --data "$DATA_DIR" \
    --device gpu \
    "${TRAIN_ARGS[@]}" 2>&1 | tee -a "$LOG"
