#!/usr/bin/env bash
# Продолжение ночи после нестабильности (шаг ~1500).
#
# Что случилось: на шаге 1497–1499 веса ушли в inf/NaN — loss скакнул 6.36 →
# 4.84 → inf. Защита (пропуск нефинитного шага) сработала, но она не спасает от
# уже испорченных параметров: следующий батч даёт NaN, и прогон останавливается.
# Поэтому здесь:
#
#   * веса берутся из целого чекпоинта шага 1000 через `--init-from` (warm
#     start), а не из испорченного состояния;
#   * lr снижен 3e-4 → 1.2e-4: взрыв случился на пике расписания;
#   * grad_clip 1.0 → 0.5 — вдвое короче шаг по норме градиента;
#   * ckpt_every 250 — при повторе теряем не 1000 шагов, а 250;
#   * бюджет 40M токенов (~3.9 ч при 2800 ток/с) — чтобы успеть до утра и
#     оставить время фазе 2.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/log.sh
source "$HERE/lib/log.sh"
RUST_DIR="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$RUST_DIR/.." && pwd)"
cd "$ROOT"

SRC_CKPT="$ROOT/runs/night1/ckpt"
RUN_DIR="$ROOT/runs/night1b"
CONFIG="$RUN_DIR/config.json"
LOG="$RUN_DIR/train.log"
rotate_log "$LOG"
BIN="$RUST_DIR/target/release/si"

export CUDA_PATH="${CUDA_PATH:-/opt/cuda}"

step() { printf '\n=== %s ===\n' "$*"; }

step "сборка release (cuda)"
( cd "$RUST_DIR" && cargo build --release -p si-cli --no-default-features --features cuda )

if [ -z "$(ls -A "$SRC_CKPT" 2>/dev/null)" ]; then
    echo "в $SRC_CKPT нет чекпоинтов — warm start невозможен" >&2
    exit 1
fi

if [ ! -f "$CONFIG" ]; then
    step "конфигурация продолжения"
    mkdir -p "$RUN_DIR"
    jq '.name = "night1b-cont"
        | .out_dir = "runs/night1b"
        | .train.lr = 0.00012
        | .train.grad_clip = 0.5
        | .train.ckpt_every = 250
        | .train.tokens_budget = 40000000
        | .train.max_steps = 19531' "$ROOT/runs/night1/config.json" > "$CONFIG"
fi

step "обучение (warm start из ночи #1)"
mkdir -p "$RUN_DIR"
if [ -n "$(ls -A "$RUN_DIR/ckpt" 2>/dev/null)" ]; then
    echo "в $RUN_DIR/ckpt есть чекпоинты — продолжаем"
    TRAIN_ARGS=(--resume)
else
    TRAIN_ARGS=(--init-from "$SRC_CKPT")
fi
"$BIN" train \
    --config "$CONFIG" \
    --data "$ROOT/runs/night1/data" \
    --device gpu \
    "${TRAIN_ARGS[@]}" \
    2>&1 | tee -a "$LOG"

step "готово"
tail -n 20 "$LOG" || true
