#!/usr/bin/env bash
# Ночь #1 — текстовый прогон research-модели.
#
# Порядок шагов намеренно идемпотентен: повторный запуск не пересобирает
# токены (если `tokens.bin` уже есть) и подхватывает последний чекпоинт
# (`--resume`), поэтому скрипт же используется для «домазать следующей ночью».
#
# Использование:
#   scripts/night1.sh                # подготовить данные (если нужно) и учить
#   scripts/night1.sh --prepare-only # только данные
#   scripts/night1.sh --dry-run      # проверить конфигурацию без модели
#
# Логи: runs/night1/train.log, метрики — runs/night1/metrics.jsonl (пишет тренер),
# чекпоинты — runs/night1/ckpt/.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/log.sh
source "$HERE/lib/log.sh"
# `rust/scripts/night1.sh`: RUST_DIR — это `rust/`, ROOT — корень репозитория,
# где живут `runs/` и `data/corpus/`. Собрать их местами нельзя: cargo-бинарник
# лежит в `rust/target/`, а артефакты прогона — рядом с данными наверху.
RUST_DIR="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$RUST_DIR/.." && pwd)"
cd "$RUST_DIR"

RUN_DIR="$ROOT/runs/night1"
DATA_DIR="$RUN_DIR/data"
CORPUS_DIR="$ROOT/data/corpus"
CONFIG="$RUN_DIR/config.json"
BIN="$RUST_DIR/target/release/si"

# Сколько задач mathgen подмешать в корпус. Они дают формат «вопрос → решение →
# ответ», то есть учат не только ответу, но и ходу решения.
#
# Пропорция: генератор должен занимать ~25–30% токенов, остальное — скачанные
# корпуса (математика + образовательный текст). Одна задача ≈ 92 токена, значит
# 250 000 задач ≈ 23M токенов ≈ 28% от корпуса в ~83M токенов.
MATHGEN=250000

MODE="${1:-train}"

export CUDA_PATH="${CUDA_PATH:-/opt/cuda}"

step() { printf '\n=== %s ===\n' "$*"; }

step "сборка release (cuda)"
cargo build --release -p si-cli --no-default-features --features cuda

if [ ! -f "$CONFIG" ]; then
    step "генерация конфигурации ночи"
    mkdir -p "$RUN_DIR"
    cargo run -q -p si-cli --example night_config > "$CONFIG"
fi

if [ ! -f "$DATA_DIR/tokens.bin" ]; then
    step "подготовка данных (BPE + токенизация)"
    mkdir -p "$DATA_DIR"
    "$BIN" prepare-data \
        --corpus "$CORPUS_DIR" \
        --out "$DATA_DIR" \
        --vocab 16384 \
        --mathgen "$MATHGEN" \
        --min-tokens 50
else
    step "данные уже готовы: $DATA_DIR/tokens.bin"
fi

if [ "$MODE" = "--prepare-only" ]; then
    step "готово (только данные)"
    exit 0
fi

if [ "$MODE" = "--dry-run" ]; then
    step "проверка конфигурации"
    "$BIN" train --config "$CONFIG" --data "$DATA_DIR" --device gpu --dry-run
    exit 0
fi

step "обучение"
mkdir -p "$RUN_DIR"
LOG="$RUN_DIR/train.log"
rotate_log "$LOG"
echo "лог: $LOG"
# Запуск из корня репозитория, а не из `rust/`: `out_dir` в конфиге —
# относительный ("runs/night1"), поэтому от cwd зависит, куда лягут
# чекпоинты. Первая попытка ночи из-за этого писала их в `rust/runs/night1`,
# и `--resume` их не находил. `cfg_hash` от cwd не зависит (в нём строка
# out_dir), так что resume продолжает корректно.
cd "$ROOT"
"$BIN" train \
    --config "$CONFIG" \
    --data "$DATA_DIR" \
    --device gpu \
    --resume \
    2>&1 | tee -a "$LOG"

step "готово"
tail -n 40 "$LOG" || true
