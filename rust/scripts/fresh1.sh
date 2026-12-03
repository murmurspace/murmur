#!/usr/bin/env bash
# Ночь «с нуля» — чистый прогон исправленной архитектуры.
#
# Отличие от night1.sh / night2.sh: НИКАКОГО warm start.
#   * нет --init-from;
#   * не читаются чекпоинты runs/night1, runs/night1b, runs/night2;
#   * старт со случайной инициализации (seed из конфига), модель учится только
#     на этом корпусе и только с этим cfg_hash.
#
# Причина: прежние веса выучены на сломанной архитектуре (decay без
# smooth-clamp, CE с 0*(-inf)=NaN, TF32-взрыв при решении треугольной системы,
# кривые границы документов). Переносить их — значит переносить мусор.
#
# Использование:
#   scripts/fresh1.sh                  # данные (если нужно) + обучение
#   scripts/fresh1.sh --prepare-only   # только данные
#   scripts/fresh1.sh --dry-run        # проверка конфигурации без модели
#   scripts/fresh1.sh --fresh-config   # перегенерировать config.json
#
# Переменные окружения:
#   HOURS           длительность прогона (бюджет считается из неё), по умолчанию 8
#   TOKENS_PER_SEC  замеренная скорость, по умолчанию 1842 (si bench с блочной
#                   подстановкой на боевой конфигурации; было 2797 у ночи 2, но
#                   та скорость — на неустойчивом ряде f32, который давал NaN)
#   MATHGEN         сколько задач генератора подмешать, по умолчанию 350000
#   MATHGEN_SEED    корневой seed генератора, по умолчанию 2031
#   SEQ_LEN, MICRO_BATCH — форма батча для пересчёта бюджета в шаги

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/log.sh
source "$HERE/lib/log.sh"
RUST_DIR="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$RUST_DIR/.." && pwd)"
cd "$RUST_DIR"

RUN_DIR="$ROOT/runs/fresh1"
DATA_DIR="$RUN_DIR/data"
CORPUS_DIR="$ROOT/data/corpus"
CONFIG="$RUN_DIR/config.json"
BIN="$RUST_DIR/target/release/si"

HOURS="${HOURS:-8}"
TOKENS_PER_SEC="${TOKENS_PER_SEC:-1842}"
MATHGEN="${MATHGEN:-350000}"
MATHGEN_SEED="${MATHGEN_SEED:-2031}"
SEQ_LEN="${SEQ_LEN:-512}"
MICRO_BATCH="${MICRO_BATCH:-4}"

MODE="${1:-train}"
export CUDA_PATH="${CUDA_PATH:-/opt/cuda}"

step() { printf '\n=== %s ===\n' "$*"; }

# Бюджет в токенах и шагах из замеренной скорости. Считаем в awk, чтобы не
# зависеть от bc: tokens = tok/s * часы * 3600, steps = tokens / (seq*micro).
TOKENS_PER_STEP=$((SEQ_LEN * MICRO_BATCH))
read -r BUDGET STEPS <<<"$(awk \
    -v tps="$TOKENS_PER_SEC" -v h="$HOURS" -v ts="$TOKENS_PER_STEP" \
    'BEGIN { b = tps * h * 3600; printf "%d %d", b, b / ts }')"

step "бюджет"
printf '  скорость:      %s ток/с (замер: блочная подстановка)\n' "$TOKENS_PER_SEC"
printf '  длительность:  %s ч\n' "$HOURS"
printf '  бюджет:        %s токенов = %s шагов (%s ток/шаг)\n' \
    "$BUDGET" "$STEPS" "$TOKENS_PER_STEP"
printf '  старт:         С НУЛЯ (warm start отключён)\n'

step "сборка release (cuda)"
cargo build --release -p si-cli --no-default-features --features cuda

# Конфиг: берём свежий шаблон из примера (он печатает RunConfig в JSON) и правим
# только зависящее от бюджета. НИКОГДА не наследуем старый config.json: вместе с
# бюджетом приехали бы чужой out_dir и чужой cfg_hash.
#
# `ckpt_keep = 5` — retention: при `ckpt_every = 1000` и ночном бюджете в 25 903
# шага каталог иначе накопил бы 26 чекпоинтов по ~550 МБ (модель 200 + оптимизатор
# 200 + метаданные) ≈ 14 ГБ. Пять последних по шагу плюс лучший по val — этого
# хватает и для `--resume`, и для сравнения прогонов; `None` (прежнее умолчание)
# оставлял всё.
if [ ! -f "$CONFIG" ] || [ "$MODE" = "--fresh-config" ]; then
    step "генерация конфигурации с нуля"
    mkdir -p "$RUN_DIR"
    cargo run -q -p si-cli --example night_config | jq \
        --argjson budget "$BUDGET" \
        --argjson steps "$STEPS" \
        --argjson seed "$MATHGEN_SEED" \
        '.name = "fresh1-scratch"
         | .out_dir = "runs/fresh1"
         | .train.tokens_budget = $budget
         | .train.max_steps = $steps
         | .train.seed = $seed
         | .train.lr = 0.0003
         | .train.warmup_steps = 1000
         | .train.ckpt_every = 1000
         | .train.ckpt_keep = 5
         | .train.eval_every = 500' >"$CONFIG"
fi

if [ ! -f "$DATA_DIR/tokens.bin" ]; then
    step "подготовка данных (BPE + токенизация)"
    mkdir -p "$DATA_DIR"
    "$BIN" prepare-data \
        --corpus "$CORPUS_DIR" \
        --out "$DATA_DIR" \
        --vocab 16384 \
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

step "обучение с нуля"
mkdir -p "$RUN_DIR"
LOG="$RUN_DIR/train.log"
rotate_log "$LOG"
echo "лог: $LOG"

# Защита от случайного warm start: этот скрипт обязан работать без --init-from.
#
# Проверяем **аргументы запуска**, а не текст файла. Прежняя версия грепала сам
# `fresh1.sh` на подстроку `--init-from` — и находила её в собственных
# комментариях (шапка скрипта и это самое объяснение), поэтому страж срабатывал
# всегда: `bash scripts/fresh1.sh` падал с «внутренняя ошибка» и до обучения не
# доходил. Проверка аргументов ловит настоящую причину (флаг в командной строке)
# и не зависит от того, что написано в комментариях.
TRAIN_ARGS=(
    --config "$CONFIG"
    --data "$DATA_DIR"
    --device gpu
    --resume
)
for arg in "${TRAIN_ARGS[@]}"; do
    if [ "$arg" = "--init-from" ]; then
        echo "внутренняя ошибка: fresh1.sh не должен передавать --init-from" >&2
        exit 1
    fi
done

# out_dir относительный, поэтому запускать только из корня репозитория:
# иначе чекпоинты лягут в rust/runs/fresh1 и --resume их не найдёт.
cd "$ROOT"
exec "$BIN" train "${TRAIN_ARGS[@]}" 2>&1 | tee -a "$LOG"
