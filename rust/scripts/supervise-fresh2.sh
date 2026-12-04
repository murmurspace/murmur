#!/usr/bin/env bash
# Надзор за продлением fresh2: перезапускает обучение после сбоя.
#
# fresh2.sh сам выбирает --resume (свои чекпоинты) или --init-from fresh1,
# поэтому рестарт — просто повторный вызов.
#
# Использование:
#   scripts/supervise-fresh2.sh [макс_попыток]
#   HOURS=2 scripts/supervise-fresh2.sh 20

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRIES="${1:-20}"
export HOURS="${HOURS:-2}"
export TOKENS_PER_SEC="${TOKENS_PER_SEC:-2300}"

for i in $(seq 1 "$TRIES"); do
    echo "=== попытка $i из $TRIES: $(date '+%H:%M:%S') ==="
    rc=0
    bash "$HERE/fresh2.sh" || rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "=== продление завершилось штатно на попытке $i ==="
        exit 0
    fi
    echo "=== попытка $i упала (exit $rc), перезапуск через 10 с ==="
    sleep 10
done

echo "=== исчерпаны $TRIES попыток — нужен человек ===" >&2
exit 1
