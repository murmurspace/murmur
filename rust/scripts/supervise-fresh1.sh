#!/usr/bin/env bash
# Надзор за ночным прогоном fresh1: перезапускает обучение после сбоя.
#
# fresh1.sh сам передаёт --resume, поэтому рестарт — это просто повторный
# вызов скрипта: с чекпоинтами в runs/fresh1/ckpt обучение продолжится,
# без них — стартует с нуля (это нормально только на самой первой попытке).
#
# Первая попытка идёт с --fresh-config и HOURS (бюджет считаем под 10 ч),
# последующие — с уже существующим runs/fresh1/config.json, чтобы бюджет
# и max_steps не пересчитывались заново на каждом рестарте.
#
# Использование:
#   scripts/supervise-fresh1.sh [макс_попыток]
#   HOURS=10 scripts/supervise-fresh1.sh 40

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRIES="${1:-40}"
export HOURS="${HOURS:-10}"

first=1
for i in $(seq 1 "$TRIES"); do
    echo "=== попытка $i из $TRIES: $(date '+%H:%M:%S') ==="
    rc=0
    if [ "$first" -eq 1 ]; then
        HOURS="$HOURS" bash "$HERE/fresh1.sh" --fresh-config || rc=$?
        first=0
    else
        bash "$HERE/fresh1.sh" || rc=$?
    fi
    if [ "$rc" -eq 0 ]; then
        echo "=== обучение завершилось штатно на попытке $i ==="
        exit 0
    fi
    echo "=== попытка $i упала (exit $rc), перезапуск через 10 с ==="
    sleep 10
done

echo "=== исчерпаны $TRIES попыток — нужен человек ===" >&2
exit 1
