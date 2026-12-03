#!/usr/bin/env bash
# Разделяемые помощники для ночных скриптов (подключается через `source`).
#
# Зачем отдельный файл: `train.log` пишется не тренером, а оболочкой
# (`... 2>&1 | tee -a "$LOG"`), поэтому ротация — забота скрипта, а не Rust.
# Логи ночей 1/1b/2 выросли до 403 МБ: `tee -a` в один файл без ограничения —
# это диск и время на `grep`, а старые записи в нём всё равно не нужны.

# Порог ротации по умолчанию, МиБ.
SI_LOG_MAX_MIB="${SI_LOG_MAX_MIB:-64}"

# Ротировать лог, если он больше порога.
#
#   rotate_log /path/to/train.log [порог_МиБ]
#
# Файл переименовывается в `train.log.1` (предыдущий `.1` уходит в `.2`), так
# что свежий лог всегда `train.log`, а история — два предыдущих отрезка.
# Ничего не удаляется и не сжимается: `gzip` ночью — лишняя нагрузка на CPU,
# который нужен обучению.
rotate_log() {
    local log="$1"
    local max_mib="${2:-$SI_LOG_MAX_MIB}"

    [ -f "$log" ] || return 0

    local size_bytes
    size_bytes="$(stat -c %s "$log" 2>/dev/null || echo 0)"
    local max_bytes=$((max_mib * 1024 * 1024))
    [ "$size_bytes" -gt "$max_bytes" ] || return 0

    local mib=$((size_bytes / 1024 / 1024))
    if [ -f "$log.1" ]; then
        mv -f "$log.1" "$log.2"
    fi
    mv -f "$log" "$log.1"
    printf 'лог %s (%s МиБ) ротирован в %s.1\n' "$log" "$mib" "$log"
}
