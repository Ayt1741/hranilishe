#!/usr/bin/env bash
# run.sh — Ralph-цикл: fresh-сессии Claude Code, пока verify.sh не скажет ГОТОВО
# Память между сессиями: ~/arena_mission/findings.md + state.md
set -uo pipefail
MISSION="${MISSION:-$HOME/arena_mission}"
MODEL="${MODEL:-claude-opus-5-5}"
MAX_SESSIONS="${MAX_SESSIONS:-30}"   # жёсткий потолок сессий (безопасность)
BUDGET_NOTE="контроль стоимости: смотри /cost; цель — уложиться в \$100"
mkdir -p "$MISSION"
cd "$MISSION"   # важно: Claude Code читает .claude/settings.json из рабочей папки

echo "=== RALPH-ЦИКЛ МИССИИ «ПЯТЬСОТ» | модель: $MODEL | макс. сессий: $MAX_SESSIONS ==="

for i in $(seq 1 "$MAX_SESSIONS"); do
  if bash "$MISSION/verify.sh" 500 "$MISSION"; then
    echo "=== МИССИЯ ЗАКРЫТА после $((i-1)) сессий ==="
    exit 0
  fi
  echo "--- Сессия $i из $MAX_SESSIONS ($BUDGET_NOTE) ---"
  # Фолбэк модели: если --model отклонён, CLI сам подставит дефолт
  claude -p "$(cat "$MISSION/ПРОМТ.md")" \
    --model "$MODEL" \
    --dangerously-skip-permissions \
    >> "$MISSION/sessions.log" 2>&1 || echo "сессия $i завершилась с ошибкой, продолжаю"
  sleep 3
done

bash "$MISSION/verify.sh" 500 "$MISSION" && { echo "ГОТОВО после $MAX_SESSIONS сессий"; exit 0; }
echo "!!! Потолок $MAX_SESSIONS сессий достигнут, verify.sh всё ещё красный — нужен оператор" >&2
exit 1
