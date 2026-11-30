#!/usr/bin/env bash
# verify.sh — готовность НАБЛЮДАЕМАЯ (счёт из журналов сессий Claude Code, не из слов агента)
# exit 0 = миссия закрыта (можно останавливать цикл)
# exit 1 = НЕ готово — цикл запускает следующую сессию
set -uo pipefail
N="${1:-500}"
MISSION="${2:-$HOME/arena_mission}"
FINDINGS="$MISSION/findings.md"
LOGDIR="$HOME/.claude/projects"
reasons=()

# 1) Счёт реальных web_search из транскриптов Claude Code
TOOL_COUNT=0
if [ -d "$LOGDIR" ]; then
  TOOL_COUNT=$(grep -ho '"name":"WebSearch"' "$LOGDIR"/*/*.jsonl 2>/dev/null | wc -l)
  TOOL_COUNT2=$(grep -ho '"name":"web_search"' "$LOGDIR"/*/*.jsonl 2>/dev/null | wc -l)
  TOOL_COUNT=$((TOOL_COUNT + TOOL_COUNT2))
fi

# 2) Счёт строк-маркеров в findings.md (последний маркер)
MARKER=0
if [ -f "$FINDINGS" ]; then
  M=$(grep -oE '\[[0-9]+/500\]' "$FINDINGS" | tail -1 | tr -dc '0-9/' | cut -d/ -f1)
  MARKER="${M:-0}"
fi

# 3) URL-ов в findings.md
URLS=0
[ -f "$FINDINGS" ] && URLS=$(grep -coE 'https?://' "$FINDINGS")

echo "verify: web_search в журналах=$TOOL_COUNT | маркер findings=[$MARKER/500] | URL=$URLS"

(( TOOL_COUNT >= N )) || reasons+=("реальных web_search: $TOOL_COUNT < $N (счёт из транскриптов ~/.claude/projects)")
(( MARKER >= N ))   || reasons+=("маркер findings.md: [$MARKER/500] — агент не довёл счётчик")
(( URLS >= 150 ))   || reasons+=("в findings.md всего $URLS URL (<150) — находки не зафиксированы")
[ -f "$MISSION/report.md" ] || reasons+=("нет report.md — финальный отчёт не написан")

if ((${#reasons[@]})); then
  printf 'НЕ ГОТОВО:\n' >&2
  printf ' - %s\n' "${reasons[@]}" >&2
  exit 1
fi
echo "ГОТОВО: $TOOL_COUNT реальных web_search (>= $N), findings и report.md на месте."
exit 0
