#!/usr/bin/env bash
# install.sh — ЕДИНАЯ команда развёртывания миссии «ПЯТЬСОТ» в codespace / на ПК
# Запуск:  bash install.sh   (или: gh api ... | base64 -d | bash — см. инструкцию)
set -euo pipefail
MISSION="$HOME/arena_mission"
REPO="Ayt1741/hranilishe"
BRANCH="main"
mkdir -p "$MISSION"

echo "== 1/4 Скачиваю файлы миссии из $REPO =="
for f in ПРОМТ.md verify.sh run.sh; do
  gh api "repos/$REPO/contents/mission/$f" -q .content | base64 -d > "$MISSION/$f"
  echo "   ok: $f"
done
chmod +x "$MISSION/verify.sh" "$MISSION/run.sh"

echo "== 2/4 Ставлю Stop-hook (не даёт сессии закончиться молча) =="
mkdir -p "$MISSION/.claude/hooks"
cat > "$MISSION/.claude/hooks/stop-check.sh" << 'HOOK'
#!/usr/bin/env bash
input=$(cat)
[ "$(echo "$input" | jq -r '.stop_hook_active')" = "true" ] && exit 0
M="$HOME/arena_mission"
[ -f "$M/state.md" ] || exit 0
if ! grep -qE 'СЕССИЯ ЗАВЕРШЕНА|СТОП-СИГНАЛ|МИССИЯ ЗАКРЫТА' "$M/state.md" 2>/dev/null; then
  echo "Сессия не вывела статус по §5. Допиши находки, обнови state.md и выведи статус." >&2
  exit 2
fi
exit 0
HOOK
chmod +x "$MISSION/.claude/hooks/stop-check.sh"
cat > "$MISSION/.claude/settings.json" << 'SET'
{"hooks":{"Stop":[{"hooks":[{"type":"command","command":"bash $HOME/arena_mission/.claude/hooks/stop-check.sh","timeout":30}]}]}}
SET
echo "   ok: Stop-hook установлен (settings.json в $MISSION/.claude)"

echo "== 3/4 Проверяю модель =="
MODEL="${MODEL:-claude-opus-5-5}"
if ! claude --model "$MODEL" -p "скажи ОК" >/dev/null 2>&1; then
  echo "   ! модель $MODEL не принята — пробую claude-opus-4-5"
  MODEL="claude-opus-4-5"
fi
echo "   модель: $MODEL"

echo "== 4/4 Запускаю Ralph-цикл в tmux (работает, даже если закроешь терминал) =="
tmux kill-session -t mission500 2>/dev/null || true
tmux new-session -d -s mission500 "MODEL=$MODEL bash $MISSION/run.sh 2>&1 | tee $MISSION/cycle.log"
echo
echo "Готово. Цикл работает в tmux-сессии 'mission500'."
echo "  Смотреть:   tmux attach -t mission500        (отключиться: Ctrl+B затем D)"
echo "  Прогресс:   tail -f $MISSION/cycle.log"
echo "  Счётчик:    bash $MISSION/verify.sh 500 $MISSION"
echo "  Стоимость:  в Claude Code команда /cost   (бюджет: \$100, цель \$40–70)"
echo "  СТОП:       tmux kill-session -t mission500"
