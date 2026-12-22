#!/bin/bash
# Safety net beside scripts/batch_queue.py: when no queue and no computation has run for 20 minutes,
# exits safely by default; set AUTO_SHUTDOWN=1 on rented GPU instances to shut the machine down.
# `touch <work>/no_shutdown` always disables shutdown.
#   tmux new -d -s guard "AUTO_SHUTDOWN=1 bash scripts/guard.sh /root/autodl-tmp/a082"
W=${1:?usage: guard.sh <work dir>}
idle=0
while true; do
  # anchored on the interpreter: the tmux server's command line is the `tmux new ... batch_queue.py` that started it;
  # torchrun starts its workers as `<venv>/bin/python -u -m a082...`
  if pgrep -f '^[^ ]*python[^ ]* scripts/batch_queue[.]py' >/dev/null \
     || pgrep -f '^[^ ]*python[0-9.]* (-u )?-m a082[.]' >/dev/null \
     || pgrep -f 'run_evaluation[.]py' >/dev/null; then
    idle=0
  else
    idle=$((idle + 1))
  fi
  if [ $idle -ge 4 ]; then
    if [ "${AUTO_SHUTDOWN:-0}" = "1" ] && [ ! -f "$W/no_shutdown" ]; then
      echo "$(date '+%F %T') guard: nothing ran for 20 min, shutting down" >> "$W/logs/queue.log"
      sync; shutdown; exit 0
    fi
    echo "$(date '+%F %T') guard: nothing ran for 20 min (auto-shutdown disabled; set AUTO_SHUTDOWN=1 to enable)" >> "$W/logs/queue.log"
    exit 0
  fi
  sleep 300
done
