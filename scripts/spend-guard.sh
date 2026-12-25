# Spending limit for scripts/train-three.sh, which reads this file in once $WORK, $PRICE and
# `say` exist. A rented GPU costs money every minute, also when idle or after a failure.
MAX_DOLLARS=${MAX_DOLLARS:-8}      # with preparation, checks and disk
DISK_PRICE=${DISK_PRICE:-0.02}     # dollars per hour for 120 GB
GRACE=${GRACE:-45}                 # minutes to copy the results before the machine stops itself
mkdir -p "$WORK/checks"
limit="$WORK/checks/limit-reached-$$"

minutes() { cat "$WORK/minutes" 2>/dev/null || echo 0; }
spent() { python3 -c "print(round($(minutes) / 60 * ($PRICE + $DISK_PRICE), 2))"; }

# Counts the minutes, over all starts of the script, and ends the work at the limit.
guard() {
  while sleep 60; do
    echo $(($(minutes) + 1)) > "$WORK/minutes.new"
    mv "$WORK/minutes.new" "$WORK/minutes"
    if python3 -c "import sys; sys.exit($(spent) < $MAX_DOLLARS)"; then
      touch "$limit"
      pkill -f kaggle/train_gpu.py
      pkill -f nova-overnight.sh
      pkill -f binpack-text
      pkill -f huggingface.co
    fi
  done
}

# The work is over, for whatever reason: time to copy, then no more GPU money.
finish() {
  say "$*; spent about \$$(spent). Copy $WORK/out, then DELETE this machine"
  if [ -z "${RUNPOD_POD_ID:-}" ]; then
    say "not on RunPod: it will NOT stop by itself"
    exit
  fi
  say "stopping itself in $GRACE minutes"
  sleep $((GRACE * 60))
  if [ -e "$WORK/keep" ]; then
    say "kept running because of $WORK/keep"
    exit
  fi
  runpodctl pod stop "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID" \
    || say "COULD NOT STOP ITSELF: stop it by hand"
  exit
}

over() { if [ -e "$limit" ]; then finish "STOPPED at the \$$MAX_DOLLARS limit"; fi; }

# WEIGHTS="basic=1.75" gives that training 1.75 times the hours of the others.
weight() { case " ${WEIGHTS:-} " in *" $1="*) w=" $WEIGHTS "; w=${w#* "$1"=}; echo "${w%% *}" ;; *) echo 1 ;; esac; }
# The hours of a training with weight 1, for the trainings named: at most $HOURS, and only what
# the money left pays for, with half an hour to spare. Decided once.
fair_hours() {
  local sum=0 run
  for run in "$@"; do sum="$sum + $(weight "$run")"; done
  [ -e "$WORK/hours" ] || python3 -c "
left = ($MAX_DOLLARS - $(spent)) / ($PRICE + $DISK_PRICE) - 0.5
print(round(max(0.01, min($HOURS, left / ($sum))), 2))" > "$WORK/hours"
  cat "$WORK/hours"
}

# What must be right before anything is paid for by the hour.
machine_ok() {
  [ -n "${ALLOW_CPU:-}" ] && return
  nvidia-smi >/dev/null 2>&1 || finish "STOPPED: no working NVIDIA card"
  if [ ! -e "$WORK/data-ready" ]; then
    [ "$(df -Pk "$WORK" | awk 'NR==2 {print int($4 / 1048576)}')" -ge 105 ] \
      || finish "STOPPED: under 105 GB free in $WORK"
  fi
}
