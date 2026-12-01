#!/bin/bash
set -u
RUNDIR=/home/jake/src/llama-tt/runs
BIN=/home/jake/src/llama-tt/build/bin
MODEL=/home/jake/src/llama-tt/models/SmolLM2-135M-Instruct-Q8_0.gguf
export TT_METAL_HOME=/home/jake/tt-metal
export TT_METAL_RUNTIME_ROOT=/home/jake/tt-metal
export LD_LIBRARY_PATH="$BIN:/home/jake/tt-metal/build_Release/lib:${LD_LIBRARY_PATH:-}"
export GGML_METALIUM_PRINT_REJECTED_OPS=1

D="/sys/class/tenstorrent/tenstorrent!0"
H=$(ls -d "$D"/device/hwmon/hwmon* | head -1)

read_hwmon() {
  local p t c
  p=$(cat "$H/power1_input")
  t=$(cat "$H/temp1_input")
  c=$(cat "$H/curr1_input")
  printf "%s %7.1f %9s %6s %6s %6.1f %7s %8s %6.1f %s\n" \
    "$(date +%T)" \
    "$(echo "$p/1000000" | bc -l)" \
    "$(cat "$D/tt_aiclk")" \
    "$(cat "$D/tt_arcclk")" \
    "$(cat "$D/tt_axiclk")" \
    "$(echo "$t/1000" | bc -l)" \
    "$(cat "$H/fan1_input")" \
    "$(cat "$H/in0_input")" \
    "$(echo "$c/1000" | bc -l)" \
    "$(cat "$D/tt_heartbeat")"
}

echo "# baseline $(date "+%F %T %Z") fw=$(cat "$D/tt_fw_bundle_ver") power_policy=$(cat /sys/module/tenstorrent/parameters/power_policy) kmd=$(cat /sys/module/tenstorrent/version)" > "$RUNDIR/hwmon.log"
echo "time      power_W aiclk_MHz arcclk axiclk temp_C fan_rpm vcore_mV curr_A heartbeat" >> "$RUNDIR/hwmon.log"
read_hwmon | tee -a "$RUNDIR/hwmon.log" > "$RUNDIR/hwmon-baseline.txt"

dmesg -T > "$RUNDIR/dmesg-before.txt" 2>"$RUNDIR/dmesg-before.err" || true

rm -f "$RUNDIR/stop-monitor" "$RUNDIR/TEMP_ABORT" "$RUNDIR/KERNEL_ABORT"

# hwmon monitor: stop the test if temp exceeds 85 C
(
  while [ ! -f "$RUNDIR/stop-monitor" ]; do
    line=$(read_hwmon)
    echo "$line" >> "$RUNDIR/hwmon.log"
    temp=$(echo "$line" | awk '{print $6}')
    over=$(echo "$temp" | awk '{print ($1+0>85)?1:0}')
    if [ "$over" = 1 ]; then
      echo "TEMP_ABORT ${temp}C at $(date "+%F %T %Z")" | tee "$RUNDIR/TEMP_ABORT" >> "$RUNDIR/hwmon.log"
      pkill -INT -f "$BIN/llama-cli|$BIN/llama-bench" || true
      sleep 2
      pkill -KILL -f "$BIN/llama-cli|$BIN/llama-bench" || true
      break
    fi
    # kernel error check (best-effort, no sudo)
    if dmesg 2>/dev/null | tail -80 | grep -Eiq 'AER|-121|tenstorrent.*fault|accelerator fault|TT_Z_ERROR'; then
      dmesg -T 2>/dev/null | tail -80 | grep -Ei 'AER|-121|tenstorrent|fault|TT_Z' > "$RUNDIR/KERNEL_ABORT" || true
      echo "KERNEL_ABORT at $(date "+%F %T %Z")" >> "$RUNDIR/hwmon.log"
      pkill -INT -f "$BIN/llama-cli|$BIN/llama-bench" || true
      sleep 2
      pkill -KILL -f "$BIN/llama-cli|$BIN/llama-bench" || true
      break
    fi
    sleep 2
  done
) &
echo $! > "$RUNDIR/hwmon.pid"

hard_deadline=$(date -d "20:48:00" +%s)

run_one() {
  local name="$1"; shift
  local logfile="$RUNDIR/$name.log"
  echo "==== $name start $(date "+%F %T %Z") ====" | tee "$logfile"
  echo "cmd: $*" | tee -a "$logfile"
  if [ "$(date +%s)" -ge "$hard_deadline" ]; then
    echo "SKIP $name: past 20:48 hard stop" | tee -a "$logfile"
    return 99
  fi
  # remaining seconds until hard deadline, cap at 600
  local remain=$(( hard_deadline - $(date +%s) ))
  if [ "$remain" -gt 600 ]; then remain=600; fi
  if [ "$remain" -lt 30 ]; then
    echo "SKIP $name: only ${remain}s left" | tee -a "$logfile"
    return 99
  fi
  timeout --signal=INT --kill-after=20s "$remain" "$@" >>"$logfile" 2>&1
  local ec=$?
  echo "==== $name exit $ec $(date "+%F %T %Z") ====" | tee -a "$logfile"
  return $ec
}

CLI_EC=0
run_one llama-cli \
  "$BIN/llama-cli" \
  -m "$MODEL" \
  -ngl 99 -nkvo -n 32 -no-cnv \
  -p "Write a one-sentence greeting to a new colleague." \
  --seed 1 -c 512 \
  || CLI_EC=$?

echo "$CLI_EC" > "$RUNDIR/llama-cli.exit"

# Optional bench + trace only if cli succeeded and time remains before 20:40
now=$(date +%s)
cutoff_extra=$(date -d "20:40:00" +%s)
if [ "$CLI_EC" -eq 0 ] && [ "$now" -lt "$cutoff_extra" ]; then
  run_one llama-bench \
    "$BIN/llama-bench" \
    -m "$MODEL" \
    -ngl 99 -nkvo -p 64 -n 32 \
    || true
  now=$(date +%s)
  if [ "$now" -lt "$cutoff_extra" ]; then
    export GGML_METALIUM_TRACE=1
    run_one llama-cli-trace \
      "$BIN/llama-cli" \
      -m "$MODEL" \
      -ngl 99 -nkvo -n 32 -no-cnv \
      -p "Write a one-sentence greeting to a new colleague." \
      --seed 1 -c 512 \
      || true
    unset GGML_METALIUM_TRACE
  fi
else
  echo "skipping bench/trace (cli_ec=$CLI_EC now=$(date "+%T"))" | tee "$RUNDIR/skip-extra.txt"
fi

# stop monitor
touch "$RUNDIR/stop-monitor"
sleep 3
wait "$(cat "$RUNDIR/hwmon.pid")" 2>/dev/null || true

dmesg -T > "$RUNDIR/dmesg-after.txt" 2>"$RUNDIR/dmesg-after.err" || true
if [ -f "$RUNDIR/dmesg-before.txt" ] && [ -f "$RUNDIR/dmesg-after.txt" ]; then
  diff -u "$RUNDIR/dmesg-before.txt" "$RUNDIR/dmesg-after.txt" > "$RUNDIR/dmesg-diff.txt" || true
fi

# ensure our llama processes are gone (do not touch other trees)
pkill -INT -f "$BIN/llama-cli|$BIN/llama-bench" 2>/dev/null || true
sleep 1
pkill -KILL -f "$BIN/llama-cli|$BIN/llama-bench" 2>/dev/null || true

echo "==== orchestrator done $(date "+%F %T %Z") cli_ec=$CLI_EC ====" | tee "$RUNDIR/orchestrator.done"
