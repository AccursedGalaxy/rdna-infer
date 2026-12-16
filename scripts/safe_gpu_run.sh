#!/usr/bin/env bash
set -euo pipefail

# Guarded GPU benchmark runner: blocks unfiltered test-backend-ops runs,
# enforces a wall-clock timeout, and aborts if AMD GPU junction temp spikes.
# Usage: ./scripts/safe_gpu_run.sh [--timeout SEC] [--max-junction C] [--cooldown SEC] -- <cmd...>

TIMEOUT=60
MAX_START_C=85
MAX_RUN_C=95
COOLDOWN=2
# Optional earlier stop for diagnostics. Never raise either hardware limit.
margin=${SAFE_GPU_RUN_MARGIN_C-0}
[[ $margin =~ ^[0-9]$ ]] || { echo "Invalid SAFE_GPU_RUN_MARGIN_C" >&2; exit 2; }

while [ $# -gt 0 ]; do
  case "$1" in
    --timeout)      TIMEOUT="$2"; shift 2 ;;
    --max-junction) MAX_RUN_C="$2"; shift 2 ;;
    --cooldown)     COOLDOWN="$2"; shift 2 ;;
    --)             shift; break ;;
    *)              break ;;
  esac
done

if [ $# -eq 0 ]; then
  echo "Usage: $0 [--timeout SEC] [--max-junction C] [--cooldown SEC] -- <cmd...>" >&2
  exit 2
fi

# Block dangerous llama.cpp test-backend-ops modes and unfiltered runs.
cmd_base="$(basename "$1")"
if [ "$cmd_base" = "test-backend-ops" ] || [ "$cmd_base" = "test-backend-ops.real" ]; then
  has_op_filter=0
  has_param_filter=0
  param_val=""
  expect_val=""
  for arg in "${@:2}"; do
    if [ -n "$expect_val" ]; then
      if [ "$expect_val" = "p" ]; then
        param_val="$arg"
      fi
      expect_val=""
      continue
    fi
    case "$arg" in
      perf|grad)
        echo "REFUSED: test-backend-ops $arg runs sustained max-power GPU bursts that can trip PSU OCP." >&2
        echo "Use llama-bench (--delay 1) or a standalone micro-harness for timing instead." >&2
        exit 2
        ;;
      -o|--op)
        has_op_filter=1
        expect_val="o"
        ;;
      -o=*|--op=*)
        has_op_filter=1
        ;;
      -p|--params)
        has_param_filter=1
        expect_val="p"
        ;;
      -p=*|--params=*)
        has_param_filter=1
        param_val="${arg#*=}"
        ;;
    esac
  done
  if [ "$has_op_filter" -eq 0 ]; then
    echo "REFUSED: test-backend-ops requires an explicit -o <OP> filter." >&2
    exit 2
  fi
  if [ "$has_param_filter" -eq 0 ] || [ -z "$param_val" ] || [ "$param_val" = "." ] || [ "$param_val" = ".*" ] || [ "$param_val" = ".+" ] || [ "$param_val" = "*" ]; then
    echo "REFUSED: test-backend-ops requires a narrow -p '<regex>' shape filter (3-5 shapes max)." >&2
    echo "Example: -o FLASH_ATTN_EXT -p 'hsk=128,hsv=128,.*kv=4096'" >&2
    exit 2
  fi
fi

root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
lab="$root/../vk-evolve/runs/qwen4-lab"
stops=("$lab/vulkan-opt/STOP" "$root"/runs/{phase0,phase1a,phase1b,phase5}/STOP)
if [[ $PWD != "$root" ]]; then
  stops+=(runs/{phase0,phase1a,phase1b,phase5}/STOP)
fi
exec 8<"$0"
flock -n 8 || { echo "GPU busy" >&2; exit 1; }
if [[ -d "$lab" ]]; then
  exec 9<"$lab/gpu.lock"
  flock -n 9 || { echo "GPU busy" >&2; exit 1; }
fi

sensor() {
  local label=$1 path
  shift
  for path in "$@"; do
    if [[ -r "$path" && "$(<"$path")" == "$label" ]]; then
      echo "${path%_label}_input"
      return
    fi
  done
  echo "Missing $label sensor" >&2
  return 1
}

cpu=$(sensor Tctl /sys/class/hwmon/hwmon*/temp*_label)
junction=$(sensor junction /sys/class/drm/card*/device/hwmon/hwmon*/temp*_label)
gpu=${junction%/hwmon/*}
total=$(<"$gpu/mem_info_vram_total")
[[ $total =~ ^[0-9]+$ && $total -gt 0 ]] || { echo "Invalid VRAM total" >&2; exit 1; }
peak_bytes=0
peak_cpu=0
peak_c=0
sample() {
  local stop
  reason="sensor read failure"
  read -r tctl <"$cpu" && read -r cur_c <"$junction" &&
    read -r used <"$gpu/mem_info_vram_used" &&
    [[ $tctl =~ ^[0-9]+$ && $cur_c =~ ^[0-9]+$ && $used =~ ^[0-9]+$ ]] || return 1
  (( tctl > 0 && cur_c > 0 )) || return 1
  cur_c=$((cur_c / 1000))
  (( peak_cpu >= tctl )) || peak_cpu=$tctl
  (( peak_c >= cur_c )) || peak_c=$cur_c
  (( peak_bytes >= used )) || peak_bytes=$used
  if (( tctl >= (90 - margin) * 1000 )); then
    reason="CPU Tctl limit"
  elif (( cur_c >= MAX_RUN_C || cur_c >= 95 - margin )); then
    reason="GPU junction limit"
  elif (( total - used < 2048*1048576 )); then
    reason="VRAM reserve below 2048 MiB"
  else
    for stop in "${stops[@]}"; do
      if [[ -e "$stop" ]]; then
        reason="STOP file"
        return 1
      fi
    done
    return 0
  fi
  return 1
}

report() {
  if (( peak_cpu == 0 )); then
    echo "[safe_gpu_run] $1 (no valid samples)" >&2
    return
  fi
  echo "[safe_gpu_run] $1 junction_peak=${peak_c}C Tctl_peak=${peak_cpu}mC vram_peak_bytes=$peak_bytes free_min_bytes=$((total - peak_bytes))" >&2
}

sample || { report "REFUSED: $reason"; exit 1; }
start_c=$cur_c
if [ "$start_c" -ge "$MAX_START_C" ]; then
  echo "REFUSED: GPU junction temp is ${start_c}C (>= ${MAX_START_C}C start limit). Let it cool first." >&2
  exit 1
fi

# Start a separate process group so a stop also reaches the workload's helpers.
set +m
SAFE_GPU_RUN_ACTIVE=1 setsid -- "$@" &
CHILD_PID=$!

signal_job() {
  # The first sample can fail before setsid has run.
  kill "-$1" -- "-$CHILD_PID" 2>/dev/null || kill "-$1" "$CHILD_PID" 2>/dev/null || true
}

cleanup() {
  signal_job TERM
  sleep 1
  signal_job KILL
}
trap cleanup INT TERM

start_us=${EPOCHREALTIME/./}
next_log_us=0
aborted=""

while kill -0 "$CHILD_PID" 2>/dev/null; do
  if ! sample; then
    aborted=$reason
    signal_job KILL
    break
  fi
  elapsed_us=$(( ${EPOCHREALTIME/./} - start_us ))
  if (( elapsed_us >= TIMEOUT * 1000000 )); then
    aborted="timeout (${TIMEOUT}s)"
    cleanup
    break
  fi
  if (( margin > 0 && elapsed_us >= next_log_us )); then
    echo "[safe_gpu_run] elapsed_ms=$((elapsed_us / 1000)) Tctl_mC=$tctl junction_C=$cur_c free_mib=$(((total - used) / 1048576))" >&2
    next_log_us=$((elapsed_us + 1000000))
  fi
  sleep 0.02
done
trap - INT TERM

set +e
wait "$CHILD_PID"
rc=$?
set -e

if [[ -z "$aborted" ]] && kill -0 -- "-$CHILD_PID" 2>/dev/null; then
  aborted="workload exited with helpers still running"
  signal_job KILL
fi
if [[ -z "$aborted" ]] && ! sample; then
  aborted=$reason
fi

if [ -n "$aborted" ]; then
  report "ABORTED by safe_gpu_run.sh: $aborted"
  exit 124
fi

report "rc=$rc"
if [ "$COOLDOWN" -gt 0 ]; then
  sleep "$COOLDOWN"
fi
exit "$rc"
