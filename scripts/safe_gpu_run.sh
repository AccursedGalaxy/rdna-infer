#!/usr/bin/env bash
set -euo pipefail

# Guarded GPU benchmark runner: blocks unfiltered test-backend-ops runs,
# enforces a wall-clock timeout, and aborts if AMD GPU junction temp spikes.
# Usage: ./benchmarks/safe_gpu_run.sh [--timeout SEC] [--max-junction C] [--cooldown SEC] -- <cmd...>

TIMEOUT=60
MAX_START_C=85
MAX_RUN_C=95
COOLDOWN=2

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

# Locate AMD GPU junction sensor (temp2_input) or fall back to edge (temp1_input).
TEMP_FILE=""
for hw in /sys/class/drm/card*/device/hwmon/hwmon*; do
  if [ -r "$hw/temp2_input" ]; then
    TEMP_FILE="$hw/temp2_input"
    break
  elif [ -r "$hw/temp1_input" ]; then
    TEMP_FILE="$hw/temp1_input"
    break
  fi
done

read_temp_c() {
  if [ -n "$TEMP_FILE" ] && [ -r "$TEMP_FILE" ]; then
    awk '{printf "%d", $1/1000}' "$TEMP_FILE"
  else
    echo 0
  fi
}

start_c="$(read_temp_c)"
if [ "$start_c" -ge "$MAX_START_C" ]; then
  echo "REFUSED: GPU junction temp is ${start_c}C (>= ${MAX_START_C}C start limit). Let it cool first." >&2
  exit 1
fi

SAFE_GPU_RUN_ACTIVE=1 "$@" &
CHILD_PID=$!

cleanup() {
  if kill -0 "$CHILD_PID" 2>/dev/null; then
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    sleep 1
    kill -KILL "$CHILD_PID" 2>/dev/null || true
  fi
}
trap cleanup INT TERM

elapsed=0
peak_c="$start_c"
aborted=""

while kill -0 "$CHILD_PID" 2>/dev/null; do
  cur_c="$(read_temp_c)"
  if [ "$cur_c" -gt "$peak_c" ]; then
    peak_c="$cur_c"
  fi
  if [ "$cur_c" -ge "$MAX_RUN_C" ]; then
    aborted="thermal limit (${cur_c}C >= ${MAX_RUN_C}C)"
    cleanup
    break
  fi
  if [ "$elapsed" -ge "$TIMEOUT" ]; then
    aborted="timeout (${TIMEOUT}s)"
    cleanup
    break
  fi
  sleep 1
  elapsed=$((elapsed + 1))
done

set +e
wait "$CHILD_PID"
rc=$?
set -e

if [ -n "$aborted" ]; then
  echo "ABORTED by safe_gpu_run.sh: $aborted (peak GPU temp: ${peak_c}C)" >&2
  exit 124
fi

echo "[safe_gpu_run] rc=${rc} elapsed=${elapsed}s start=${start_c}C peak=${peak_c}C" >&2
if [ "$COOLDOWN" -gt 0 ]; then
  sleep "$COOLDOWN"
fi
exit "$rc"
