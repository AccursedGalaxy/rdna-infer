#!/usr/bin/env bash
set -euo pipefail

# Guarded GPU benchmark runner: blocks unfiltered test-backend-ops runs,
# enforces a wall-clock timeout, and aborts if AMD GPU junction temp spikes.
# Usage: ./scripts/safe_gpu_run.sh [--timeout SEC] [--max-junction C] [--cooldown SEC] -- <cmd...>

TIMEOUT=60
MAX_START_C=85
MAX_RUN_C=95
COOLDOWN=2
# The standard profile measures both margins from the project limits.
margin=${SAFE_GPU_RUN_MARGIN_C-0}
[[ $margin =~ ^[0-9]$ ]] || { echo "Invalid SAFE_GPU_RUN_MARGIN_C" >&2; exit 2; }

while [ $# -gt 0 ]; do
  case "$1" in
    --timeout|--max-junction|--cooldown)
      [[ $# -ge 2 && $2 != --* && -n $2 ]] || { echo "Missing argument for $1" >&2; exit 2; } ;;
  esac
  case "$1" in
    --timeout)
      # Bound the conversion to signed 64-bit microseconds. Parse decimal even with leading zeros.
      [[ $2 =~ ^0*([1-9][0-9]{0,11})$ ]] || { echo "Invalid --timeout" >&2; exit 2; }
      TIMEOUT=${BASH_REMATCH[1]}
      shift 2 ;;
    --max-junction) MAX_RUN_C="$2"; shift 2 ;;
    --cooldown)
      [[ $2 =~ ^0*([0-9]{1,12})$ ]] || { echo "Invalid --cooldown" >&2; exit 2; }
      COOLDOWN=$((10#${BASH_REMATCH[1]}))
      shift 2 ;;
    --)             shift; break ;;
    *)              break ;;
  esac
done

if [[ ! $MAX_RUN_C =~ ^[1-9][0-9]{0,2}$ ]]; then
  echo "Invalid --max-junction" >&2
  exit 2
fi
junction_stop=$((95 - margin))
profile=${SAFE_GPU_RUN_PROFILE-}
if (( MAX_RUN_C > 95 )); then
  if [[ ( $profile != opencode && $profile != terminal-bench ) || $margin != 5 || $MAX_RUN_C != 105 ]]; then
    echo "Unsupported junction limit" >&2
    exit 2
  fi
  junction_stop=105
elif (( MAX_RUN_C < junction_stop )); then
  junction_stop=$MAX_RUN_C
fi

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
# Keep the shared lock and STOP file when the sibling benchmark checkout exists.
lab="$root/../vk-evolve/runs/qwen4-lab"
stops=("$lab/vulkan-opt/STOP" "$root"/runs/{phase0,phase1a,phase1b,phase5,phase6}/STOP)
if [[ $PWD != "$root" ]]; then
  stops+=(runs/{phase0,phase1a,phase1b,phase5,phase6}/STOP)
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
  echo "Missing $label sensor. Cannot monitor this host. Keep the guard enabled." >&2
  echo "Inference requires Linux and AMD Mesa RADV. NVIDIA and Intel GPUs are unsupported." >&2
  echo "See docs/AGENT_SETUP.md and Issue #1 https://github.com/AccursedGalaxy/rdna-infer/issues/1" >&2
  return 1
}

cpu=$(sensor Tctl /sys/class/hwmon/hwmon*/temp*_label)
junction=$(sensor junction /sys/class/drm/card*/device/hwmon/hwmon*/temp*_label)
gpu=${junction%/hwmon/*}
export RDNA_GUARDED_DEVICE="$gpu"
check_board=0
if [[ $junction_stop == 105 && $profile == terminal-bench ]]; then
  echo "[safe_gpu_run] profile=terminal-bench junction_stop_C=105 Tctl_stop_C=85" >&2
elif (( junction_stop == 105 )); then
  check_board=1
  hwmon=${junction%/*}
  edge=$(sensor edge "$hwmon"/temp*_label)
  mem=$(sensor mem "$hwmon"/temp*_label)
  echo "[safe_gpu_run] profile=opencode junction_stop_C=105 edge_stop_C=95 mem_stop_C=95" >&2
fi
total=$(<"$gpu/mem_info_vram_total")
[[ $total =~ ^[0-9]+$ && $total -gt 0 ]] || { echo "Invalid VRAM total" >&2; exit 1; }
peak_bytes=0
peak_cpu=0
peak_c=0
peak_edge=0
peak_mem=0
sample() {
  local stop channel critical edge_mc mem_mc
  reason="sensor read failure"
  read -r tctl <"$cpu" && read -r cur_c <"$junction" &&
    read -r used <"$gpu/mem_info_vram_used" &&
    [[ $tctl =~ ^[0-9]+$ && $cur_c =~ ^[0-9]+$ && $used =~ ^[0-9]+$ ]] || return 1
  (( tctl > 0 && cur_c > 0 )) || return 1
  if (( junction_stop == 105 )); then
    # Fail closed if any driver limit drops below the required five-degree margin.
    read -r critical <"${junction%_input}_crit" &&
      [[ $critical =~ ^[0-9]+$ ]] && (( critical >= 110000 )) || return 1
  fi
  if (( check_board )); then
    for channel in "$edge" "$mem"; do
      read -r critical <"${channel%_input}_crit" &&
        [[ $critical =~ ^[0-9]+$ ]] && (( critical >= 100000 )) || return 1
    done
    read -r edge_mc <"$edge" && read -r mem_mc <"$mem" &&
      [[ $edge_mc =~ ^[0-9]+$ && $mem_mc =~ ^[0-9]+$ ]] &&
      (( edge_mc > 0 && mem_mc > 0 )) || return 1
    (( peak_edge >= edge_mc )) || peak_edge=$edge_mc
    (( peak_mem >= mem_mc )) || peak_mem=$mem_mc
  fi
  cur_c=$((cur_c / 1000))
  (( peak_cpu >= tctl )) || peak_cpu=$tctl
  (( peak_c >= cur_c )) || peak_c=$cur_c
  (( peak_bytes >= used )) || peak_bytes=$used
  if (( tctl >= (90 - margin) * 1000 )); then
    reason="CPU Tctl limit"
  elif (( cur_c >= junction_stop )); then
    reason="GPU junction limit"
  elif (( check_board && edge_mc >= 95000 )); then
    reason="GPU edge limit"
  elif (( check_board && mem_mc >= 95000 )); then
    reason="GPU memory limit"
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

compute_sample() {
  local profile level busy power core memory hw=${junction%/*}
  profile=$(<"$gpu/pp_power_profile_mode") &&
    [[ $profile == *'COMPUTE*:'* ]] &&
    read -r level <"$gpu/power_dpm_force_performance_level" && [[ $level == auto ]] &&
    read -r busy <"$gpu/gpu_busy_percent" &&
    read -r power <"$hw/power1_average" &&
    read -r core <"$hw/freq1_input" && read -r memory <"$hw/freq2_input" &&
    [[ $busy =~ ^[0-9]+$ && $power =~ ^[0-9]+$ && $core =~ ^[0-9]+$ && $memory =~ ^[0-9]+$ ]] ||
    return 1
  echo "[compute] elapsed_ms=$1 mode=COMPUTE level=$level busy_pct=$busy ppt_uW=$power sclk_Hz=$core mclk_Hz=$memory" >&2
}

report() {
  if (( peak_cpu == 0 )); then
    echo "[safe_gpu_run] $1 (no valid samples)" >&2
    return
  fi
  if (( check_board )); then
    echo "[safe_gpu_run] edge_peak_mC=$peak_edge mem_peak_mC=$peak_mem" >&2
  fi
  echo "[safe_gpu_run] $1 junction_peak=${peak_c}C Tctl_peak=${peak_cpu}mC vram_peak_bytes=$peak_bytes free_min_bytes=$((total - peak_bytes))" >&2
}

sample || { report "REFUSED: $reason"; exit 1; }
if [[ ${SAFE_GPU_RUN_COMPUTE-} == 1 ]]; then
  [[ $margin == 5 && ( $MAX_RUN_C == 95 || $junction_stop == 105 ) ]] && compute_sample 0 ||
    { report "REFUSED: COMPUTE profile or telemetry"; exit 1; }
fi
start_c=$cur_c
if [ "$start_c" -ge "$MAX_START_C" ]; then
  echo "REFUSED: GPU junction temp is ${start_c}C (>= ${MAX_START_C}C start limit). Let it cool first." >&2
  exit 1
fi

signal_job() {
  # The first sample can fail before setsid has run.
  kill "-$1" -- "-$CHILD_PID" 2>/dev/null || kill "-$1" "$CHILD_PID" 2>/dev/null || true
}

cleanup() {
  signal_job TERM
  sleep 1
  signal_job KILL
}

guard_exit() {
  trap '' HUP INT TERM QUIT PIPE
  # A signal may arrive after launch but before the PID assignment.
  CHILD_PID=${CHILD_PID:-${!:-}}
  if [[ -n $CHILD_PID ]]; then
    signal_job KILL
    wait "$CHILD_PID" 2>/dev/null || true
  fi
}

# Keep the exit handler armed until both the leader and its helpers are gone.
set +m
CHILD_PID=
trap guard_exit EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 131' QUIT
trap 'exit 141' PIPE
trap 'exit 143' TERM
SAFE_GPU_RUN_ACTIVE=1 setsid -- "$@" &
CHILD_PID=$!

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
    if [[ ${SAFE_GPU_RUN_COMPUTE-} == 1 ]] && ! compute_sample "$((elapsed_us / 1000))"; then
      aborted="COMPUTE profile or telemetry"
      signal_job KILL
      break
    fi
    echo "[safe_gpu_run] elapsed_ms=$((elapsed_us / 1000)) Tctl_mC=$tctl junction_C=$cur_c free_mib=$(((total - used) / 1048576))" >&2
    next_log_us=$((elapsed_us + 1000000))
  fi
  sleep 0.02
done
rc=0
wait "$CHILD_PID" || rc=$?

if kill -0 -- "-$CHILD_PID" 2>/dev/null; then
  aborted=${aborted:-"workload exited with helpers still running"}
  signal_job KILL
fi
trap - EXIT HUP INT TERM QUIT PIPE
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
