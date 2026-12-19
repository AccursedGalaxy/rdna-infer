#!/usr/bin/env bash
# Run from the prefill worktree with exclusive GPU ownership.
set -euo pipefail
mode=${1:?expected validate or bench}
out=$(realpath "${2:?expected evidence directory}")
exe=$(realpath build/vk_slice)
build=$(dirname "$exe")
root=$(git rev-parse --path-format=absolute --git-common-dir)
cd "$root/.."  # Use the shared guard, lock and STOP files.
ref=runs/phase2-deep-context
edit=${RDNA_EDIT_TOKENS:-"$ref/late-tokens.json"}
[[ -r $edit ]] || { echo "Set RDNA_EDIT_TOKENS to the late-edit token fixture" >&2; exit 1; }
cards=(/sys/class/drm/card*/device/pp_dpm_mclk)
[[ ${#cards[@]} == 1 && -r ${cards[0]} ]] || { echo "Expected one AMD GPU with clock telemetry" >&2; exit 1; }
gpu=${cards[0]%/*}

run() {
    local name=$1
    shift
    local log="$out/$name.log" err="$out/$name.aco"
    [[ ! -e $log && ! -e $err ]]
    cat "$gpu"/{power_dpm_force_performance_level,pp_power_profile_mode,pp_dpm_mclk} >"$out/$name.clock"
    ./scripts/safe_gpu_run.sh --timeout 1200 --max-junction 95 --cooldown 2 -- \
        "$exe" prefill runs/phase1b "$@" >"$log" 2>"$err" || {
            tail -5 "$log"
            tail -4 "$err"
            return 1
        }
    tail -3 "$log"
    tail -1 "$err"
    grep -qx 'val_errors=0' "$log"
    grep -q '^chunk=.* non_finite=0 ' "$log"
    if [[ " $* " == *' --compare-ckpt '* ]]; then
        grep -q '^ckpt_tokens=.* compared_logits=1 exact=1$' "$log"
    fi
    if grep -m2 -E 'Spilled [SV]GPRs: [1-9]|Scratch size: [1-9]|Validation Error|VUID-|exact=0|non_finite=[1-9]' "$err" "$log"; then
        return 1
    fi
    if [[ $mode == validate ]]; then
        grep -q '^validation=on$' "$log"
        grep -q 'Scratch size: 0' "$err"
    fi
}

case "$mode" in
    validate)
        mkdir -p "$out"
        [[ ! -e $out/validated.sha256 ]]
        sha256sum "$exe" "$build"/*.spv >"$out/before.sha256"
        export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
        export RADV_DEBUG=shaders,shaderstats MESA_SHADER_CACHE_DISABLE=true
        run serial "$ref/4.txt" --decode-math --chunk 1 --max-tokens 16 --save-ckpt "$out/serial"
        run batched "$ref/4.txt" --decode-math --chunk 16 --max-tokens 16 --compare-ckpt "$out/serial"
        run val4 "$ref/4.txt" --chunk 128 --compare-ckpt "$ref/c4"
        run val16 "$ref/16.txt" --chunk 128 --compare-ckpt "$ref/c16" --save-at 12301 --save-ckpt "$out/prefix"
        run full-edit "$edit" --chunk 128 --save-ckpt "$out/full-edit"
        run restore "$edit" --chunk 128 --load-ckpt "$out/prefix" --compare-ckpt "$out/full-edit"
        sha256sum -c "$out/before.sha256" >/dev/null
        cp "$out/before.sha256" "$out/validated.sha256"
        ;;
    bench)
        sha256sum -c "$out/validated.sha256" >/dev/null
        unset VK_INSTANCE_LAYERS RADV_DEBUG MESA_SHADER_CACHE_DISABLE
        run profile "$ref/16.txt" --chunk 128 --max-tokens 256 --profile
        run cold "$ref/16.txt" --chunk 128 --timed --compare-ckpt "$ref/c16"
        run edit "$edit" --chunk 128 --timed --load-ckpt "$out/prefix" --compare-ckpt "$out/full-edit"
        ;;
    *) exit 2 ;;
esac
