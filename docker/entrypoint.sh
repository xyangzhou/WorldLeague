#!/usr/bin/env bash
set -eo pipefail

export ISAAC_PATH=/isaac-sim CARB_APP_PATH=/isaac-sim/kit EXP_PATH=/isaac-sim/apps
source /isaac-sim/setup_python_env.sh
export LD_PRELOAD="/isaac-sim/kit/libcarb.so${LD_PRELOAD:+:$LD_PRELOAD}"
if [[ ${ACCEPT_EULA:-} == Y ]]; then
    export OMNI_KIT_ACCEPT_EULA=YES
fi

scratch=$(mktemp -d "${TMPDIR:-/tmp}/worldleague.XXXXXXXX")
export OMNIGIBSON_APPDATA_PATH="${OMNIGIBSON_APPDATA_PATH:-$scratch/kit}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$scratch/cache}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$scratch/cuda}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$scratch/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$scratch/inductor}"
mkdir -p "$OMNIGIBSON_APPDATA_PATH" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH"

# The runtime mounts the versioned driver library. Triton's compiler uses -lcuda.
if [[ -z ${TRITON_LIBCUDA_PATH:-} ]]; then
    driver=$(/sbin/ldconfig -p | awk '$1 == "libcuda.so.1" && !found++ { print $NF }')
    if [[ -n $driver ]]; then
        mkdir -p "$scratch/driver"
        ln -s "$driver" "$scratch/driver/libcuda.so"
        export TRITON_LIBCUDA_PATH="$scratch/driver"
    fi
fi

if [[ ${1:-} == python ]]; then
    shift
else
    set -- -m worldleague "$@"
fi
exec /isaac-sim/kit/python/bin/python3 "$@"
