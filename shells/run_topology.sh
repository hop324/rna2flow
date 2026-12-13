#!/usr/bin/env bash
set -euo pipefail

# Edit these values to match the paths used by run_trials.sh.
DATA_DIR="/banach1/jonm/data/rna2flow/allen_data/fair_age_split/processed/"
OUT_DIR="/banach1/jonm/data/rna2flow/allen_data/fair_age_split/output/"
SPLIT_PATH="/banach1/jonm/data/rna2flow/allen_data/fair_age_split/processed/split.json"
GPU="6"
DOCKER_IMAGE="rna2flow:local"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd -- "$script_dir/.." && pwd)"
config=""
device=""
extra=()
help_requested=false

while (( $# )); do
    option="$1"
    case "$option" in
        --config|--data-dir|--out-dir|--split-path|--device)
            if (( $# < 2 )) || [[ "$2" == --* || -z "$2" ]]; then
                echo "Missing value for $option" >&2
                exit 2
            fi
            value="$2"
            shift 2
            ;;
        --config=*|--data-dir=*|--out-dir=*|--split-path=*|--device=*)
            value="${option#*=}"
            option="${option%%=*}"
            shift
            if [[ -z "$value" ]]; then
                echo "Missing value for $option" >&2
                exit 2
            fi
            ;;
        *)
            if [[ "$option" == --help || "$option" == -h ]]; then help_requested=true; fi
            extra+=("$option")
            shift
            continue
            ;;
    esac
    case "$option" in
        --config) config="$value" ;;
        --data-dir) DATA_DIR="$value" ;;
        --out-dir) OUT_DIR="$value" ;;
        --split-path) SPLIT_PATH="$value" ;;
        --device) device="$value" ;;
    esac
done

docker_args=(run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp
    --volume "$project_dir:/app:ro" --workdir /app)
for group in $(id -G); do docker_args+=(--group-add "$group"); done
args=(--config /app/configs/allen.yaml --all-trials)
if [[ -n "$device" ]]; then args+=(--device "$device"); fi

if [[ "$help_requested" == false ]]; then
    DATA_DIR="$(realpath -m -- "$DATA_DIR")"
    OUT_DIR="$(realpath -m -- "$OUT_DIR")"
    if [[ ! -d "$DATA_DIR" || ! -d "$OUT_DIR" ]]; then
        echo "Processed-data and output directories must exist: $DATA_DIR, $OUT_DIR" >&2
        exit 2
    fi
    if [[ "$DATA_DIR" == "$OUT_DIR" || "$DATA_DIR" == "$OUT_DIR/"* || "$OUT_DIR" == "$DATA_DIR/"* ]]; then
        echo "Processed-data and output directories must not overlap." >&2
        exit 2
    fi
    for path in "$DATA_DIR" "$OUT_DIR"; do
        if [[ "$path" == *:* || "$path" == /app || "$path" == /app/* ]]; then
            echo "Invalid Docker bind path: $path" >&2
            exit 2
        fi
    done
    docker_args+=(--volume "$DATA_DIR:$DATA_DIR:ro" --volume "$OUT_DIR:$OUT_DIR:rw")
    args+=(--data-dir "$DATA_DIR" --out-dir "$OUT_DIR")
    if [[ -n "$SPLIT_PATH" ]]; then
        SPLIT_PATH="$(realpath -m -- "$SPLIT_PATH")"
        if [[ ! -f "$SPLIT_PATH" || "$SPLIT_PATH" == *:* || "$SPLIT_PATH" == /app || "$SPLIT_PATH" == /app/* ]]; then
            echo "Invalid split file: $SPLIT_PATH" >&2
            exit 2
        fi
        docker_args+=(--volume "$SPLIT_PATH:/tmp/rna2flow-split.json:ro")
        args+=(--split-path /tmp/rna2flow-split.json)
    fi
    if [[ -n "$config" ]]; then
        config="$(realpath -m -- "$config")"
        if [[ ! -f "$config" || "$config" == *:* ]]; then
            echo "Invalid config file: $config" >&2
            exit 2
        fi
        docker_args+=(--volume "$config:/tmp/rna2flow-config.yaml:ro")
        args+=(--config /tmp/rna2flow-config.yaml)
    fi
    if [[ "$device" != cpu ]]; then
        if [[ -n "$GPU" ]]; then
            docker_args+=(--gpus "\"device=$GPU\"")
        else
            docker_args+=(--gpus all)
        fi
    fi
fi

exec docker "${docker_args[@]}" "$DOCKER_IMAGE" python /app/scripts/run_topology.py \
    "${args[@]}" "${extra[@]}"
