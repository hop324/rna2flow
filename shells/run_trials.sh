#!/usr/bin/env bash
set -euo pipefail

# Edit these values, or leave them empty to use command-line/config defaults.
TRIALS="10"
RAW_DIR="/banach1/jonm/data/rna2flow/allen_data/raw/"
DATA_DIR="/banach1/jonm/data/rna2flow/allen_data/fair_age_split/processed/"
OUT_DIR="/banach1/jonm/data/rna2flow/allen_data/fair_age_split/output/"
SPLIT_PATH="/banach1/jonm/data/rna2flow/allen_data/fair_age_split/processed/split.json"
RNA_FILE=""
FLOW_FRACTIONS="/banach1/jonm/data/rna2flow/allen_data/sound-life_bcell_population_fractions.csv"
FLOW_EVENTS="/banach1/jonm/data/rna2flow/allen_data/raw/sound-life_bcell_labeled-events_2026-02-20.csv"
GPU="6"
DOCKER_IMAGE="rna2flow:local"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd -- "$script_dir/.." && pwd)"
config=""
extra=()
help_requested=false

while (( $# )); do
    option="$1"
    case "$option" in
        --config|--raw-dir|--allen-dir|--data-dir|--out-dir|--split-path|--rna-file|--flow-fractions|--flow-events)
            if (( $# < 2 )) || [[ "$2" == --* ]]; then
                echo "Missing value for $option" >&2
                exit 2
            fi
            value="$2"
            shift 2
            ;;
        --config=*|--raw-dir=*|--allen-dir=*|--data-dir=*|--out-dir=*|--split-path=*|--rna-file=*|--flow-fractions=*|--flow-events=*)
            value="${option#*=}"
            option="${option%%=*}"
            shift
            ;;
        *)
            if [[ "$option" == --help || "$option" == -h ]]; then help_requested=true; fi
            extra+=("$option")
            shift
            continue
            ;;
    esac
    if [[ -z "$value" ]]; then
        echo "Empty path for $option" >&2
        exit 2
    fi
    case "$option" in
        --config) config="$value" ;;
        --raw-dir|--allen-dir) RAW_DIR="$value" ;;
        --data-dir) DATA_DIR="$value" ;;
        --out-dir) OUT_DIR="$value" ;;
        --split-path) SPLIT_PATH="$value" ;;
        --rna-file) RNA_FILE="$value" ;;
        --flow-fractions) FLOW_FRACTIONS="$value" ;;
        --flow-events) FLOW_EVENTS="$value" ;;
    esac
done

docker_args=(run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp
    --volume "$project_dir:/app" --workdir /app)
for group in $(id -G); do docker_args+=(--group-add "$group"); done
args=(--config /app/configs/allen.yaml)
if [[ -n "$TRIALS" ]]; then args+=(--trials "$TRIALS"); fi

if [[ "$help_requested" == false ]]; then
    if [[ -z "$DATA_DIR" || -z "$OUT_DIR" ]]; then
        echo "Set DATA_DIR and OUT_DIR or pass --data-dir and --out-dir." >&2
        exit 2
    fi
    mount_paths=()
    mount_modes=()
    add_mount() {
        local path="$1" mode="$2" i
        if [[ "$path" == *:* ]]; then
            echo "Docker bind paths cannot contain a colon: $path" >&2
            exit 2
        fi
        if [[ "$path" == /app || "$path" == /app/* ]]; then
            echo "Host paths under /app conflict with the container project mount: $path" >&2
            exit 2
        fi
        for ((i = 0; i < ${#mount_paths[@]}; i++)); do
            if [[ "${mount_paths[i]}" == "$path" ]]; then
                if [[ "$mode" == rw ]]; then mount_modes[i]=rw; fi
                return
            fi
        done
        mount_paths+=("$path")
        mount_modes+=("$mode")
    }

    DATA_DIR="$(realpath -m -- "$DATA_DIR")"
    OUT_DIR="$(realpath -m -- "$OUT_DIR")"
    mkdir -p -- "$DATA_DIR" "$OUT_DIR"
    add_mount "$DATA_DIR" rw
    add_mount "$OUT_DIR" rw
    args+=(--data-dir "$DATA_DIR" --out-dir "$OUT_DIR")
    if [[ -n "$SPLIT_PATH" ]]; then
        SPLIT_PATH="$(realpath -m -- "$SPLIT_PATH")"
        mkdir -p -- "$(dirname -- "$SPLIT_PATH")"
        add_mount "$(dirname -- "$SPLIT_PATH")" rw
        args+=(--split-path "$SPLIT_PATH")
    fi
    if [[ -n "$RAW_DIR" ]]; then
        RAW_DIR="$(realpath -m -- "$RAW_DIR")"
        if [[ -d "$RAW_DIR" ]]; then
            add_mount "$RAW_DIR" ro
        elif [[ -z "$RNA_FILE" || -z "$FLOW_FRACTIONS" || -z "$FLOW_EVENTS" ]]; then
            echo "Raw data directory does not exist: $RAW_DIR" >&2
            exit 2
        fi
        args+=(--raw-dir "$RAW_DIR")
    elif [[ -z "$RNA_FILE" || -z "$FLOW_FRACTIONS" || -z "$FLOW_EVENTS" ]]; then
        echo "Set RAW_DIR or specify all three raw input files." >&2
        exit 2
    fi
    add_input_file() {
        local flag="$1" value="$2"
        if [[ -n "$value" ]]; then
            value="$(realpath -m -- "$value")"
            if [[ ! -f "$value" ]]; then
                echo "Input file does not exist: $value" >&2
                exit 2
            fi
            add_mount "$value" ro
            args+=("$flag" "$value")
        fi
    }
    add_input_file --rna-file "$RNA_FILE"
    add_input_file --flow-fractions "$FLOW_FRACTIONS"
    add_input_file --flow-events "$FLOW_EVENTS"
    if [[ -n "$config" ]]; then
        config="$(realpath -m -- "$config")"
        if [[ ! -f "$config" || "$config" == *:* ]]; then
            echo "Invalid config file: $config" >&2
            exit 2
        fi
        docker_args+=(--volume "$config:/tmp/rna2flow-config.yaml:ro")
        args+=(--config /tmp/rna2flow-config.yaml)
    fi
    for ((i = 0; i < ${#mount_paths[@]}; i++)); do
        docker_args+=(--volume "${mount_paths[i]}:${mount_paths[i]}:${mount_modes[i]}")
    done
    if [[ -n "$GPU" ]]; then
        docker_args+=(--gpus "\"device=$GPU\"")
    else
        docker_args+=(--gpus all)
    fi
fi

exec docker "${docker_args[@]}" "$DOCKER_IMAGE" python /app/scripts/run_trials.py \
    "${args[@]}" "${extra[@]}"
