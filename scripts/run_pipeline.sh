#!/usr/bin/env bash
set -euo pipefail
task=$1
model=$2
out=$3
shift 3
data="outputs/data/$task"
mkdir -p "$out"
args=("$task" "$data")
opts=()
for ((i=1;i<=$#;i++)); do
    case "${!i}" in
        --split|--limit) next=$((i+1)); opts+=("${!i}" "${!next}") ;;
        --split=*|--limit=*) opts+=("${!i}") ;;
    esac
done
[[ ${RANKING:-bm25} == bm25 || ${RANKING:-bm25} == cone ]] || exit 2
python -m fitshot.run_fitshot retrieve "${args[@]}" "$out/bm25.jsonl" "${opts[@]}"
ranks="$out/bm25.jsonl"
if [[ ${RANKING:-bm25} == cone ]]; then
    python -m fitshot.run_fitshot cone "${args[@]}" "$out/cone.jsonl" --input "$ranks" --model "$model" "$@"
    ranks="$out/cone.jsonl"
fi
python -m fitshot.run_fitshot generate "${args[@]}" "$out/generated.jsonl" --input "$ranks" --model "$model" "$@"
python -m fitshot.run_fitshot replay "${args[@]}" "$out/scored.jsonl" --input "$out/generated.jsonl" --model "$model" "$@"
