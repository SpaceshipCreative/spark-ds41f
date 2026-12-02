#!/usr/bin/env bash
# Run LiveCodeBench v6 splits against a running spark-ds41f OpenAI endpoint.
# Uses the evaluation harness and split definitions from Jason Titus's
# dsv41-loop-eval kit (https://github.com/jasontitus/dsv41-loop-eval).
#
# Usage:
#   ./experiments/2026-12-01-dsv41-loop/run_lcb_eval.sh \
#     --server http://127.0.0.1:8000 \
#     --arm r5a-t2-cd \
#     --split smoke4
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEFAULT_KIT_DIR="$(cd "${REPO_ROOT}/.." && pwd)/dsv41-loop-eval"

SERVER="${SPARK_SERVER:-http://127.0.0.1:8000}"
MODEL="${SPARK_MODEL:-deepseek-v4.1-flash}"
ARM="r5a-t2-cd"
SPLIT="smoke4"
CONCURRENCY="${LCB_CONCURRENCY:-4}"
KIT_DIR="${DSV41_LOOP_EVAL_DIR:-${DEFAULT_KIT_DIR}}"
PROBLEMS_JSONL="${LCB_PROBLEMS_JSONL:-}"
OUT_ROOT="${LCB_OUT_ROOT:-${SCRIPT_DIR}/runs}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --server)
      SERVER="$2"
      shift 2
      ;;
    --model)
      MODEL="$2"
      shift 2
      ;;
    --arm)
      ARM="$2"
      shift 2
      ;;
    --split)
      SPLIT="$2"
      shift 2
      ;;
    --concurrency)
      CONCURRENCY="$2"
      shift 2
      ;;
    --kit-dir)
      KIT_DIR="$2"
      shift 2
      ;;
    --problems)
      PROBLEMS_JSONL="$2"
      shift 2
      ;;
    --out-root)
      OUT_ROOT="$2"
      shift 2
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

LCB_SCRIPT="${KIT_DIR}/bench_data/lcb_eval.py"
IDS_FILE="${KIT_DIR}/bench_data/${SPLIT}.txt"
if [[ ! -f "${LCB_SCRIPT}" ]]; then
  echo "Missing lcb_eval.py at ${LCB_SCRIPT} (set DSV41_LOOP_EVAL_DIR)" >&2
  exit 1
fi
if [[ ! -f "${IDS_FILE}" ]]; then
  echo "Missing split ID list ${IDS_FILE} (expected smoke4, fast4, lcb20, r13, all33, or lcb60)" >&2
  exit 1
fi

if [[ -z "${PROBLEMS_JSONL}" ]]; then
  for candidate in \
    "${KIT_DIR}/bench_data/problems_lcb60_plus.jsonl" \
    "${KIT_DIR}/problems_lcb60_plus.jsonl" \
    "${KIT_DIR}/dsv41-loop-friend-eval-kit/bench_data/problems_lcb60_plus.jsonl"; do
    if [[ -f "${candidate}" ]]; then
      PROBLEMS_JSONL="${candidate}"
      break
    fi
  done
fi

if [[ -z "${PROBLEMS_JSONL}" || ! -f "${PROBLEMS_JSONL}" ]]; then
  echo "Missing problems_lcb60_plus.jsonl; unpack dsv41-loop-friend-eval-kit.tar.gz or pass --problems <path>" >&2
  exit 1
fi

OUT_DIR="${OUT_ROOT}/${SPLIT}-${ARM}"
mkdir -p "${OUT_DIR}"

exec python3 "${LCB_SCRIPT}" \
  --server "${SERVER}" \
  --model "${MODEL}" \
  --problems "${PROBLEMS_JSONL}" \
  --ids "${IDS_FILE}" \
  --arm "${ARM}" \
  --concurrency "${CONCURRENCY}" \
  --out "${OUT_DIR}" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
