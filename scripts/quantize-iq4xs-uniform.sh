#!/bin/bash
# Requantize a BF16 model to a "uniform" IQ4_XS: forces attn_qkv/ffn_down/attn_v to iq4_xs
# instead of llama.cpp's default ftype bumps (q5_K on those tensors), trading a small amount
# of quality for a smaller/faster file -- see docker-compose.yml comments and bench-results.tsv
# for the tradeoff this was measured against (uniform saves ~500MiB vs default IQ4_XS bumps,
# landing around Q3_K_XL's perplexity rather than stock IQ4_XS's).
#
# Usage: quantize-iq4xs-uniform.sh <bf16-model-path> <imatrix-file> <output-path>
#
# <bf16-model-path> must be the first shard of a split GGUF named with the standard
# -00001-of-NNNNN.gguf convention (llama.cpp derives the rest from that name), or a single
# non-split GGUF. Give an absolute path; it's mounted read-only into the container.
#
# <imatrix-file> is looked up under IMATRIX_DIR (default: /mnt/llm/llama.cpp/models). IQ4_XS
# does not strictly require an imatrix (only IQ3_XXS/IQ2_*/IQ1_*/Q2_K_S do -- see
# tensor_requires_imatrix() in src/llama-quant.cpp), but quality is measurably worse without one.
#
# <output-path> is an absolute path for the resulting GGUF; the parent directory is mounted
# read-write into the container.
#
# Set DRY_RUN=1 to size the output without writing tensor data (fast, ~1s) before committing to
# a full run, which reads/writes the whole model and can take 15-20 minutes.
set -euo pipefail

BF16_PATH="${1:?Usage: quantize-iq4xs-uniform.sh <bf16-model-path> <imatrix-file> <output-path>}"
IMATRIX="${2:?imatrix file required}"
OUT_PATH="${3:?output path required}"

IMATRIX_DIR="${IMATRIX_DIR:-/mnt/llm/llama.cpp/models}"
IMAGE=llama-cpp-turboquant-llama-cpp:latest

if [ ! -f "$BF16_PATH" ]; then
    echo "ERROR: bf16 model not found: $BF16_PATH" >&2
    exit 1
fi
if [ ! -f "$IMATRIX_DIR/$IMATRIX" ]; then
    echo "ERROR: imatrix not found: $IMATRIX_DIR/$IMATRIX" >&2
    exit 1
fi

BF16_DIR="$(dirname "$BF16_PATH")"
BF16_NAME="$(basename "$BF16_PATH")"
OUT_DIR="$(dirname "$OUT_PATH")"
OUT_NAME="$(basename "$OUT_PATH")"
mkdir -p "$OUT_DIR"

DRY_RUN_ARG=()
if [ "${DRY_RUN:-0}" = "1" ]; then
    DRY_RUN_ARG=(--dry-run)
    echo "DRY_RUN=1: sizing only, no tensor data will be written" >&2
fi

echo "Quantizing: $BF16_PATH -> $OUT_PATH (imatrix=$IMATRIX)" >&2

docker run --rm --gpus all \
    -v "$BF16_DIR":/src:ro \
    -v "$IMATRIX_DIR":/imatrix:ro \
    -v "$OUT_DIR":/out \
    --entrypoint /app/llama-quantize \
    "$IMAGE" \
    "${DRY_RUN_ARG[@]}" \
    --imatrix "/imatrix/$IMATRIX" \
    --token-embedding-type q4_K \
    --output-tensor-type q5_K \
    --tensor-type attn_qkv=iq4_xs \
    --tensor-type ffn_down=iq4_xs \
    --tensor-type attn_v=iq4_xs \
    "/src/$BF16_NAME" \
    "/out/$OUT_NAME" \
    IQ4_XS 16

if [ "${DRY_RUN:-0}" != "1" ]; then
    echo "Quantized model written to $OUT_PATH" >&2
    echo "$OUT_PATH"
fi
