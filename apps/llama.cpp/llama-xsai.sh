#!/bin/sh

set -eu

runner=${LLAMA_RUNNER:-/bin/llama-simple}
model=${LLAMA_MODEL:-/root/llama-model.gguf}
prompt=${LLAMA_PROMPT:-Once}
model_set=0
diagnose=0

usage() {
  cat <<'USAGE'
usage: llama-xsai [--model PATH] [--prompt TEXT] [--diagnose] [MODEL.gguf] [PROMPT...]

  --diagnose    Explain where backend diagnostics are configured. Diagnostics
                are compiled in with GGML_XSAI_DIAGNOSTICS=ON.
USAGE
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --model)
      model=$2
      model_set=1
      shift 2
      ;;
    --prompt)
      prompt=$2
      shift 2
      ;;
    --diagnose)
      diagnose=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

if [ "$#" -gt 0 ] && [ "$model_set" -eq 0 ] && [ -f "$1" ]; then
  model=$1
  shift
fi

if [ "$#" -gt 0 ]; then
  prompt="$*"
fi

if [ ! -f "$model" ]; then
  echo "llama-xsai: model not found: $model" >&2
  exit 1
fi

if [ "$diagnose" -eq 1 ]; then
  echo "llama-xsai: diagnostics require a GGML_XSAI_DIAGNOSTICS=ON build" >&2
fi

exec "$runner" -m "$model" "$prompt"
