# XSAI guest workload dispatcher (slim).
#
# Stable workloads:
#   test-backend-ops       XSAI MUL_MAT gate when GGML_XSAI=ON; CPU smoke when OFF.
#   llama-bench            real model PP256/TG0 benchmark; asserts XSAI when ON.
#   llama-simple(-xsai) / llama-xsai
#   mnn-smoke / ncnn-smoke (opt-in app + additive manifest)
#   hello_xsai / gemm_precomp / pmu_test

xsai_accelerator_enabled()
{
  case "${GGML_XSAI:-OFF}" in
    ON|on|1|true|TRUE|yes|YES) return 0 ;;
    *) return 1 ;;
  esac
}

run_and_capture()
{
  if run_workload_cmd "$@"; then
    WORKLOAD_STATUS=0
  else
    WORKLOAD_STATUS=$?
  fi
}

run_captured()
{
  captured=$1
  shift
  if run_workload_cmd "$@" >"$captured" 2>&1; then
    rc=0
  else
    rc=$?
  fi
  cat "$captured"
  return "$rc"
}

llama_bench_output_ok()
{
  awk -F'|' -v backend="$2" '
    BEGIN { found = 0 }
    {
      if ($0 !~ /^\|/) next
      be = $5
      gsub(/^[ \t]+|[ \t]+$/, "", be)
      test_column = ""
      for (i = 1; i <= NF; ++i) {
        cell = $i
        gsub(/^[ \t]+|[ \t]+$/, "", cell)
        if (cell == "pp256") test_column = cell
      }
      if (be == backend && test_column == "pp256") found = 1
    }
    END { exit !found }
  ' "$1"
}

backend_ops_output_ok()
{
  awk -v backend="$2" '
    BEGIN {
      esc = sprintf("%c", 27)
      backend_ok = 0
      tests_ok = 0
    }
    {
      line = $0
      gsub(esc "\\[[0-9;]*m", "", line)
      if (line == "  Backend " backend ": OK") backend_ok = 1
      if (line ~ /^  [0-9]+\/[0-9]+ tests passed$/) {
        split($1, counts, "/")
        if (counts[1] + 0 > 0 && counts[1] + 0 == counts[2] + 0) tests_ok = 1
      }
    }
    END { exit !(backend_ok && tests_ok) }
  ' "$1"
}

run_llama_bench()
{
  if [ ! -f "$LLAMA_MODEL" ]; then
    echo "[xsai-workload] LLAMA_BENCH_FAIL missing model $LLAMA_MODEL"
    return 1
  fi

  backend=CPU
  set -- /bin/llama-bench \
    -m "$LLAMA_MODEL" \
    -t 1 -p 256 -n 0 -r 1 --no-warmup
  if xsai_accelerator_enabled; then
    backend=XSAI
    set -- "$@" -dev XSAI
  fi

  capture=$(mktemp /tmp/xsai-workload.XXXXXX) || return 1
  echo "[xsai-workload] llama-bench backend=$backend test=pp256 mode=real"
  if run_captured "$capture" "$@"; then
    rc=0
  else
    rc=$?
  fi
  if [ "$rc" -ne 0 ]; then
    rm -f "$capture"
    echo "[xsai-workload] LLAMA_BENCH_FAIL backend=$backend rc=$rc"
    return "$rc"
  fi

  if ! llama_bench_output_ok "$capture" "$backend"; then
    rm -f "$capture"
    echo "[xsai-workload] LLAMA_BENCH_FAIL expected backend=$backend test=pp256"
    return 1
  fi
  rm -f "$capture"
  echo "[xsai-workload] LLAMA_BENCH_PASS backend=$backend test=pp256"
}

run_llama_simple()
{
  run_workload_cmd /bin/llama-simple-xsai -m "$LLAMA_MODEL" "$LLAMA_PROMPT"
}

run_llama_xsai()
{
  run_workload_cmd /bin/llama-xsai --model "$LLAMA_MODEL" --prompt "$LLAMA_PROMPT"
}

run_llama_test_backend_ops()
{
  backend=CPU
  filter='type_a=bf16,type_b=f32,m=64,n=64,k=32,bs=\[1,1\],nr=\[1,1\]'
  if xsai_accelerator_enabled; then
    backend=XSAI
    filter='type_a=(mxfp4|bf16|q8_0),type_b=f32,m=(64|128|256|288),n=(64|128),k=(32|64|128|256|288),bs=\[1,1\],nr=\[1,1\]'
  fi

  capture=$(mktemp /tmp/xsai-workload.XXXXXX) || return 1
  echo "[xsai-workload] test-backend-ops backend=$backend MUL_MAT"
  if run_captured "$capture" /bin/test-backend-ops \
      test -b "$backend" -o MUL_MAT -p "$filter"; then
    rc=0
  else
    rc=$?
  fi
  if [ "$rc" -ne 0 ]; then
    rm -f "$capture"
    echo "[xsai-workload] TEST_BACKEND_OPS_FAIL backend=$backend rc=$rc"
    return "$rc"
  fi
  if ! backend_ops_output_ok "$capture" "$backend"; then
    rm -f "$capture"
    echo "[xsai-workload] TEST_BACKEND_OPS_FAIL backend=$backend"
    return 1
  fi
  rm -f "$capture"
  echo "[xsai-workload] TEST_BACKEND_OPS_PASS backend=$backend"
}

run_mnn_smoke()
(
  for input in /bin/MNNV2Basic.out /root/mobilenet-v2-int8.mnn /root/mnn-input-0.txt; do
    if [ ! -f "$input" ]; then
      echo "[xsai-workload] MNN_SMOKE_FAIL missing $input"
      return 1
    fi
  done
  # MNN writes beside argv[0]. Keep generated outputs away from /bin.
  scratch=$(mktemp -d /tmp/mnn-smoke.XXXXXX) || return 1
  cp /bin/MNNV2Basic.out "$scratch/MNNV2Basic.out" || return 1
  cp /root/mnn-input-0.txt "$scratch/input_0.txt" || return 1
  cd "$scratch" || return 1
  export XSAI_MNN_AME="${XSAI_MNN_AME:-0}"
  if run_workload_cmd "$scratch/MNNV2Basic.out" /root/mobilenet-v2-int8.mnn \
      "${XSAI_MNN_LOOPS:-3}" "${XSAI_MNN_MASK:-0}" 0 1 0; then
    :
  else
    rc=$?
    echo "[xsai-workload] MNN_SMOKE_FAIL rc=$rc"
    return "$rc"
  fi
  if [ ! -s output.txt ]; then
    echo "[xsai-workload] MNN_SMOKE_FAIL missing output tensor"
    return 1
  fi
  argmax=$(awk '{for(i=1;i<=NF;i++){if(n==0 || $i>m){m=$i;idx=n} n++}} END{print idx+0}' output.txt)
  if [ -n "${XSAI_MNN_EXPECTED_ARGMAX:-}" ] && [ "$argmax" != "$XSAI_MNN_EXPECTED_ARGMAX" ]; then
    echo "[xsai-workload] MNN_SMOKE_FAIL argmax=$argmax expected=$XSAI_MNN_EXPECTED_ARGMAX"
    return 1
  fi
  echo "[xsai-workload] MNN_SMOKE_PASS argmax=$argmax output=$scratch/output.txt"
)

run_ncnn_smoke()
(
  if [ ! -x /bin/ncnn_ame_smoke ]; then
    echo "[xsai-workload] NCNN_AME_SMOKE_FAIL missing /bin/ncnn_ame_smoke"
    return 127
  fi
  scratch=$(mktemp -d /tmp/ncnn-smoke.XXXXXX) || return 1
  if run_workload_cmd /bin/ncnn_ame_smoke ref "$scratch/ref.txt" "$scratch/ref-bf16.txt"; then
    :
  else
    rc=$?
    echo "[xsai-workload] NCNN_AME_SMOKE_FAIL reference rc=$rc"
    return "$rc"
  fi
  if (
    export XSAI_NCNN_AME=1 XSAI_NCNN_AME_BF16=1
    run_workload_cmd /bin/ncnn_ame_smoke ame "$scratch/ame.txt" "$scratch/ame-bf16.txt"
  ); then
    :
  else
    rc=$?
    echo "[xsai-workload] NCNN_AME_SMOKE_FAIL AME rc=$rc"
    return "$rc"
  fi
  if [ ! -s "$scratch/ref.txt" ] || [ ! -s "$scratch/ame.txt" ] || ! cmp -s "$scratch/ref.txt" "$scratch/ame.txt"; then
    echo "[xsai-workload] NCNN_AME_SMOKE_FAIL int8 outputs differ or are empty"
    return 1
  fi
  if [ "${XSAI_NCNN_TEST:-0}" = 1 ]; then
    if (
      export XSAI_NCNN_AME=1
      run_workload_cmd /bin/ncnn_test_convolution_3
    ); then
      echo "[xsai-workload] NCNN_TEST_PASS"
    else
      rc=$?
      echo "[xsai-workload] NCNN_TEST_FAIL rc=$rc"
      return "$rc"
    fi
  fi
  echo "[xsai-workload] NCNN_AME_SMOKE_PASS output=$scratch"
)

run_selected_workload()
{
  case "$WORKLOAD" in
    none)
      log "workload disabled"
      WORKLOAD_STATUS=0
      ;;
    shell)
      log "workload set to shell; skipping automatic execution"
      WORKLOAD_STATUS=0
      ;;
    hello_xsai)
      log "launching hello_xsai"
      run_and_capture /bin/hello_xsai
      ;;
    gemm_precomp)
      log "launching gemm_precomp"
      run_and_capture /bin/gemm_precomp
      ;;
    pmu_test)
      log "launching pmu_test"
      run_and_capture /bin/pmu_test
      ;;
    test-backend-ops)
      log "launching test-backend-ops"
      if run_llama_test_backend_ops; then
        WORKLOAD_STATUS=0
      else
        WORKLOAD_STATUS=$?
      fi
      ;;
    llama-bench)
      log "launching llama-bench"
      if run_llama_bench; then
        WORKLOAD_STATUS=0
      else
        WORKLOAD_STATUS=$?
      fi
      ;;
    llama-simple|llama-simple-xsai)
      log "launching llama-simple-xsai"
      if run_llama_simple; then
        WORKLOAD_STATUS=0
      else
        WORKLOAD_STATUS=$?
      fi
      ;;
    llama-xsai)
      log "launching llama-xsai"
      if run_llama_xsai; then
        WORKLOAD_STATUS=0
      else
        WORKLOAD_STATUS=$?
      fi
      ;;
    mnn-smoke)
      log "launching mnn smoke"
      if run_mnn_smoke; then
        WORKLOAD_STATUS=0
      else
        WORKLOAD_STATUS=$?
      fi
      ;;
    ncnn-smoke)
      log "launching ncnn smoke"
      if run_ncnn_smoke; then
        WORKLOAD_STATUS=0
      else
        WORKLOAD_STATUS=$?
      fi
      ;;
    *)
      warn "unknown WORKLOAD: $WORKLOAD"
      WORKLOAD_STATUS=2
      ;;
  esac
}
