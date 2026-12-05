#!/usr/bin/env bash
set -Eeuo pipefail
ulimit -n 65536 2>/dev/null || true
source "$(dirname "$0")/config.sh"

MODE=${1:?usage: vm_sglang.sh sglang_dp2|sglang_dp2_fused|sglang_dp4|sglang_dp8|sglang_afd4|sglang_afd2|sglang_afd4_tp2|sglang_afd2_tp2}
HERE=$(cd "$(dirname "$0")" && pwd)
SGLANG_IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang-jax:v0.1.0rc0}"
MODEL="${MODEL:-Qwen/Qwen3-30B-A3B}"
PORT="${PORT:-30000}"
CONCURRENCIES="${SGLANG_CONCURRENCIES:-16 128}"
CONTAINER=sglang-afd
W=$VM_WORKDIR
STATUS_FILE=$W/logs/$MODE.status
DEST=$RUNS_URI/$(vm_run_id)

AFD_N_ATTN=0
AFD_ATTN_TP=1
AFD_SKIP_EXP_ATTN="${AFD_SKIP_EXP_ATTN:-0}"
AFD_LAYOUT="${AFD_LAYOUT:-row}"
AFD_RS_COMBINE="${AFD_RS_COMBINE:-0}"
AFD_INT8_EXPERTS="${AFD_INT8_EXPERTS:-0}"
AFD_PINGPONG="${AFD_PINGPONG:-0}"
AFD_SKIP_EXP_LMHEAD="${AFD_SKIP_EXP_LMHEAD:-0}"
AFD_COMPACT_PREFILL="${AFD_COMPACT_PREFILL:-0}"
AFD_PALLAS_RING_AG="${AFD_PALLAS_RING_AG:-0}"
AFD_PREFILL_PINGPONG="${AFD_PREFILL_PINGPONG:-0}"
AFD_RPA_BKV="${AFD_RPA_BKV:-0}"
AFD_RDMA="${AFD_RDMA:-0}"
MIXED_CHUNK="${SGLANG_MIXED_CHUNK:-0}"
CHUNKED_PREFILL="${SGLANG_CHUNKED_PREFILL_SIZE:-}"
SGLANG_PROFILE="${SGLANG_PROFILE:-1}"
PROFILE_STEADY_USERS=0
INPUT_LEN="${SGLANG_INPUT_LEN:-1024}"
OUTPUT_LEN="${SGLANG_OUTPUT_LEN:-256}"
KV_DTYPE="${SGLANG_KV_DTYPE:-auto}"
RESULT_TAG="${SGLANG_RESULT_TAG:-$MODE}"
RESULTS=$W/results/sglang/$RESULT_TAG
PROFILE_DIR=$W/profile/$RESULT_TAG
SERVER_LOG=$W/logs/server_$RESULT_TAG.log
mkdir -p "$W/logs" "$RESULTS" "$PROFILE_DIR" "$W/cache/$RESULT_TAG" "$W/hf"
echo RUNNING > "$STATUS_FILE"
trap 'echo FAILED > "$STATUS_FILE"' ERR

MAX_REQS="${SGLANG_MAX_REQS:-}"
MOE_BACKEND="${SGLANG_MOE_BACKEND:-epmoe}"
SERVE_ARGS=()
case "$MODE" in
  sglang_dp2)
    SERVE_ARGS=(--tp-size 8 --dp-size 2 --ep-size 8)
    ;;
  sglang_dp2_fused)
    MOE_BACKEND=fused
    SERVE_ARGS=(--tp-size 8 --dp-size 2 --ep-size 8)
    ;;
  sglang_dp4)
    SERVE_ARGS=(--tp-size 8 --dp-size 4 --ep-size 8)
    ;;
  sglang_dp4_int8)
    AFD_INT8_EXPERTS=1
    SERVE_ARGS=(--tp-size 8 --dp-size 4 --ep-size 8)
    ;;
  sglang_dp8)
    SERVE_ARGS=(--tp-size 8 --dp-size 8 --ep-size 8)
    ;;
  sglang_afd4)
    AFD_N_ATTN=4
    ;;
  sglang_afd2)
    AFD_N_ATTN=2
    ;;
  sglang_afd4_tp2)
    AFD_N_ATTN=4; AFD_ATTN_TP=2
    ;;
  sglang_afd2_tp2)
    AFD_N_ATTN=2; AFD_ATTN_TP=2
    ;;
  sglang_afd4_rs)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row; AFD_RS_COMBINE=1
    ;;
  sglang_afd4_int8)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row; AFD_INT8_EXPERTS=1
    ;;
  sglang_afd4_tp2_int8)
    AFD_N_ATTN=4; AFD_ATTN_TP=2; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row; AFD_INT8_EXPERTS=1
    ;;
  sglang_afd4_naive)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=naive
    ;;
  sglang_afd4_checker)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=checkerboard
    ;;
  sglang_afd2_skipattn)
    AFD_N_ATTN=2; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row; AFD_RS_COMBINE=1
    ;;
  sglang_afd4_pingpong)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_PINGPONG=1
    ;;
  sglang_afd4_pingpong_int8)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1
    ;;
  sglang_afd4_pingpong_int8_rdma)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1; AFD_RDMA=1
    ;;
  sglang_afd4_pingpong_int8_rdma_dec1k)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1; AFD_RDMA=1
    INPUT_LEN=256; OUTPUT_LEN=1024; CONCURRENCIES="${SGLANG_CONCURRENCIES:-64 128}"; PROFILE_STEADY_USERS=128
    ;;
  sglang_afd4_rs_snake_int8_dec1k)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1
    INPUT_LEN=256; OUTPUT_LEN=1024; CONCURRENCIES="${SGLANG_CONCURRENCIES:-64 128}"; PROFILE_STEADY_USERS=128
    ;;
  sglang_afd4_pingpong_int8_rdma_c64)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1; AFD_RDMA=1
    CONCURRENCIES="64"; SGLANG_PROFILE=0
    ;;
  sglang_cmp_*)
    # sglang_cmp_<config>_<workload>: one same-VM comparison grid.
    cmp_rest=${MODE#sglang_cmp_}; cmp_cfg=${cmp_rest%%_*}; cmp_wl=${cmp_rest#*_}
    case "$cmp_cfg" in
      coloc) AFD_INT8_EXPERTS=1; SERVE_ARGS=(--tp-size 8 --dp-size 4 --ep-size 8) ;;
      rdma|ring|combo)
        AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1
        case "$cmp_cfg" in
          rdma) AFD_RDMA=1 ;;
          ring) AFD_PALLAS_RING_AG=1; AFD_COMPACT_PREFILL=1; AFD_SKIP_EXP_LMHEAD=1 ;;
          combo) AFD_RDMA=1; AFD_COMPACT_PREFILL=1; AFD_SKIP_EXP_LMHEAD=1 ;;
        esac
        ;;
      *) echo "unknown comparison config $cmp_cfg" >&2; exit 2 ;;
    esac
    case "$cmp_wl" in
      chat) INPUT_LEN=1024; OUTPUT_LEN=256; SGLANG_GSM8K_LIMIT=200 ;;
      dec) INPUT_LEN=256; OUTPUT_LEN=1024 ;;
      4k) INPUT_LEN=4096; OUTPUT_LEN=256 ;;
      *) echo "unknown comparison workload $cmp_wl" >&2; exit 2 ;;
    esac
    CONCURRENCIES="64 128"; SGLANG_PROFILE=0
    ;;
  sglang_dp4_int8_c64)
    AFD_INT8_EXPERTS=1; CONCURRENCIES="64"; SGLANG_PROFILE=0
    SERVE_ARGS=(--tp-size 8 --dp-size 4 --ep-size 8)
    ;;
  sglang_afd4_pingpong_int8_dec1k)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1
    INPUT_LEN=256; OUTPUT_LEN=1024; CONCURRENCIES="${SGLANG_CONCURRENCIES:-64 128}"
    ;;
  sglang_dp4_int8_dec1k)
    AFD_INT8_EXPERTS=1; INPUT_LEN=256; OUTPUT_LEN=1024; CONCURRENCIES="${SGLANG_CONCURRENCIES:-64 128}"; PROFILE_STEADY_USERS=128
    SERVE_ARGS=(--tp-size 8 --dp-size 4 --ep-size 8)
    ;;
  sglang_afd4_pingpong_int8_fp8kv)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1; KV_DTYPE=fp8_e4m3
    ;;
  sglang_dp4_int8_4k)
    AFD_INT8_EXPERTS=1; INPUT_LEN=4096; OUTPUT_LEN=256; MAX_REQS="${SGLANG_MAX_REQS:-256}"; CONCURRENCIES="${SGLANG_CONCURRENCIES:-64 128 256}"
    SERVE_ARGS=(--tp-size 8 --dp-size 4 --ep-size 8)
    ;;
  sglang_afd4_pingpong_int8_4k)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1
    INPUT_LEN=4096; OUTPUT_LEN=256; MAX_REQS="${SGLANG_MAX_REQS:-256}"; CONCURRENCIES="${SGLANG_CONCURRENCIES:-64 128 256}"
    ;;
  sglang_afd4_rs_snake_int8_4k)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1
    INPUT_LEN=4096; OUTPUT_LEN=256; MAX_REQS="${SGLANG_MAX_REQS:-256}"; CONCURRENCIES="${SGLANG_CONCURRENCIES:-64 128 256}"
    ;;
  sglang_afd4_pp_int8_hi)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1
    MAX_REQS="${SGLANG_MAX_REQS:-1024}"; CONCURRENCIES="${SGLANG_CONCURRENCIES:-128 256 384 512}"
    ;;
  sglang_dp4_int8_hi)
    AFD_INT8_EXPERTS=1; MAX_REQS="${SGLANG_MAX_REQS:-512}"; CONCURRENCIES="${SGLANG_CONCURRENCIES:-128 256 384 512}"
    SERVE_ARGS=(--tp-size 8 --dp-size 4 --ep-size 8)
    ;;
  sglang_afd4_pp_int8_4k_hi)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1
    INPUT_LEN=4096; OUTPUT_LEN=256; MAX_REQS="${SGLANG_MAX_REQS:-1024}"; CONCURRENCIES="${SGLANG_CONCURRENCIES:-128 256 384 512}"
    ;;
  sglang_dp4_int8_4k_hi)
    AFD_INT8_EXPERTS=1; INPUT_LEN=4096; OUTPUT_LEN=256; MAX_REQS="${SGLANG_MAX_REQS:-512}"; CONCURRENCIES="${SGLANG_CONCURRENCIES:-128 256 384 512}"
    SERVE_ARGS=(--tp-size 8 --dp-size 4 --ep-size 8)
    ;;
  sglang_afd4_pp_int8_dec1k_hi)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1
    INPUT_LEN=256; OUTPUT_LEN=1024; MAX_REQS="${SGLANG_MAX_REQS:-1024}"; CONCURRENCIES="${SGLANG_CONCURRENCIES:-256 512}"
    ;;
  sglang_dp4_int8_dec1k_hi)
    AFD_INT8_EXPERTS=1; INPUT_LEN=256; OUTPUT_LEN=1024; MAX_REQS="${SGLANG_MAX_REQS:-512}"; CONCURRENCIES="${SGLANG_CONCURRENCIES:-256 512}"
    SERVE_ARGS=(--tp-size 8 --dp-size 4 --ep-size 8)
    ;;
  sglang_afd4_pp_int8_4k_c16)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1; AFD_SKIP_EXP_LMHEAD=1
    INPUT_LEN=4096; OUTPUT_LEN=256; MAX_REQS=128; CONCURRENCIES="16"; SGLANG_PROFILE=0
    ;;
  sglang_dp4_int8_4k_c16)
    AFD_INT8_EXPERTS=1; INPUT_LEN=4096; OUTPUT_LEN=256; MAX_REQS=128; CONCURRENCIES="16"; SGLANG_PROFILE=0
    SERVE_ARGS=(--tp-size 8 --dp-size 4 --ep-size 8)
    ;;
  sglang_afd4_pp_int8_dec1k_fill)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1; AFD_SKIP_EXP_LMHEAD=1
    INPUT_LEN=256; OUTPUT_LEN=1024; MAX_REQS=1024; CONCURRENCIES="16 384"; SGLANG_PROFILE=0
    ;;
  sglang_dp4_int8_dec1k_fill)
    AFD_INT8_EXPERTS=1; INPUT_LEN=256; OUTPUT_LEN=1024; MAX_REQS=512; CONCURRENCIES="16 384"; SGLANG_PROFILE=0
    SERVE_ARGS=(--tp-size 8 --dp-size 4 --ep-size 8)
    ;;
  sglang_afd4_pp_int8_1k_c1024)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1; AFD_SKIP_EXP_LMHEAD=1
    INPUT_LEN=1024; OUTPUT_LEN=256; MAX_REQS=2048; CONCURRENCIES="1024"; SGLANG_PROFILE=0
    ;;
  sglang_dp4_int8_1k_c1024)
    AFD_INT8_EXPERTS=1; INPUT_LEN=1024; OUTPUT_LEN=256; MAX_REQS=1024; CONCURRENCIES="1024"; SGLANG_PROFILE=0
    SERVE_ARGS=(--tp-size 8 --dp-size 4 --ep-size 8)
    ;;
  sglang_afd4_pp_int8_dec1k_c1024)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1; AFD_SKIP_EXP_LMHEAD=1
    INPUT_LEN=256; OUTPUT_LEN=1024; MAX_REQS=2048; CONCURRENCIES="1024"; SGLANG_PROFILE=0
    ;;
  sglang_afd4_pp_int8_compact_4k)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1; AFD_SKIP_EXP_LMHEAD=1; AFD_COMPACT_PREFILL=1
    INPUT_LEN=4096; OUTPUT_LEN=256; MAX_REQS=512; CONCURRENCIES="64 256"; SGLANG_PROFILE=0
    ;;
  sglang_afd4_pp_pallas_int8)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1; AFD_SKIP_EXP_LMHEAD=1; AFD_COMPACT_PREFILL=1; AFD_PALLAS_RING_AG=1
    INPUT_LEN=1024; OUTPUT_LEN=256; MAX_REQS=1024; CONCURRENCIES="256 512"; SGLANG_PROFILE=0
    ;;
  sglang_afd4_pp_pallas_int8_dec1k)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1; AFD_SKIP_EXP_LMHEAD=1; AFD_COMPACT_PREFILL=1; AFD_PALLAS_RING_AG=1
    INPUT_LEN=256; OUTPUT_LEN=1024; MAX_REQS=1024; CONCURRENCIES="256 384 512"; SGLANG_PROFILE=0
    ;;
  sglang_afd4_pp_pallas_1k_fill)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1; AFD_SKIP_EXP_LMHEAD=1; AFD_COMPACT_PREFILL=1; AFD_PALLAS_RING_AG=1
    INPUT_LEN=1024; OUTPUT_LEN=256; MAX_REQS=1024; CONCURRENCIES="16 64 128 384"; SGLANG_PROFILE=0
    ;;
  sglang_afd4_pp_pallas_4k_fill)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1; AFD_SKIP_EXP_LMHEAD=1; AFD_COMPACT_PREFILL=1; AFD_PALLAS_RING_AG=1
    INPUT_LEN=4096; OUTPUT_LEN=256; MAX_REQS=1024; CONCURRENCIES="16 128 384 512"; SGLANG_PROFILE=0
    ;;
  sglang_afd4_pp_pallas_dec1k_fill)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1; AFD_SKIP_EXP_LMHEAD=1; AFD_COMPACT_PREFILL=1; AFD_PALLAS_RING_AG=1
    INPUT_LEN=256; OUTPUT_LEN=1024; MAX_REQS=512; CONCURRENCIES="16 64 128"; SGLANG_PROFILE=0
    ;;
  sglang_afd4_pp_pallas_prefill_4k)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1; AFD_SKIP_EXP_LMHEAD=1; AFD_COMPACT_PREFILL=1; AFD_PALLAS_RING_AG=1; AFD_PREFILL_PINGPONG=1
    INPUT_LEN=4096; OUTPUT_LEN=256; MAX_REQS=512; CONCURRENCIES="64 256"; SGLANG_PROFILE=0
    ;;
  sglang_afd4_pp_pallas_prefill_1k)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1; AFD_PINGPONG=1; AFD_SKIP_EXP_LMHEAD=1; AFD_COMPACT_PREFILL=1; AFD_PALLAS_RING_AG=1; AFD_PREFILL_PINGPONG=1
    INPUT_LEN=1024; OUTPUT_LEN=256; MAX_REQS=1024; CONCURRENCIES="256 512"; SGLANG_PROFILE=0
    ;;
  sglang_dp4_int8_dec1k_c1024)
    AFD_INT8_EXPERTS=1; INPUT_LEN=256; OUTPUT_LEN=1024; MAX_REQS=1024; CONCURRENCIES="1024"; SGLANG_PROFILE=0
    SERVE_ARGS=(--tp-size 8 --dp-size 4 --ep-size 8)
    ;;
  sglang_afd4_tp2_rs)
    AFD_N_ATTN=4; AFD_ATTN_TP=2; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row; AFD_RS_COMBINE=1
    ;;
  sglang_afd4_tp2_rs_int8)
    AFD_N_ATTN=4; AFD_ATTN_TP=2; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1
    ;;
  sglang_afd4_rs_snake)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1
    ;;
  sglang_afd4_rs_snake_int8)
    AFD_N_ATTN=4; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row_snake; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1
    ;;
  sglang_afd6_rs_int8)
    AFD_N_ATTN=6; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=row; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1
    ;;
  sglang_afd6_tp2_rs_int8)
    AFD_N_ATTN=6; AFD_ATTN_TP=2; AFD_SKIP_EXP_ATTN=1; AFD_LAYOUT=col; AFD_RS_COMBINE=1; AFD_INT8_EXPERTS=1
    ;;
  *)
    echo "unknown sglang mode $MODE" >&2
    exit 2
    ;;
esac

if [ "$AFD_N_ATTN" -gt 0 ]; then
  SERVE_ARGS=(--tp-size 8 --dp-size $((8 / AFD_ATTN_TP)) --ep-size 8)
  if [ -z "$MAX_REQS" ]; then
    MAX_REQS=$([ "$AFD_N_ATTN" -eq 2 ] && echo 512 || echo 256)
  fi
else
  MAX_REQS="${MAX_REQS:-128}"
fi

DEFAULT_CTX=$([ $((INPUT_LEN + OUTPUT_LEN)) -gt 4096 ] && echo 8192 || echo 4096)
COMMON_ARGS=(
  --model-path "$MODEL"
  --trust-remote-code
  --device tpu
  --dtype bfloat16
  --kv-cache-dtype "$KV_DTYPE"
  --attention-backend "${SGLANG_ATTN_BACKEND:-fa}"
  --moe-backend "$MOE_BACKEND"
  --page-size "${SGLANG_PAGE_SIZE:-128}"
  --max-running-requests "$MAX_REQS"
  --context-length "${SGLANG_CTX_LEN:-$DEFAULT_CTX}"
  --mem-fraction-static "${SGLANG_MEM_FRAC:-0.90}"
  --disable-radix-cache
  --download-dir /hf
  --host 0.0.0.0
  --port "$PORT"
)
if [ "$MIXED_CHUNK" = 1 ]; then
  COMMON_ARGS+=(--enable-mixed-chunk)
fi
if [ -n "$CHUNKED_PREFILL" ]; then
  COMMON_ARGS+=(--chunked-prefill-size "$CHUNKED_PREFILL")
fi
if [ "${SGLANG_FAST_PRECOMPILE:-1}" = 1 ]; then
  if [ "$MAX_REQS" -ge 2048 ]; then
    BS_PADS=(16 32 128 256 512 1024 2048)
  elif [ "$MAX_REQS" -ge 1024 ]; then
    BS_PADS=(16 32 128 256 512 1024)
  elif [ "$MAX_REQS" -ge 512 ]; then
    BS_PADS=(16 32 128 256 512)
  elif [ "$MAX_REQS" -ge 256 ]; then
    BS_PADS=(16 32 128 256)
  else
    BS_PADS=(16 128)
  fi
  COMMON_ARGS+=(--precompile-bs-paddings "${BS_PADS[@]}" --precompile-token-paddings 1024 4096 8192 16384)
fi

upload_results() {
  timeout 600 gcloud storage rsync -r "$W/results/" "$DEST/results/" --quiet || echo "WARN: results upload failed"
  timeout 600 gcloud storage rsync -r "$W/logs/" "$DEST/logs/" --quiet || echo "WARN: log upload failed"
  if [ -d "$W/profile" ] && [ -n "$(ls -A "$W/profile" 2>/dev/null)" ]; then
    timeout 600 gcloud storage rsync -r "$W/profile/" "$DEST/profile/" --quiet || echo "WARN: profile upload failed"
  fi
}

if ! docker image inspect "$SGLANG_IMAGE" >/dev/null 2>&1; then
  timeout 1800 docker pull "$SGLANG_IMAGE"
fi

docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

# Record exact TPU physical 2x4 mesh coordinates and package versions before serving.
docker run --rm --privileged --net=host \
  --ulimit nofile=1048576:1048576 \
  "$SGLANG_IMAGE" python3 -c "
import jax, importlib.metadata
for pkg in ('sglang-jax', 'jax', 'jaxlib', 'libtpu', 'flax', 'transformers'):
    try:
        print(f'{pkg}: {importlib.metadata.version(pkg)}')
    except Exception:
        pass
for d in jax.devices():
    print(f'device id={d.id} coords={getattr(d, \"coords\", None)} kind={d.device_kind}')
" | tee "$RESULTS/devices_and_versions.txt"

if [ "$AFD_N_ATTN" -gt 0 ]; then
  LAUNCH_CMD=(python3 -u /afd/launch_sglang_afd.py "${COMMON_ARGS[@]}" "${SERVE_ARGS[@]}")
  EXTRA_AFD=(-v "$HERE:/afd:ro" -e "AFD_N_ATTN=$AFD_N_ATTN" -e "AFD_ATTN_TP=$AFD_ATTN_TP" -e "AFD_SKIP_EXP_ATTN=$AFD_SKIP_EXP_ATTN" -e "AFD_LAYOUT=$AFD_LAYOUT" -e "AFD_RS_COMBINE=$AFD_RS_COMBINE" -e "AFD_INT8_EXPERTS=$AFD_INT8_EXPERTS" -e "AFD_PINGPONG=$AFD_PINGPONG" -e "AFD_SKIP_EXP_LMHEAD=$AFD_SKIP_EXP_LMHEAD" -e "AFD_COMPACT_PREFILL=$AFD_COMPACT_PREFILL" -e "AFD_PALLAS_RING_AG=$AFD_PALLAS_RING_AG" -e "AFD_PREFILL_PINGPONG=$AFD_PREFILL_PINGPONG" -e "AFD_RPA_BKV=$AFD_RPA_BKV" -e "AFD_RDMA=$AFD_RDMA" -e PYTHONPATH=/afd)
elif [ "$AFD_INT8_EXPERTS" = 1 ]; then
  LAUNCH_CMD=(python3 -u -m sgl_jax.launch_server "${COMMON_ARGS[@]}" "${SERVE_ARGS[@]}")
  EXTRA_AFD=(-v "$HERE:/afd:ro" -e "AFD_N_ATTN=0" -e "AFD_INT8_EXPERTS=1" -e PYTHONPATH=/afd)
else
  LAUNCH_CMD=(python3 -u -m sgl_jax.launch_server "${COMMON_ARGS[@]}" "${SERVE_ARGS[@]}")
  EXTRA_AFD=()
fi

printf '%q ' "${LAUNCH_CMD[@]}" > "$RESULTS/serve_cmd.txt"

echo "$(date -Is) starting sglang-jax ($MODE)"
docker run -d --name "$CONTAINER" \
  --privileged --net=host \
  --ulimit nofile=1048576:1048576 \
  -v /dev/shm:/dev/shm --shm-size 150gb \
  -v "$W/cache/$RESULT_TAG:/jit_cache" \
  -v "$W/hf:/hf" \
  -v "$W/results:/results" \
  -v "$PROFILE_DIR:/profile" \
  -e HF_HOME=/hf \
  -e JAX_COMPILATION_CACHE_DIR=/jit_cache \
  -e SGLANG_JAX_PROFILE_DIR=/profile \
  -e PYTHONUNBUFFERED=1 \
  ${EXTRA_AFD[@]+"${EXTRA_AFD[@]}"} \
  "$SGLANG_IMAGE" \
  "${LAUNCH_CMD[@]}" >/dev/null

docker logs -f "$CONTAINER" > "$SERVER_LOG" 2>&1 &

start=$(date +%s)
until curl -sf --max-time 10 "http://localhost:$PORT/health" >/dev/null; do
  if [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" != true ]; then
    echo "Server container exited during startup. Last log lines:" >&2
    tail -60 "$SERVER_LOG" >&2
    false
  fi
  if [ $(( $(date +%s) - start )) -gt 3600 ]; then
    echo "Server not healthy after 60 minutes." >&2
    false
  fi
  sleep 15
done
echo "$(date -Is) server healthy after $(( $(date +%s) - start ))s" | tee "$RESULTS/startup.txt"

python3 - "$MODEL" "$PORT" "$RESULTS/sanity.json" "$RESULTS/greedy.json" <<'PY'
import json, sys, urllib.request

model, port, out, greedy_out = sys.argv[1:5]
headers = {"Content-Type": "application/json"}
cases = [
    ("What is the capital of France? Answer in one word.", "Paris"),
    ("What is 17 * 23? Reply with just the number.", "391"),
    ("Count from 1 to 30, separated by commas and spaces. Output only the numbers.", "27, 28, 29, 30"),
    ("Explain in three sentences why the sky is blue.", "scatter"),
]
results, ok = [], True
for prompt, expect in cases:
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": 200,
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/chat/completions",
        json.dumps(body).encode(),
        headers,
    )
    reply = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"]
    squash = lambda t: "".join(t.lower().split())
    passed = squash(expect) in squash(reply)
    ok &= passed
    results.append({"prompt": prompt, "expect": expect, "reply": reply, "pass": passed})
    print(("PASS" if passed else "FAIL"), repr(prompt), "->", repr(reply[:300]))
json.dump({"all_pass": ok, "cases": results}, open(out, "w"), indent=2)

prompts = [
    "The three laws of thermodynamics are",
    "def fibonacci(n):",
    "In 1969, the Apollo 11 mission",
    "A mixture-of-experts language model routes each token to",
]
greedy = []
for p in prompts:
    body = {"model": model, "prompt": p, "temperature": 0, "max_tokens": 32, "logprobs": 1}
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/completions",
        json.dumps(body).encode(),
        headers,
    )
    choice = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]
    greedy.append({
        "prompt": p,
        "text": choice["text"],
        "tokens": (choice.get("logprobs") or {}).get("tokens"),
    })
json.dump(greedy, open(greedy_out, "w"), indent=2)
sys.exit(0 if ok else 1)
PY
upload_results

run_bench() {
  local c=$1 n=$2 out_file=$3
  echo "$(date -Is) bench c=$c n=$n in=$INPUT_LEN out=$OUTPUT_LEN -> $out_file"
  python3 - "$MODEL" "$PORT" "$c" "$n" "$out_file" "$INPUT_LEN" "$OUTPUT_LEN" <<'PY'
import concurrent.futures, json, random, statistics, sys, time, urllib.request

model, port, conc, n_prompts, out_file = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
in_len, out_len = int(sys.argv[6]), int(sys.argv[7])
rng = random.Random(42)
prompts = [[rng.randint(100, 10000) for _ in range(in_len)] for _ in range(n_prompts)]

def run_one(prompt):
    body = {
        "model": model,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": out_len,
        "ignore_eos": True,
        "stream": True,
    }
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    chunks = 0
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            txt = obj["choices"][0].get("text", "")
            if txt:
                if first is None:
                    first = time.perf_counter()
                chunks += 1
    t1 = time.perf_counter()
    ttft_ms = (first - t0) * 1000.0 if first else (t1 - t0) * 1000.0
    tpot_ms = ((t1 - first) * 1000.0 / max(chunks - 1, 1)) if first and chunks > 1 else 0.0
    return {"ok": chunks > 0, "tokens": chunks, "ttft_ms": ttft_ms, "tpot_ms": tpot_ms, "e2el_ms": (t1 - t0) * 1000.0}

t_start = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
    rows = list(pool.map(run_one, prompts))
wall = time.perf_counter() - t_start

ok_rows = [r for r in rows if r["ok"]]
total_out = sum(r["tokens"] for r in ok_rows)
ttfts = sorted(r["ttft_ms"] for r in ok_rows)
tpots = sorted(r["tpot_ms"] for r in ok_rows if r["tpot_ms"] > 0)
p99 = lambda arr: arr[min(len(arr) - 1, int(len(arr) * 0.99))] if arr else 0.0

summary = {
    "concurrency": conc,
    "completed": len(ok_rows),
    "failed": len(rows) - len(ok_rows),
    "duration_s": wall,
    "total_output_tokens": total_out,
    "output_throughput": total_out / wall if wall > 0 else 0.0,
    "mean_ttft_ms": statistics.mean(ttfts) if ttfts else 0.0,
    "p99_ttft_ms": p99(ttfts),
    "mean_tpot_ms": statistics.mean(tpots) if tpots else 0.0,
    "p99_tpot_ms": p99(tpots),
    "per_user_tok_s": (1000.0 / statistics.mean(tpots)) if tpots else 0.0,
}
print(json.dumps(summary, indent=2))
json.dump(summary, open(out_file, "w"), indent=2)
PY
}

# Warmup small + large batch.
run_bench 4 8 "$RESULTS/warmup_c4.json" >/dev/null 2>&1 || true
rm -f "$RESULTS/warmup_c4.json"

for c in $CONCURRENCIES; do
  n=$(( 5 * c > 40 ? 5 * c : 40 ))
  [ "$n" -gt 256 ] && n=256
  [ "$n" -lt "$c" ] && n=$c
  for r in $(seq 1 "$REPEATS"); do
    run_bench "$c" "$n" "$RESULTS/sglang_c${c}_r${r}.json" 2>&1 | tee "$W/logs/${MODE}_c${c}_r${r}.log"
    upload_results
  done
done

if [ "$PROFILE_STEADY_USERS" -gt 0 ]; then
  echo "$(date -Is) capturing steady-state decode profile at $PROFILE_STEADY_USERS users"
  python3 - "$MODEL" "$PORT" "$PROFILE_STEADY_USERS" "$INPUT_LEN" "$OUTPUT_LEN" <<'PY' || echo "WARN: steady-state profiling failed"
import concurrent.futures, json, random, sys, time, urllib.request

model, port, users, in_len, out_len = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
headers = {"Content-Type": "application/json"}

def post(path, payload, timeout=120):
    req = urllib.request.Request(f"http://localhost:{port}{path}", json.dumps(payload).encode(), headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")

rng = random.Random(7)
prompts = [[rng.randint(100, 10000) for _ in range(in_len)] for _ in range(users)]

def send_one(p):
    return post("/v1/completions", {"model": model, "prompt": p, "temperature": 0, "max_tokens": out_len, "ignore_eos": True}, timeout=900)

with concurrent.futures.ThreadPoolExecutor(max_workers=users) as pool:
    futures = [pool.submit(send_one, p) for p in prompts]
    time.sleep(10)
    post("/start_profile", {"output_dir": f"/profile/steady_c{users}", "num_steps": 5})
    for f in futures:
        f.result()
try:
    post("/stop_profile", {})
except Exception:
    pass
print("STEADY_PROFILE_OK")
PY
fi

if [ "$SGLANG_PROFILE" = 1 ]; then
  echo "$(date -Is) capturing post-bench prefill+decode profile"
  python3 - "$MODEL" "$PORT" "$PROFILE_DIR" "$RESULTS/profile_summary.json" "$INPUT_LEN" <<'PY' || echo "WARN: post-bench profiling failed"
import collections, concurrent.futures, gzip, json, pathlib, random, sys, time, urllib.request

model, port, prof_dir, out_summary, in_len = sys.argv[1], int(sys.argv[2]), pathlib.Path(sys.argv[3]), sys.argv[4], int(sys.argv[5])
headers = {"Content-Type": "application/json"}

def post(path, payload):
    req = urllib.request.Request(f"http://localhost:{port}{path}", json.dumps(payload).encode(), headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read().decode("utf-8", errors="ignore")

try:
    post("/start_profile", {
        "output_dir": "/profile",
        "num_steps": 5,
        "profile_by_stage": True,
        "profile_stages": ["prefill", "decode"],
    })
except Exception as e:
    print(f"stage profile fallback: {e}")
    post("/start_profile", {"output_dir": "/profile", "num_steps": 5})

rng = random.Random(123)
prompts = [[rng.randint(100, 10000) for _ in range(in_len)] for _ in range(32)]

def send_one(p):
    body = {"model": model, "prompt": p, "temperature": 0, "max_tokens": 16, "ignore_eos": True}
    req = urllib.request.Request(f"http://localhost:{port}/v1/completions", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=300) as resp:
        return resp.read()

with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
    list(pool.map(send_one, prompts))

try:
    post("/stop_profile", {})
except Exception:
    pass
time.sleep(2)

def summarize_trace(gz_path):
    with gzip.open(gz_path, "rb") as f:
        data = json.load(f)
    events = data.get("traceEvents", [])
    tpu_pids = {}
    for e in events:
        if e.get("ph") == "M" and e.get("name") == "process_name":
            pname = str(e.get("args", {}).get("name", ""))
            if ("TPU:" in pname or "TPU " in pname or "/device:TPU" in pname) and "SparseCore" not in pname:
                tpu_pids[e["pid"]] = pname
    target_pids = sorted(tpu_pids.keys())
    if not target_pids:
        return {"trace_file": str(gz_path), "note": "no TPU pid metadata found", "num_events": len(events)}
    # Summarize first chip (attn rank 0) and last chip (expert rank 7) if multiple TPU pids exist
    sample_pids = [target_pids[0]] if len(target_pids) == 1 else [target_pids[0], target_pids[-1]]
    out = {"trace_file": str(gz_path), "chips": {}}
    for pid in sample_pids:
        by_cat = collections.defaultdict(float)
        by_op = collections.defaultdict(float)
        for e in events:
            if e.get("pid") != pid or e.get("ph") != "X":
                continue
            dur_ms = float(e.get("dur", 0.0)) / 1000.0
            if dur_ms <= 0:
                continue
            name = str(e.get("name", ""))
            low = name.lower()
            if "all-gather" in low or "all_gather" in low:
                cat = "all_gather"
            elif "reduce-scatter" in low or "reduce_scatter" in low or "psum_scatter" in low:
                cat = "reduce_scatter"
            elif "all-reduce" in low or "all_reduce" in low:
                cat = "all_reduce"
            elif "all-to-all" in low or "all_to_all" in low:
                cat = "all_to_all"
            elif "ragged_paged_attention" in low or "flash_attention" in low or "rpa" in low:
                cat = "attention_rpa"
            elif "gmm" in low or "ragged_dot" in low or "megablox" in low:
                cat = "moe_gmm"
            elif "copy" in low or "dma" in low:
                cat = "copy_dma"
            else:
                cat = "other"
            by_cat[cat] += dur_ms
            by_op[name] += dur_ms
        top_ops = sorted(by_op.items(), key=lambda kv: -kv[1])[:15]
        out["chips"][tpu_pids[pid]] = {
            "categories_ms": {k: round(v, 3) for k, v in sorted(by_cat.items(), key=lambda kv: -kv[1])},
            "top_ops_ms": [[k, round(v, 3)] for k, v in top_ops],
        }
    return out

summary = {}
for gz in sorted(prof_dir.rglob("*.trace.json.gz")):
    rel = str(gz.relative_to(prof_dir))
    summary[rel] = summarize_trace(gz)
json.dump(summary, open(out_summary, "w"), indent=2)
print(f"PROFILE_SUMMARY_OK traces={len(summary)}")
PY
fi

if [ "$AFD_N_ATTN" -gt 0 ]; then
  python3 - "$SERVER_LOG" "$AFD_N_ATTN" "$AFD_ATTN_TP" <<'PY'
import re, sys

log_path, n_attn, attn_tp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
n_attn_dp = max(1, n_attn // attn_tp)
text = open(log_path, errors="ignore").read()
if "AFD_PATCH_ACTIVE" not in text:
    raise SystemExit("AFD_VERIFY_FAILED: AFD_PATCH_ACTIVE not found in server log")
dp_lines = re.findall(r"#running-req per DP: \[([0-9, ]+)\]", text)
if not dp_lines:
    raise SystemExit("AFD_VERIFY_FAILED: no '#running-req per DP' lines found")
bad = []
for line in dp_lines:
    counts = [int(x.strip()) for x in line.split(",")]
    if any(c > 0 for c in counts[n_attn_dp:]):
        bad.append(counts)
if bad:
    raise SystemExit(f"AFD_VERIFY_FAILED: expert DP ranks served requests (expected 0 for idx>={n_attn_dp}): {bad[:3]}")
print(f"AFD_VERIFY_OK: AFD_PATCH_ACTIVE present and all {len(dp_lines)} DP samples had 0 reqs on expert ranks >= {n_attn_dp}")
PY
fi

if [ "${SGLANG_GSM8K_LIMIT:-0}" -gt 0 ]; then
  echo "$(date -Is) running GSM8K (limit=$SGLANG_GSM8K_LIMIT)"
  python3 - "$MODEL" "$PORT" "$SGLANG_GSM8K_LIMIT" "$RESULTS/gsm8k.json" <<'PY' || echo "WARN: gsm8k eval failed"
import concurrent.futures, json, re, sys, urllib.request

model, port, limit, out_path = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
url = f"https://datasets-server.huggingface.co/rows?dataset=openai%2Fgsm8k&config=main&split=test&offset=0&length={min(limit, 100)}"
rows = json.load(urllib.request.urlopen(url, timeout=60))["rows"]
if limit > 100:
    url2 = f"https://datasets-server.huggingface.co/rows?dataset=openai%2Fgsm8k&config=main&split=test&offset=100&length={min(limit - 100, 100)}"
    rows += json.load(urllib.request.urlopen(url2, timeout=60))["rows"]

def extract_num(text):
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else ""

def eval_one(row):
    q = row["row"]["question"]
    gold = extract_num(row["row"]["answer"])
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": 512,
        "messages": [
            {"role": "system", "content": "Solve the math problem step by step and end with '#### <number>'."},
            {"role": "user", "content": q},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    reply = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"]
    pred = extract_num(reply)
    return pred == gold

with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
    hits = list(pool.map(eval_one, rows))
acc = sum(hits) / len(hits) if hits else 0.0
res = {"n": len(hits), "correct": sum(hits), "accuracy": round(acc, 4)}
json.dump(res, open(out_path, "w"), indent=2)
print(f"GSM8K_OK n={len(hits)} correct={sum(hits)} accuracy={acc:.4f}")
PY
fi

docker rm -f "$CONTAINER" >/dev/null
upload_results
echo DONE > "$STATUS_FILE"
echo "$(date -Is) $MODE done"
