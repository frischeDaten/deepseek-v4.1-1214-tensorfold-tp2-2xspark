#!/usr/bin/env bash
# serve-tp2.sh start|stop|status|logs [rank] [lines]|print — DeepSeek-V4.1-Flash-1214 on TensorFold TP2 v0.7.5 over two
# DGX Sparks. Rank 1 starts first, then rank 0 (OpenAI-compatible API on rank 0's PORT). One container per node.
# Settings: config.env next to this script (copy config.env.example). Run it on rank 0's node (or any host with ssh
# to both nodes; a node that is this host runs locally).
#
# Adapted from bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10 v0.7.5 scripts/serve.sh and config.env.example
# (Apache-2.0, BertholomusAI): the same engine flags and ENGINE_ENV, its 64-entry TF_DS_ROUND_MS table, plus
# TF_RDMA_GID_INDEX (this repo's patch) and the site's window / stream count.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CONF=${CONF:-$HERE/config.env}
[ -f "$CONF" ] || { echo "no $CONF: cp $HERE/config.env.example $HERE/config.env and fill it in" >&2; exit 2; }
. "$CONF"
HOSTS=("$RANK0_HOST" "$RANK1_HOST")

ENGINE_ENV=(TF_DS_GRAPHS=1 TF_DS_HC_SIDE=1 TF_DS_L2_PREFETCH=1 TF_DS_ENGRAM_AIO=1 TF_DS_REPLAY_FLOOR=1 TF_DS_IDX_SPLIT=8192
  TENSORFOLD_PLAIN_SPECIALS=1 TENSORFOLD_GRAMMAR_LIB=/kit/grammar/libtfgrammar.so TENSORFOLD_SSE_KEEPALIVE=15
  TENSORFOLD_STATS_EVERY=60 TF_DS_PROMPT_ALIAS=1
  TF_DS_ROUND_MS=30.0,35.2,39.9,44.9,48.6,52.1,55.6,59.1,62.7,66.3,69.6,72.9,75.5,78.2,81.3,84.4,87.5,90.6,93.7,96.8,99.9,103.0,106.1,109.2,112.2,115.3,122.0,123.9,125.5,127.2,130.5,134.6,138.8,142.9,145.9,148.2,150.6,152.9,155.3,157.6,160.0,162.3,164.7,167.0,169.4,171.7,174.1,176.4,179.0,181.6,184.2,186.9,189.5,192.1,194.7,197.3,199.9,202.5,205.1,207.8,210.4,213.0,215.6,218.2
  TF_DS_STREAMS=$STREAMS TF_DS_ROUND_ROWS=$ROUND_ROWS TF_DS_WINDOW=$WINDOW
  TF_SEED_RANDOM=1 TF_TOP_K_MAX=56
  TF_RDMA_GID_INDEX=$GID_INDEX NCCL_IB_GID_INDEX=$GID_INDEX NCCL_IB_HCA=$RDMA_HCA TF_RDMA_DEVICES=$RDMA_HCA NCCL_SOCKET_IFNAME=$NET_IF)
# TENSORFOLD_PLAIN_SPECIALS=1 is the 1214 encoder rule: control-token text inside user or tool content is plain text.
# TF_SEED_RANDOM / TF_TOP_K_MAX are opt-in upstream; we serve with them (drop both to match upstream's default output).

on() { local h=$1; shift; if [[ $h == "$(hostname -s)" || $h == localhost ]]; then bash -c "$*"; else ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" "$*"; fi; }
run() {   # run HOST "ENV..." CMD
  local h=$1 envs=$2 cmd=$3 e="" kv
  for kv in $envs; do e="$e -e $kv"; done
  on "$h" "mkdir -p $LOGS_DIR; docker rm -f $LANE >/dev/null 2>&1; docker run -d --rm --name $LANE --gpus all --network host --ipc host \
    --ulimit memlock=-1 --ulimit stack=67108864 --cap-add IPC_LOCK --device /dev/infiniband \
    -v $ENGINE_DIR:/engine:ro -v $KIT_DIR:/kit:ro -v $MODEL_DIR:/model:ro -v $ENGRAM_DIR:/engram:ro -v $CACHE_DIR:/cache -v $LOGS_DIR:/logs \
    $e $IMAGE bash -c '( $cmd ) 2>&1 | tee /logs/$LANE.log' >/dev/null"
}
rank1_cmd() {
  echo "/engine/tf-dsv41-lanes /model /cache/rank-cache 1 2 $MASTER_IP $TP_PORT /kit --pool $WINDOW --context $CONTEXT" \
       "--streams $STREAMS --round-rows $ROUND_ROWS --engram /engram --token-map /cache/dsv41_token_map.json" \
       "--graphs 1 --side 1 --prefetch 1 --aio 1 --rdma $RDMA_HCA"
}
rank0_env() {
  echo "TF_TP_WORLD=2 TF_TP_MASTER=$MASTER_IP TF_TP_PORT=$TP_PORT TF_DS_RANK_CACHE=/cache/rank-cache TF_DS_KIT=/kit" \
       "TENSORFOLD_CUDA_KERNELS=/kit/aot TF_DS_ENGRAM=/engram TF_DS_TOKEN_MAP=/cache/dsv41_token_map.json ${ENGINE_ENV[*]}"
}
rank0_cmd() {
  echo "/engine/tensorfold-native serve /model --host 0.0.0.0 --port $PORT --name $NAME $ALIASES --context $CONTEXT" \
       "--parallel $STREAMS $SERVER_FLAGS --backend cuda"
}
stop() { local h; for h in "${HOSTS[@]}"; do on "$h" "mkdir -p $LOGS_DIR; docker logs $LANE > $LOGS_DIR/$LANE-\$(date +%m%d-%H%M).log 2>&1; docker rm -f $LANE >/dev/null 2>&1; true"; done; }
start() {
  stop
  run "$RANK1_HOST" "${ENGINE_ENV[*]}" "$(rank1_cmd)" || { echo "rank 1 start failed" >&2; return 1; }
  run "$RANK0_HOST" "$(rank0_env)" "$(rank0_cmd)" || { echo "rank 0 start failed" >&2; return 1; }
  echo "started; loading takes about a minute. Watch: $0 logs 0" >&2
}
case ${1:-} in
  start)  start ;;
  stop)   stop ;;
  print)  echo "rank 1 on $RANK1_HOST: ${ENGINE_ENV[*]}"; echo "  $(rank1_cmd)"; echo "rank 0 on $RANK0_HOST: $(rank0_env)"; echo "  $(rank0_cmd)" ;;
  status) for h in "${HOSTS[@]}"; do on "$h" "echo \$(hostname) \$(docker inspect -f '{{.State.Status}}' $LANE 2>&1) avail=\$(free -g | awk 'NR==2{print \$7}')G"; done
          on "$RANK0_HOST" "curl -s -m 5 -o /dev/null -w 'health %{http_code}\n' http://127.0.0.1:$PORT/health" ;;
  logs)   r=${2:-0}; on "${HOSTS[$r]}" "docker logs --tail ${3:-80} $LANE 2>&1" ;;
  *) echo "usage: $0 start|stop|status|logs [rank] [lines]|print" >&2; exit 2 ;;
esac
