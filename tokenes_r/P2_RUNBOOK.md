# P2 provisional Smoke Test 操作清单

主观测为原始 HotpotQA 训练集 5 题、每题 k=8、四种顺序、两个 Reader，共 40 条。以下命令从本机 `kbqa/` 根目录执行。ES 副本和服务、NAS 迁移及 A800 GPU 分配分别等待用户确认。

## 1. 恢复隔离的 Elasticsearch

本机 `/media/hnu` 为不支持 reflink 的 XFS。完整旧节点数据占 16,993,234,944 字节（15.8 GiB），HotpotQA 索引本体占 2,342,350,848 字节（2.2 GiB）。完整复制保留节点和索引元数据。启动前要求至少 20 GiB 磁盘余量。JVM heap 2 GiB，以 2 个可用处理器配置线程池。复制限速 32 MiB/s，使用低 CPU 和 I/O 优先级。

确认原节点在复制窗口保持离线。命令从原目录读取，服务写入 `tokenes_r/cache/p2-es-001` 内的私有副本。HTTP 和 transport 只在 loopback 监听，端口为 19220 和 19320。

```bash
(
  set -euo pipefail
  umask 077
  p2_es="$PWD/elasticsearch-7.10.2"
  p2_es_run="$PWD/tokenes_r/cache/p2-es-001"
  p2_es_lock="$p2_es/data/nodes/0/node.lock"
  test -d "$p2_es/data/nodes/0/indices/-haaVa3LTPuOLKELkUdPgQ"
  p2_es_listeners="$(ss -H -ltn '( sport = :9200 or sport = :9300 or sport = :19220 or sport = :19320 )')"
  test -z "$p2_es_listeners"
  test -f "$p2_es_lock"
  if fuser "$p2_es_lock"; then exit 1; fi
  test "$(df -B1 --output=avail "$PWD/tokenes_r" | tail -n 1)" -ge 21474836480
  mkdir -p "$PWD/tokenes_r/cache"
  mkdir "$p2_es_run"
  mkdir "$p2_es_run/data" "$p2_es_run/config" "$p2_es_run/logs" "$p2_es_run/tmp"
  p2_es_fingerprint() {
    (cd "$p2_es/data" && find . -type f -printf '%P\t%s\t%T@\n' | LC_ALL=C sort | sha256sum)
  }
  p2_es_before="$(p2_es_fingerprint)"
  nice -n 10 ionice -c3 rsync -a --exclude=node.lock --bwlimit=32m --info=progress2 \
    "$p2_es/data/" "$p2_es_run/data/"
  if fuser "$p2_es_lock"; then exit 1; fi
  test "$p2_es_before" = "$(p2_es_fingerprint)"
  cp "$p2_es/config/log4j2.properties" "$p2_es_run/config/"
  sed -e 's/^-Xms1g$/-Xms2g/' -e 's/^-Xmx1g$/-Xmx2g/' \
    -e "s#HeapDumpPath=data#HeapDumpPath=$p2_es_run/logs#" \
    -e "s#ErrorFile=logs/#ErrorFile=$p2_es_run/logs/#" \
    -e "s#file=logs/#file=$p2_es_run/logs/#" \
    "$p2_es/config/jvm.options" > "$p2_es_run/config/jvm.options"
  cat > "$p2_es_run/config/elasticsearch.yml" <<YAML
cluster.name: tokenes-r-p2-001
node.name: tokenes-r-p2-001
path.data: $p2_es_run/data
path.logs: $p2_es_run/logs
network.host: 127.0.0.1
http.port: 19220
transport.port: 19320
discovery.type: single-node
xpack.security.enabled: false
YAML
  cd "$p2_es_run"
  ES_PATH_CONF="$p2_es_run/config" ES_TMPDIR="$p2_es_run/tmp" JAVA_HOME="$p2_es/jdk" \
    ES_JAVA_OPTS="-XX:ActiveProcessorCount=2" nice -n 10 \
    "$p2_es/bin/elasticsearch" -d -p "$p2_es_run/elasticsearch.pid"
)
```

就绪后核对 HotpotQA 健康状态、索引 UUID 和文档数。五道 Smoke 题的首次检索由主流程发出。

```sh
curl --noproxy '*' -fsS --max-time 100 \
  'http://127.0.0.1:19220/_cluster/health/hotpotqa?wait_for_status=yellow&timeout=90s'
curl --noproxy '*' -fsS --max-time 10 \
  'http://127.0.0.1:19220/hotpotqa/_settings?flat_settings=true'
curl --noproxy '*' -fsS --max-time 30 'http://127.0.0.1:19220/hotpotqa/_count'
```

期望 `timed_out=false`、状态至少为 yellow、UUID 为 `-haaVa3LTPuOLKELkUdPgQ`、文档数 5,233,329。

## 2. 将 14B 权重迁移到 A800 NAS

8 个 BF16 分片共 29,540,067,328 字节（27.5 GiB）。请求 NAS 用户配额至少 35 GiB 可用空间。传输走现有 `a800` SSH，限速 50 MiB/s，仅净传输的理论下限约 9.4 分钟。SHA-256 核对会另行读取两端文件。暂存与最终目录位于同一 NAS，校验通过后改名发布。

```bash
(
  set -euo pipefail
  p2_src=/media/hnu/LLM/Qwen2.5-14B-Instruct
  p2_nas=/nas/luoyichen/llm_model
  p2_ssh='ssh -S none -o BatchMode=yes -o ClearAllForwardings=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ConnectTimeout=8'
  p2_checksums="$(mktemp /tmp/tokenes-r-p2-14b-sha256.XXXXXX)"
  (
    cd "$p2_src"
    find . -maxdepth 1 -type f -print0 | LC_ALL=C sort -z |
      xargs -0 -r nice -n 10 ionice -c3 sha256sum
  ) > "$p2_checksums"
  test -s "$p2_checksums"
  $p2_ssh a800 'set -eu; umask 077
    cd /nas/luoyichen/llm_model
    test ! -e Qwen2.5-14B-Instruct
    test ! -L Qwen2.5-14B-Instruct
    test ! -L .tokenes-r-p2-qwen25-14b-stage
    mkdir -p .tokenes-r-p2-qwen25-14b-stage
    test -O .tokenes-r-p2-qwen25-14b-stage
    test -w .tokenes-r-p2-qwen25-14b-stage'
  nice -n 10 ionice -c3 rsync -rt --chmod=Du=rwx,Dgo=,Fu=rw,Fgo= \
    --partial-dir=.rsync-partial --bwlimit=50m --info=progress2 \
    --rsync-path='nice -n 10 ionice -c3 rsync' -e "$p2_ssh" \
    "$p2_src/" "a800:$p2_nas/.tokenes-r-p2-qwen25-14b-stage/"
  $p2_ssh a800 'set -eu
    cd /nas/luoyichen/llm_model/.tokenes-r-p2-qwen25-14b-stage
    nice -n 10 ionice -c3 sha256sum -c -
    cd ..
    test ! -e Qwen2.5-14B-Instruct
    test ! -L Qwen2.5-14B-Instruct
    mv -Tn .tokenes-r-p2-qwen25-14b-stage Qwen2.5-14B-Instruct
    test ! -e .tokenes-r-p2-qwen25-14b-stage' < "$p2_checksums"
  printf 'Local checksums %s\n' "$p2_checksums"
)
```

## 3. 在获分配的 A800 上启动独立 14B

候选为 GPU 2，UUID `GPU-22d0e626-b6ec-a833-ffde-255fa42bee55`。盘点时该卡一个进程占用约 17.2 GiB，空闲约 62.1 GiB。需要确认该卡已有任务的资源窗口和共享许可。TP=1、BF16、32768 上下文、最多 4 个调度序列。权重约 27.5 GiB，每个满长序列的 BF16 KV 约 6 GiB。vLLM 的显存预算约 47.6 GiB（0.60 × 81,251 MiB），启动前要求空闲至少 55,000 MiB，并复查同卡任务。计划开启 14B 前缀缓存，7B 继续使用现有缓存关闭的服务，分别记录性能。

```bash
ssh -S none -o BatchMode=yes -o ClearAllForwardings=yes -o StrictHostKeyChecking=yes \
  -o UpdateHostKeys=no -o ConnectTimeout=8 a800 'bash -s' <<'A800'
set -euo pipefail
umask 077
p2_gpu=GPU-22d0e626-b6ec-a833-ffde-255fa42bee55
p2_model=/nas/luoyichen/llm_model/Qwen2.5-14B-Instruct
p2_run=/nas/luoyichen/vllm-deploy/tokenes-r-p2-14b-001
p2_python=/nas/luoyichen/miniconda3/envs/vllm061/bin/python
test -f "$p2_model/model.safetensors.index.json"
p2_listeners="$(ss -H -ltn '( sport = :8003 )')"
test -z "$p2_listeners"
p2_free="$(nvidia-smi -i "$p2_gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
test "$p2_free" -ge 55000
mkdir "$p2_run"
mkdir "$p2_run/cache" "$p2_run/cache/cuda"
nohup env CUDA_VISIBLE_DEVICES="$p2_gpu" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  XDG_CACHE_HOME="$p2_run/cache" CUDA_CACHE_PATH="$p2_run/cache/cuda" \
  "$p2_python" -m vllm.entrypoints.openai.api_server \
  --model "$p2_model" --served-model-name Qwen2.5-14B-Instruct \
  --host 127.0.0.1 --port 8003 --tensor-parallel-size 1 --dtype bfloat16 \
  --max-model-len 32768 --max-num-batched-tokens 32768 --max-num-seqs 4 \
  --gpu-memory-utilization 0.60 --swap-space 0 --enforce-eager --enable-prefix-caching \
  --disable-log-requests > "$p2_run/vllm.log" 2>&1 </dev/null &
printf '%s\n' "$!" > "$p2_run/vllm.pid"
A800
```

监控该实例日志和实际显存，服务就绪后使用独立 SSH 转发。本机 18001 对应 A800 loopback 8003。

```sh
p2_tunnel_dir="$(mktemp -d /tmp/tokenes-r-p2-tunnel.XXXXXX)"
ssh -fNT -M -S "$p2_tunnel_dir/control" -o BatchMode=yes -o ExitOnForwardFailure=yes \
  -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ConnectTimeout=8 \
  -L 127.0.0.1:18001:127.0.0.1:8003 a800
curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:18001/health
curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:18001/version
curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:18001/v1/models
```

P2 完成后用 `ssh -S "$p2_tunnel_dir/control" -O exit a800` 关闭本次转发。停止本次服务前，从专用 pid 文件读取 PID，核对其命令行和专用端口后向该 PID 发送 TERM。保留日志、副本和权重供审计。

## 4. 运行与验收

两个 Reader 就绪后，先用合成消息做 14B `/tokenize` 与本机 token ID 序列核对。参考 [README.md](README.md) 的 `g0_smoke`，设置 `G0_ES_URL=http://127.0.0.1:19220`、`G0_ES_INDEX_UUID=-haaVa3LTPuOLKELkUdPgQ`、`G0_14B_URL=http://127.0.0.1:18001/v1` 和两个实际 Reader release。

- 先以并发 1 和候选 `g0-en-v1-candidate` 执行，`temperature=0`、`top_p=1`、`max_tokens=256`。保存主运行命令、各端配置、日志和端到端 wall time。
- 对照 SQLite 尝试记录、`retrieval.jsonl` 和 `contexts.jsonl`，确认五个 qid 各一次检索，每题原序加三种互异排列。对照两端 JSONL 核实段落 IDs、原始排名和完整 messages 相同，每 Reader 恰有 20 个独立有效键。
- 检查每个请求 `len(prompt_token_ids) == input_tokens == engine_input_tokens`、输出 token、`finish_reason`、最终答案提取与失败原因。用原始输出末行和 gold 独立复算 Acc、EM、F1，复核逐题四次 Acc 和完整题翻转率分母。
- 同配置执行一次 `g0_smoke --resume`，比较恢复前后 SQLite 尝试计数和主观测键。选固定清单第一题的原序输入，每 Reader 复用已保存的 token IDs 和解码参数额外发一次请求。独立记录两次诊断，与主观测比较响应文本、答案、评分和 token，诊断计数单列。
- 各 Reader 分开报延迟、请求/秒、输出 token/秒以及实测失败。按真实速率估计后续耗时。并发 1 的结果建立基线，后续并发结合 GPU 和服务窗口验证。
