# Extremely Low-Latency Inference on Ascend 950DT

This is a demonstration for minimal inference latency on Ascend 950DT for DeepSeek-V4.1-Flash, provided in a standalone image. You can reproduce our result following this document. We are actively working to integrate it into Chitu.

## Getting Started

### Get the Apptainer Image

Download the image:

```sh
wget https://out-deliver.tos-cn-beijing.volces.com/infer950-20261211-156d0c111-cann9.2.2-aarch64.sif
```

Verify the checksum:

```sh
sha256sum infer950-20261211-156d0c111-cann9.2.2-aarch64.sif
```

The checksum should match `c6aba21b3170d5d39c06093eb60f53a0bd51ae02093ec4e287d6f5d131f7014d`.

### Dependencies

We have tested the image against the following hardware and software dependencies:

| Dependency | Tested setup | Notes |
| --- | --- | --- |
| CPU architecture and OS | `aarch64` Linux (EulerOS, openEuler, or Ubuntu) |  |
| NPU hardware | 8 Ascend 950DT NPUs with 96 GB HBM each, accessible via the following device handles: `/dev/davinci0` to `/dev/davinci7`, `/dev/davinci_manager`, `/dev/hisi_hdc`, `/dev/hisi_soc_cache_mgmt`, `/dev/ubcore`, `/dev/uburma`, `/dev/ubagg`, `/dev/ummu`, `/dev/infiniband` |  |
| Ascend driver and firmware | Ascend Driver `25.1.rc3.2` (`ascendhal_version=7.35.23`), firmware `7.x` to `9.x`, matching CANN `9.2.2`. | Living in  `/usr/local/Ascend/driver`. |
| Communication libraries | `liburma.so.0`, `liburma_common.so.0`, `urma`, `libummu.so.1`, `libnl-3.so.200`, `libnl-genl-3.so.200`, `libnl-route-3.so.200`, `libibverbs.so.1`, `libhrn5-rdmav34.so`, `libibv_extend.so`, `libibv_extend.so.4` | Living in `/usr/lib64` on EulerOS and openEuler, or in `/usr/lib/aarch64-linux-gnu` on Ubuntu. |
| Ascend config files | `/etc/ascend_install.info`, `/etc/hdcBasic.cfg`, `/etc/hccn.conf`, `/etc/hccl_rootinfo.json`, `/etc/cloud/topo`, `/etc/libibverbs.d`, `/usr/lib64/libibverbs` |  |
| Container runtime | `apptainer` (`1.5.4` tested) |  |
| Model checkpoint | Local `DeepSeek-V4.1-Flash` checkpoint directory | To be mounted into the container. |

Quick commands to check:

```bash
uname -m
apptainer --version
npu-smi info
head -n 5 /usr/local/Ascend/driver/version.info
ls /dev/davinci[0-7] /dev/davinci_manager /dev/hisi_hdc /dev/uburma
ls /usr/lib64/liburma.so.0 /usr/lib/aarch64-linux-gnu/liburma.so.0 2>/dev/null
```

The image includes Ubuntu 24.04 (`aarch64`), `ascend-cann-toolkit 9.2.2`, `ascend-cann-950-ops 9.2.2`, and `/opt/infer950/bin/serve`, so CANN SDK on the host is not required.

### Start the Service

Set `SIF` to the downloaded `.sif` file and `MODEL_DIR` to your host `DeepSeek-V4.1-Flash` checkpoint directory, then run:

```bash
SIF="./infer950-20261211-156d0c111-cann9.2.2-aarch64.sif"
MODEL_DIR="/data/DeepSeek-V4.1-Flash"
HOST="0.0.0.0"
PORT="8000"

BINDS=()
for p in \
        /dev/davinci[0-9]* /dev/davinci_manager /dev/hisi_hdc /dev/hisi_soc_cache_mgmt \
        /dev/ubcore /dev/uburma /dev/ubagg /dev/ummu /dev/infiniband \
        /usr/local/Ascend/driver /usr/local/dcmi /usr/local/bin/npu-smi \
        /etc/ascend_install.info /etc/hdcBasic.cfg /etc/hccn.conf \
        /etc/hccl_rootinfo.json /etc/cloud/topo /etc/libibverbs.d /usr/lib64/libibverbs
do
        [ -e "$p" ] && BINDS+=(--bind "$p:$p")
done

for lib in \
        liburma.so.0 liburma_common.so.0 urma libummu.so.1 \
        libnl-3.so.200 libnl-genl-3.so.200 libnl-route-3.so.200 \
        libibverbs.so.1 libhrn5-rdmav34.so libibv_extend.so libibv_extend.so.4
do
        for d in /usr/lib64 /usr/lib/aarch64-linux-gnu; do
                if [ -e "$d/$lib" ]; then
                        BINDS+=(--bind "$d/$lib:/opt/host-libs/$lib")
                        break
                fi
        done
done

apptainer --quiet run --cleanenv --contain --pwd /tmp \
        "${BINDS[@]}" \
        --scratch /var/log/hiudma3 \
        --scratch /var/log/hiroce5 \
        --bind /tmp:/tmp \
        --bind "${MODEL_DIR}:/models/DeepSeek-V4.1-Flash:ro" \
        "$SIF" \
        --checkpoint /models/DeepSeek-V4.1-Flash \
        --enable-mtp \
        --host "$HOST" \
        --port "$PORT"
```

If your cluster uses Slurm, replace the `apptainer` line with the following:

```bash
srun -p a5 -N1 -n1 -c192 --gres=gpu:8 --mem=0 --exclusive --cpu-bind=none \
        apptainer --quiet run --cleanenv --contain --pwd /tmp \
        "${BINDS[@]}" \
        --scratch /var/log/hiudma3 \
        --scratch /var/log/hiroce5 \
        --bind /tmp:/tmp \
        --bind "${MODEL_DIR}:/models/DeepSeek-V4.1-Flash:ro" \
        "$SIF" \
        --checkpoint /models/DeepSeek-V4.1-Flash \
        --enable-mtp \
        --host "$HOST" \
        --port "$PORT"
```

To write per-request payloads and metrics as JSONL, bind a writable host directory and pass `--request-log`. Add `--bind "$(pwd)/results:/results"` before `"$SIF"`, and add `--request-log /results/requests.jsonl` after `"$SIF"`.

### Access the Service

Wait until the `INFO HTTP server listening address=0.0.0.0:8000` print for the startup, then the following HTTP endpoints are available:

- `GET /health`.
- `GET /v1/models`.
- `POST /v1/chat/completions` for OpenAI Chat Completions.
- `POST /v1/responses` for OpenAI Responses.
- `POST /v1/messages` for Anthropic Messages.

Example:

```bash
curl -sf http://127.0.0.1:8000/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{
                "model": "DeepSeek-V4.1-Flash",
                "messages": [{"role": "user", "content": "Say hello in one sentence."}],
                "max_tokens": 64
        }'
```

### Common Flags

The following flags can be appended after `"$SIF"`:

| Flag | Purpose |
| --- | --- |
| `--checkpoint <DIR>` | Model checkpoint directory inside the container. Required. |
| `--enable-mtp` | Enable multi-token prediction speculative decoding. Disabled by default. |
| `--host <HOST>` | Bind address. Defaults to `0.0.0.0`. |
| `--port <PORT>` | TCP listen port. Defaults to `8000`. |
| `--model-name <NAME>` | Override the model ID returned by `/v1/models`. Defaults to the `--checkpoint` directory name. |
| `--max-seq-len <N>` | Cap the maximum sequence length. Defaults to `max_position_embeddings` from the checkpoint `config.json` (`1048576` for `DeepSeek-V4.1-Flash`). |
| `--request-log <PATH>` | Write per-request payloads and metrics to a JSONL file on a background thread. Disabled by default. |
| `--synthetic-acceptance-rate <RATE>` | Fix the speculative acceptance rate for throughput benchmarks and ignore EOS. Requires `--enable-mtp`. Disabled by default. ATTENTION: this flag is only for benchmarking, and it will make the LLM output incorrect. |

You can also run `apptainer run --cleanenv --contain "$SIF" --help` to list a full list of available flags.

## Performance Result

We test the following single-prompt (no batching) request, to demonstrate the low latency:

| Prompt                                                       | MTP acceptance length / predicted length | Token/s |
| ------------------------------------------------------------ | ---------------------------------------- | ------- |
| 请完整背诵《滕王阁序》《出师表》《岳阳楼记》《兰亭集序》全文，每篇标明标题和作者。 | 4.25/5 (85%)                             | 1321    |
| 请完整默写《长恨歌》《琵琶行》《将进酒》《蜀道难》全文，并每篇附一句话简介。 | 3.75/5 (75%)                             | 1191    |
| 请用 Python 写出最经典的 10 个数据结构与算法模板（快速排序、归并排序、堆排序、二分查找、BFS、DFS、Dijkstra、并查集、前缀和、线段树），附带简明中文注释。 | 3.60/5 (72%)                             | 1156    |
| 请用 Markdown 表格整理程序员最常用的 Linux 命令、Git 命令和 Docker 命令，每类 25 条，包含命令、作用和示例。 | 3.20/5 (64%)                             | 1055    |

Test settings:

- Reasoning (CoT) is disabled.
- Sampling with `temperature=1.0` and `top_p=1.0`.

## Troubleshooting

- If startup fails with missing `liburma.so.0` or `libascend_hal.so`, check that `/usr/local/Ascend/driver` and `liburma.so.0` exist on the host and appear in `BINDS`.
- If client requests hang or return proxy errors, add the server IP address to `NO_PROXY` and `no_proxy` on the client host.
- It is normal when the startup prints `Failed to open file(/var/log/hiudma3/udma_version)`. Please ignore the message and wait for `INFO HTTP server listening`.
