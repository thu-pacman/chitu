# 昇腾 950DT 上的极低延迟推理

本文档展示在昇腾 950DT 上实现的 DeepSeek-V4.1-Flash 极低推理延迟，并提供独立的镜像以供复现。我们正在积极地将其集成到赤兔推理引擎中。

## 快速上手

### 获取 Apptainer 镜像

下载镜像：

```sh
wget https://out-deliver.tos-cn-beijing.volces.com/infer950-20261211-156d0c111-cann9.2.2-aarch64.sif
```

校验哈希：

```sh
sha256sum infer950-20261211-156d0c111-cann9.2.2-aarch64.sif
```

哈希应为 `c6aba21b3170d5d39c06093eb60f53a0bd51ae02093ec4e287d6f5d131f7014d`。

### 依赖

我们在以下硬件和软件依赖环境中测试了该镜像：

| 依赖项 | 已测试配置 | 备注 |
| --- | --- | --- |
| CPU 架构和操作系统 | `aarch64` Linux（EulerOS、openEuler 或 Ubuntu） |  |
| NPU 硬件 | 8 个昇腾 950DT NPU，每个配备 96 GB HBM，可通过以下设备文件访问：`/dev/davinci0` 至 `/dev/davinci7`、`/dev/davinci_manager`、`/dev/hisi_hdc`、`/dev/hisi_soc_cache_mgmt`、`/dev/ubcore`、`/dev/uburma`、`/dev/ubagg`、`/dev/ummu`、`/dev/infiniband` |  |
| 昇腾驱动和固件 | 昇腾驱动 `25.1.rc3.2`（`ascendhal_version=7.35.23`），固件 `7.x` 至 `9.x`，与 CANN `9.2.2` 匹配。 | 位于 `/usr/local/Ascend/driver`。 |
| 通信库 | `liburma.so.0`、`liburma_common.so.0`、`urma`、`libummu.so.1`、`libnl-3.so.200`、`libnl-genl-3.so.200`、`libnl-route-3.so.200`、`libibverbs.so.1`、`libhrn5-rdmav34.so`、`libibv_extend.so`、`libibv_extend.so.4` | 在 EulerOS 和 openEuler 上位于 `/usr/lib64`，在 Ubuntu 上位于 `/usr/lib/aarch64-linux-gnu`。 |
| 昇腾配置文件 | `/etc/ascend_install.info`、`/etc/hdcBasic.cfg`、`/etc/hccn.conf`、`/etc/hccl_rootinfo.json`、`/etc/cloud/topo`、`/etc/libibverbs.d`、`/usr/lib64/libibverbs` |  |
| 容器运行时 | `apptainer`（已测试 `1.5.4`） |  |
| 模型检查点 | 本地 `DeepSeek-V4.1-Flash` 检查点目录 | 需要挂载到容器中。 |

以下命令可用于快速检查：

```bash
uname -m
apptainer --version
npu-smi info
head -n 5 /usr/local/Ascend/driver/version.info
ls /dev/davinci[0-7] /dev/davinci_manager /dev/hisi_hdc /dev/uburma
ls /usr/lib64/liburma.so.0 /usr/lib/aarch64-linux-gnu/liburma.so.0 2>/dev/null
```

镜像已包含 Ubuntu 24.04（`aarch64`）、`ascend-cann-toolkit 9.2.2`、`ascend-cann-950-ops 9.2.2` 和 `/opt/infer950/bin/serve`，因此宿主机无需安装 CANN SDK。

### 启动服务

将 `SIF` 设置为下载的 `.sif` 文件路径，将 `MODEL_DIR` 设置为宿主机上的 `DeepSeek-V4.1-Flash` 检查点目录，然后运行：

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

如果集群要求使用 Slurm，请将 `apptainer` 命令替换为以下内容：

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

如需将每个请求的请求体和性能指标日志写入 JSONL，请绑定一个可写的宿主机目录，并传入 `--request-log`。在 `"$SIF"` 前添加 `--bind "$(pwd)/results:/results"`，在 `"$SIF"` 后添加 `--request-log /results/requests.jsonl`。

### 访问服务

等待日志打印 `INFO HTTP server listening address=0.0.0.0:8000` 即启动完成，随后即可使用以下 HTTP 端点：

- `GET /health`。
- `GET /v1/models`。
- `POST /v1/chat/completions`：用于 OpenAI Chat Completions。
- `POST /v1/responses`：用于 OpenAI Responses。
- `POST /v1/messages`：用于 Anthropic Messages。

示例：

```bash
curl -sf http://127.0.0.1:8000/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{
                "model": "DeepSeek-V4.1-Flash",
                "messages": [{"role": "user", "content": "Say hello in one sentence."}],
                "max_tokens": 64
        }'
```

### 常用参数

以下参数可追加在 `"$SIF"` 之后：

| 参数 | 用途 |
| --- | --- |
| `--checkpoint <DIR>` | 容器内的模型检查点目录。必填。 |
| `--enable-mtp` | 启用基于多 token 预测（MTP）的投机解码。默认禁用。 |
| `--host <HOST>` | 绑定地址。默认为 `0.0.0.0`。 |
| `--port <PORT>` | TCP 监听端口。默认为 `8000`。 |
| `--model-name <NAME>` | 覆盖 `/v1/models` 返回的模型 ID。默认使用 `--checkpoint` 目录的名称。 |
| `--max-seq-len <N>` | 设置最大序列长度上限。默认使用检查点 `config.json` 中的 `max_position_embeddings`（`DeepSeek-V4.1-Flash` 为 `1048576`）。 |
| `--request-log <PATH>` | 在后台线程中将每个请求的载荷和指标写入 JSONL 文件。默认禁用。 |
| `--synthetic-acceptance-rate <RATE>` | 为吞吐量基准测试固定投机接受率，并忽略 EOS。需要同时指定 `--enable-mtp`。默认禁用。注意：此参数仅用于基准测试，会导致大模型输出错误内容。 |

您还可以运行 `apptainer run --cleanenv --contain "$SIF" --help` 查看完整的可用参数列表。

## 性能测试结果

我们使用以下单提示词请求（不组成 batch）测试，以体现低延迟：

| 提示词 | MTP 接受长度/预测长度 | Token/s |
| ------------------------------------------------------------ | ------------------- | ------------------- |
| 请完整背诵《滕王阁序》《出师表》《岳阳楼记》《兰亭集序》全文，每篇标明标题和作者。 | 4.25/5 (85%)     | 1321             |
| 请完整默写《长恨歌》《琵琶行》《将进酒》《蜀道难》全文，并每篇附一句话简介。 | 3.75/5 (75%)     | 1191             |
| 请用 Python 写出最经典的 10 个数据结构与算法模板（快速排序、归并排序、堆排序、二分查找、BFS、DFS、Dijkstra、并查集、前缀和、线段树），附带简明中文注释。 | 3.60/5 (72%)     | 1156             |
| 请用 Markdown 表格整理程序员最常用的 Linux 命令、Git 命令和 Docker 命令，每类 25 条，包含命令、作用和示例。 | 3.20/5 (64%)     | 1055             |

测试设置：

- 禁用思考（CoT）。
- 使用 `temperature=1.0` 和 `top_p=1.0` 进行采样。

## 故障排查

- 如果启动失败并提示缺少 `liburma.so.0` 或 `libascend_hal.so`，请检查宿主机上是否存在 `/usr/local/Ascend/driver` 和 `liburma.so.0`，以及它们是否已被包含进 `BINDS` 中。
- 如果客户端请求挂起或返回代理错误，请在客户端宿主机上将服务器 IP 地址添加到 `NO_PROXY` 和 `no_proxy`。
- 启动时打印 `Failed to open file(/var/log/hiudma3/udma_version)` 属于正常现象。请忽略该消息，并等待 `INFO HTTP server listening` 提示。
