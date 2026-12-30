# Developer Guide
## Installation
### Using chitu.run (recommended)

1. Install Docker that is compatible with your device.
2. Download a `chitu-<version>.run` file suitable for your platform from the Assets section in [Releases](https://github.com/thu-pacman/chitu/releases).
3. Assign the executable permission to it:
   ```
   chmod +x chitu-<version>.run
   ```
4. Run it:
   ```
   ./chitu-<version>.run <arguments>
   ```

Please refer to  [Chitu CLI Arguments](CLI.md) for arguments.

This executable will run Chitu with a Docker container internally.

### Explicitly Using Docker

#### NVIDIA GPU

```bash
docker run --pid=host --rm --gpus=all --privileged --shm-size=1g \
  -v <your_model_path>:<container_model_path> \
  <your_image_name> \
  <your_command>
```

#### Ascend NPU

```
docker run \
  --pid=host \
  --rm \
  --device /dev/davinci0 \
  --device /dev/davinci1 \
  --device /dev/davinci2 \
  --device /dev/davinci3 \
  --device /dev/davinci4 \
  --device /dev/davinci5 \
  --device /dev/davinci6 \
  --device /dev/davinci7 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v <your_model_path>:<container_model_path> \
  <your_image_name> \
  <your_command>
```

#### Muxi

```
docker run \
  --pid=host \
  --rm \
  --device=/dev/dri \
  --device=/dev/mxcd \
  --group-add video \
  --privileged=true \
  --security-opt seccomp=unconfined \
  --security-opt apparmor=unconfined \
  --shm-size=100gb \
  --ulimit memlock=-1 \
  -v <your_model_path>:<container_model_path> \
  <your_image_name> \
  <your_command>
```

#### Hygon

```
docker run -dit \
  --pid=host \
  -u root \
  --network=host \
  --privileged \
  --device=/dev/kfd \
  --device=/dev/dri \
  --ipc=host \
  --shm-size=100G \
  --group-add video \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --ulimit stack=-1:-1 \
  --ulimit memlock=-1:-1 \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v <your_model_path>:<container_model_path> \
  <your_image_name> \
  <your_command>
```

#### MooreThreads

```
docker run -dit \
  --network=host \
  --privileged \
  --shm-size=100G \
  --ulimit memlock=-1 \
  --env MTHREADS_VISIBLE_DEVICES=all \
  --pid=host \
  -v <your_model_path>:<container_model_path> \
  <your_image_name> \
  <your_command>
```

### Build from Source

#### 1. Get the code

```bash
# Don't forget --recursive to include third-party dependnecies.
git clone --recursive https://github.com/thu-pacman/chitu && cd chitu
```

Or, to keep the clone smaller, clone without submodules and then initialize
only the third-party submodules required by your platform:

```bash
# Clone without submodules; initialize only what your platform needs.
git clone https://github.com/thu-pacman/chitu && cd chitu && ./script/init_submodules.sh --platform nvidia
# Available platforms: nvidia | ascend | hygon | muxi | cpu | all
```

Submodules live under `third_party/<platform>/`, with shared dependencies under
`third_party/common/`. To also install the optional `cpu` dependency for a CUDA
build, run `./script/init_submodules.sh --platform nvidia,cpu`.

#### 2. Install ordinary build-time dependencies

```bash
pip install -r requirements-build.txt
```

If you include `deep_ep` in optional dependencies, please also run one of the followings:

For CUDA 12:

```bash
pip install -r requirements-build-deep_ep-cu12.txt
```

For CUDA 13:

```bash
pip install -r requirements-build-deep_ep-cu13.txt
```

#### 3. Install PyTorch

On NVIDIA platforms, you can install latest PyTorch:

```bash
# Option A: Install default PyTorch release
pip install -U torch
# Option B: Install PyTorch built with a specific CUDA version (change cu124 to the CUDA verson you want)
pip install -U torch --index-url https://download.pytorch.org/whl/cu124
```

On other platforms, please get a PyTorch release from the vender.

#### 4. Install chitu

Install [rustup](https://rustup.rs/) before running the `pip install` commands below. `setup.py` automatically calls `script/build_rust.sh` during packaging to build the `chitu_rs` extension and leaves `chitu_rs.abi3.so` in the repository root; you do not need to run a build command separately. The Rust version is pinned by `csrc/rust/rust-toolchain.toml`, and rustup uses the matching toolchain automatically. If `chitu_rs.abi3.so` has already been built separately, set `CHITU_RUST_PREBUILT=1` to skip the compilation and package the existing file.

**For NVIDIA platforms:**

```bash
# The value for TORCH_CUDA_ARCH_LIST can be viewed from `python -c "import torch; print(torch.cuda.get_device_capability())"`
TORCH_CUDA_ARCH_LIST=9.0 pip install --no-build-isolation . -c <(pip list --format freeze | grep -v "flash-mla" | grep -v "flash_mla")
```

Note:

- The constraints after `-c` enforces chitu to be compatible with all your installed packages, instead of upgrading non-compatible packages. This helps keeping the PyTorch installed in your system untouched. You can exclude some packages from the constraint list if you want to upgrade them.

**For Ascend platforms:**

```bash
CHITU_ASCEND_BUILD=1 pip install --no-build-isolation . -c <(pip list --format freeze)
```

Note:

- Dependent on CANN and `torch_npu>=2.5`.
- We suggest install our tested `torch_npu` version via the `whl` file in `third_party/ascend` directory.
- The constraints after `-c` enforces chitu to be compatible with all your installed packages, instead of upgrading non-compatible packages. This helps keeping the PyTorch installed in your system untouched. You can exclude some packages from the constraint list if you want to upgrade them.

**For Hygon platforms:**

```bash
CHITU_HYGON_BUILD=1 pip install --no-build-isolation . -c <(pip list --format freeze)
```

Note:

- The constraints after `-c` enforces chitu to be compatible with all your installed packages, instead of upgrading non-compatible packages. This helps keeping the PyTorch installed in your system untouched. You can exclude some packages from the constraint list if you want to upgrade them.

**For Muxi platforms:**

```bash
CHITU_MUXI_BUILD=1 pip install --no-build-isolation . -c <(pip list --format freeze)
```

Note:

- The constraints after `-c` enforces chitu to be compatible with all your installed packages, instead of upgrading non-compatible packages. This helps keeping the PyTorch installed in your system untouched. You can exclude some packages from the constraint list if you want to upgrade them.

**For Mooer platforms:**

```bash
CHITU_MOORE_BUILD=1 pip install --no-build-isolation . -c <(pip list --format freeze)
```

Note:

- The constraints after `-c` enforces chitu to be compatible with all your installed packages, instead of upgrading non-compatible packages. This helps keeping the PyTorch installed in your system untouched. You can exclude some packages from the constraint list if you want to upgrade them.

#### Options

Append `[optional-dependency-name]` after `.` for optional dependencies. Example:

```bash
TORCH_CUDA_ARCH_LIST=9.0 pip install --no-build-isolation ".[flash_mla]"
```

Currently supported optional dependencies are:
- `flash_attn`: Support `infer.attn_type=flash_attn`.
- `flashinfer`: Support `infer.attn_type=flash_infer`.
- `flash_mla`: Support `infer.attn_type=flash_mla`.
- `flash_linear_attention`: Support running Qwen3-Next series models and similar models with `flash_linear_attention`.
- `deep_gemm`: Support using DeepGEMM for fp8 inference.
- `deep_ep`: Support using DeepEP for MoE communication (requiring NVSHMEM installed on your system **before** installing chitu. NVSHMEM is included in `requirements-build-deep_ep-cu12.txt`).
- `cpu`: Support hybrid CPU+GPU inference.
- `muxi_layout_kernels`: Additional kernels for running on MetaX GPUs with `infer.op_impl=muxi_custom_kernel`, optimized for small batches.
- `scipy`: Optional dependency for FP8 indexer KV cache in DeepSeek-V3.2-Exp.
- `fast_hadamard_transform`: Optional dependency for FP8 indexer KV cache in DeepSeek-V3.2-Exp.
- `numa`: Support NUMA binding.

Append `-e` to `pip install` for editable install. Example:

```bash
TORCH_CUDA_ARCH_LIST=9.0 pip install --no-build-isolation -e .
```

Set `CHITU_WITH_CYTHON=1` to compile Python sources with Cython. Example:

```bash
TORCH_CUDA_ARCH_LIST=9.0 CHITU_WITH_CYTHON=1 pip install --no-build-isolation .
```

Note:
- You won't get the "editable" feature if you set both `-e` and `CHITU_WITH_CYTHON=1`. If you have accidentally done this and want to switch back, you will need to do `rm chitu/*.so`.

### Build for `.whl` Distribution

`script/build_for_dist.sh` packages through `setup.py`, which automatically calls `script/build_rust.sh` to build the Rust extension (rustup is required). If `chitu_rs.abi3.so` has already been prebuilt, set `CHITU_RUST_PREBUILT=1` to package it without rebuilding.

Run the following to build wheel files:

```bash
./script/build_for_dist.sh <whether-enable-cython>
```

Example:

```bash
./script/build_for_dist.sh true
```

This will create a `dist/` directory containing the wheel files. Copy them to your desired location and install them with `pip install <wheel_file>`. If you have to use custom dependencies (e.g. `torch`) of your platform, append `--no-deps` to the `pip install` command.

Optionally, you can also copy `test/` directories to your desired location to run them.

### Build for Docker Image Distribution

For better reproducibility, you can optionally build container images.

#### NVIDIA GPU

Build the image directly with the root `Dockerfile`:

```bash
docker build \
  --build-arg torch_cuda_arch_list='<your_arch_list>' \
  --build-arg is_at_least_blackwell='<true_or_false>' \
  --build-arg optional_deps='<comma_separated_optional_deps>' \
  --build-arg enable_cython='<true_or_false>' \
  --build-arg enable_test='<true_or_false>' \
  --build-arg pypi_mirror='<your_pypi_mirror>' \
  -t <your_image_name> \
  .
```

#### MetaX GPU

Build the image with `muxi.Dockerfile`:

```bash
docker buildx build -f muxi.Dockerfile \
  --build-arg optional_deps='<comma_separated_optional_deps>' \
  --build-arg chitu_setup_jobs='<chitu_setup_jobs>' \
  --build-arg enable_cython='<true_or_false>' \
  --build-arg enable_test='<true_or_false>' \
  --build-arg pypi_mirror='<your_pypi_mirror>' \
  --load \
  -t <your_image_name> \
  .
```

#### Ascend NPU

Build the image with `ascend.Dockerfile`, and pass the driver library directories with `--build-context`:

```bash
docker buildx build -f ascend.Dockerfile \
  --build-context ascend_driver=/usr/local/Ascend/driver/lib64 \
  --build-context ascend_dcmi=/usr/local/dcmi \
  --build-arg optional_deps='<comma_separated_optional_deps>' \
  --build-arg chitu_setup_jobs='<chitu_setup_jobs>' \
  --build-arg enable_cython='<true_or_false>' \
  --build-arg enable_test='<true_or_false>' \
  --build-arg pypi_mirror='<your_pypi_mirror>' \
  --load \
  -t <your_image_name> \
  .
```

#### Hygon DCU

Build the image with `hygon.Dockerfile`, and pass hyhal with `--build-context`:

```bash
docker buildx build -f hygon.Dockerfile \
  --build-context hyhal=/usr/local/hyhal \
  --build-arg optional_deps='<comma_separated_optional_deps>' \
  --build-arg chitu_setup_jobs='<chitu_setup_jobs>' \
  --build-arg enable_cython='<true_or_false>' \
  --build-arg enable_test='<true_or_false>' \
  --build-arg pypi_mirror='<your_pypi_mirror>' \
  --build-arg build_for_shca='<true_or_false>' \
  --load \
  -t <your_image_name> \
  .
```

### Build for Apptainer Image Distribution

You can convert a Docker image to an Apptainer image. Apptainer is a good choice for daemonless execution.

```bash
apptainer build <your_apptainer_image.sif> <your_docker_image>
```

### Build for chitu.run

Chitu.run is a self-contained executable distribution of Chitu.

Even with a Docker or Apptainer image, you still need some complex commands or scripts to launch them with proper hardware-related settings, and to launch them distributedly to multiple GPUs on multiple nodes. In order to tackle this problem, Chitu further supports building chitu.run, which can be run with a single command.

To build chitu.run, please first prepare a Docker image or an Apptainer image, and then run the following command:

From an Apptainer image (`.sif` file):

```bash
./boot/build.sh <your_apptainer_image.sif> -o chitu.run
```

From a Docker image (bundles the image inside):

```bash
./boot/build.sh <your_docker_image:tag> -o chitu.run
```

From a Docker image without bundling the image inside (a smaller bundle; users will pull the image from an online resource at run time):

```bash
./boot/build.sh <your_docker_image:tag> -o chitu.run --online
```

Options:

| Option | Description |
| :--- | :--- |
| `-o`, `--output-file <file>` | Path to the AppImage output file (required). |
| `--online` | Make a smaller bundle without the container image inside. Users will pull the image from an online resource. |
| `-h`, `--help` | Show the help message. |

The output is a self-contained AppImage executable, which can be run directly. All its arguments are defined in [Chitu CLI Arguments](CLI.md).

```bash
./chitu.run [arguments]...
```

## Running and Testing without Starting a Service

The following command run with settings in [Chitu CLI Arguments](CLI.md). Definitions of all runtime config fields of chitu can be checked in that document. You may override them with command line arguments (See [Hydra documents](https://hydra.cc/docs/advanced/override_grammar/basic/) for details). You may also override the entire config file with environment variable `CHITU_CONFIG_PATH=<path/to/config/directory>` and `CHITU_CONFIG_NAME=<your_config_file.yaml>`. The overriding config directory should contain all the config files directly or indirectly nested, including model config files. To change only some items and keep the other items at their default values, write the items into a config file and select the file with `--config-dir` and `--config-name`; see [Deploy with a Config File](#deploy-with-a-config-file). The commands in this section accept these two options as well.

### Example: Running DeepSeek-R1

> Note: Argument may not be optimal. Optimal arguments depend on applications and hardware.

```bash
torchrun --nproc_per_node 8 test/single_req_test.py \
    models=deepseek-r1 \
    models.ckpt_dir=/data/DeepSeek-R1 \
    infer.tp_size=8 \
    infer.pp_size=1 \
    infer.cache_type=paged \
    infer.attn_type=flash_mla \
    infer.mla_absorb=absorb-without-precomp \
    infer.max_batch_size=1 \
    infer.max_seq_len=512 \
    request.max_new_tokens=100
```

The log is stored in `outputs/`.

### Supported Models

```bash
python3 script/generate_supported_models_docs.py --print
```

See the full list in [Supported Models](SUPPORTED_MODELS.md).

### Quantization

Chitu treats quantization part of model definitions: A model defines its accuracy, while the inference shall never alter the accuracy on purpose.

Following this principle, the quantization configurations are nested in model configurations. All the models defined above have already fixed their quantizations. If you need to customize the quantization for a specific model, please add your new model configuration that inherits from the base model but overrides the quantization. For example:

```yaml
defaults:
  - GLM-5.3
  - kv_quant: main_fp8_indexer_fp8
  - _self_
```

Currently there are two types of quantization configuration can be inherited from, and you can inherits from one or both of them:
- `chitu/config/models/weight_act_quant/`: weight and activation quantization for fully-connected layers and MoE layers.
- `chitu/config/models/kv_quant/`: KV-cache quantization.

### Single GPU Inference

```bash
torchrun --nproc_per_node 8 test/single_req_test.py request.max_new_tokens=64 models=DeepSeek-R1 models.ckpt_dir=/data/DeepSeek-R1 infer.pp_size=1 infer.tp_size=8
```

### Parallelism

Chitu supports multiple parallelizing strategies.

For ordinary models, TP (Tensor Parallelism), PP (Pipeline Parallelism) and multi-instance deployment are supported, as shown in the following figure:

<img src="../assets/parallelism-non-moe.png" width="70%">

For MoE models, attention blocks and MoE blocks have be applied with different parallelisms:

- TP (Tensor Parallelism), DP (Data Parallelism) and PCP (Prefill Context Parallel) are supported for attention blocks. PCP splits prefill tokens across multiple ranks and is an alternative to TP (CP and TP are currently incompatible).
- ETP (Expert Tensor Parallelism), EP (Expert Parallelism) and (statically or dynamically) copying experts to slots are supported for MoE blocks. When PCP is enabled, the CP domain is mapped to the DP domain for MoE allgather dispatch during prefill.
- PP (Pipeline Parallelism) and multi-instance deployment are supported on top of parallelism for attention and MoE blocks.

This is shown in the following figure:

<img src="../assets/parallelism-moe.png" width="70%">

Chitu makes parallelism with higher communication demands use nearer devices:

- In case of ordinary models or attention blocks in MoE models, a TP group consists of nearest devices, than a DP group, and PP group consists of most far away devices. In terms of a distributed mesh, the mesh shape is PP * DP * TP. Please note that DP designed for parallelizing attention blocks in MoE models, so DP is in between PP and TP, instead of outer than PP. To scale a non-MoE model by copying weight, please utilize multi-instance deployment instead of DP described here.
- In case of MoE blocks in MoE models, a ETP group consists of nearest devices, than a EP group, and PP group consists of most far away devices. In terms of a distributed mesh, the mesh shape is PP * EP * ETP. A MoE block can also be scaled by copying its weight, which can be done via expert slots. Which is similar to DP, but with more flexibility.

TP, DP, ETP, EP, PCP and/or PP can be used by passing `tp_size`, `dp_size`, `etp_size`, `ep_size`, `pcp_size` and/or `pp_size` arguments. ETP size is `tp_size * dp_size // ep_size` by default if omitted.

For MoE models with shared experts, `infer.fuse_shared_experts` also determines how shared experts are partitioned. When `infer.fuse_shared_experts=True`, shared experts are treated as part of MoE blocks and partitioned by `infer.etp_size`, the same as routed experts. When `infer.fuse_shared_experts=False`, shared experts are treated as ordinary dense modules and partitioned by `infer.tp_size`.

Example arguments for TP:

```bash
torchrun --nproc_per_node 2 test/single_req_test.py models=<model-name> models.ckpt_dir=<path/to/checkpoint> request.max_new_tokens=64 infer.tp_size=2
```

Example arguments for PP:

```bash
torchrun --nproc_per_node 2 test/single_req_test.py models=<model-name> models.ckpt_dir=<path/to/checkpoint> request.max_new_tokens=64 infer.pp_size=2
```

Example arguments for hybrid TP+PP:

```bash
torchrun --nnodes 2 --nproc_per_node 8 test/single_req_test.py request.max_new_tokens=64 infer.pp_size=2 infer.tp_size=8 models=<model-name> models.ckpt_dir=<path/to/checkpoint>
```

Example of deploying 4 single-GPU instances using chitu.run (see [Build for chitu.run](#build-for-chiturun)):

```bash
./chitu.run boot.remote_launcher=srun boot.n_nodes=1 boot.n_gpus_per_node=4 models=<model-name> models.ckpt_dir=<path/to/checkpoint> multi_inst.n_insts=4
```

Please refer to [here](../../chitu/distributed/pd_disaggregation/README.md) for further multi-instance designs.

For PP, there are additional arguments for micro batching:

| Parameter                         | Default | Description                                                  |
| :-------------------------------- | :------ | :----------------------------------------------------------- |
| `pp_micro_batch_size_prefill`     | `auto`  | Takes effect only when `pp_size > 1` and `cache_type` is `paged`. Setting this to `max` means the maximum value of `prefill micro batch size` is limited to `max_reqs_per_dp / pp_size`, setting this to a number means it is limited to the number, setting this to `auto` to use `max` strategy. |
| `pp_micro_batch_size_decode`      | `auto`  | Takes effect only when `pp_size > 1` and `cache_type` is `paged`. Setting this to `max` means the maximum value of `decode micro batch size` is limited to `max_reqs_per_dp / pp_size`; setting this to a number limits it to that number; setting this to `auto` dynamically distributes current decode requests across PP groups, using `max` as the static upper bound. |

Usage Example

```
# Adjust micro batch size by configuring scheduler.pp_config

torchrun --nnodes 1 \
    --nproc_per_node 8 \
    --master_port=22525 \
    -m chitu \
    serve.port=21002 \
    infer.cache_type=paged \
    infer.pp_size=2 \
    infer.tp_size=4 \
    models=DeepSeek-R1 \
    models.ckpt_dir=/data/DeepSeek-R1 \
    infer.mla_absorb=absorb-without-precomp \
    infer.raise_lower_bit_float_to=bfloat16 \
    infer.max_batch_size=1 \
    scheduler.pp_config.pp_micro_batch_size_prefill=8 \
    scheduler.pp_config.pp_micro_batch_size_decode=auto \
    infer.max_seq_len=4096 \
    infer.use_cuda_graph=True
```

#### Decode Context Parallelism

`infer.dcp_size=1` disables Decode Context Parallelism (DCP). To shard
historical KV pages across Decode ranks, set `infer.dcp_size` equal to
`infer.tp_size`; DCP currently reuses the TP group. Enabling DCP requires
`infer.cache_type=paged` and a GLM-5.2 model, and either
`multi_inst.role=decode` (PD disaggregation) or
`multi_inst.role=prefill_and_decode` (mixed instance). In a disaggregated
deployment, keep `infer.dcp_size=1` on Prefill instances and set it to the TP
size on Decode instances. Prefill instances can continue to use PP with DCP
disabled. With Decode PP enabled, each stage shards only its own layers' KV
across its TP/DCP group; DCP collectives stay within that stage.

In a mixed instance, prefill also uses DCP; this mode is intended for
debugging only. Pure Prefill instances still require `infer.dcp_size=1`.

`PagedKVCache` reserves one physical `S`-token page per rank for each logical
`S * DCP`-token group. All ranks share the block IDs. Sequence page `p` belongs
to rank `p % DCP` in group `p // DCP`. The append kernel maps token positions
to local physical pages and masks non-owner writes. Ordinary and DCP writes
use the same append interface and kernel. P-to-D transfers
only each Decode rank's prompt pages. Decode prefix caching shares only complete,
ready logical groups.

The Decode attention path uses the following operations:

1. Score owner-local indexer KV and select local top-k candidates.
2. AllGather candidate scores and token IDs, then select the global top-k.
3. Convert global token IDs to compact owner-local physical FlashMLA indices.
4. AllGather Q head shards so every KV owner computes all query heads.
5. Exchange partial outputs and LSE by head with AllToAll, then combine them
   using LSE weights.

Classic Decode and request-major MTP query rows use the same path. The formal
BF16 path uses Hygon h64 FlashMLA with combined `kv_lora_k_pe[...,576]` records;
selected latent KV is neither copied between ranks nor communicated. Local
top-k reuses the backend selector. Global top-k compares unique 64-bit keys:
larger scores win, and equal scores prefer smaller global token IDs. All KV
owners therefore select the same token set without an additional broadcast.

### Multi-Node Parallelism with Slurm

You can use the following script:

```bash
./script/srun_multi_node.sh <num_nodes> <num_gpus_per_node> [[additional srun args]... --] [your command after torchrun]...
```

Example 1 (with default srun arguments):

```bash
./script/srun_multi_node.sh 2 8 test/single_req_test.py models=Qwen3-235B-A22B models.ckpt_dir=/path/to/Qwen3-235B-A22B infer.dp_size=4 infer.tp_size=4 infer.ep_size=16
```

Example 2 (interactive with node 0):

```bash
./script/srun_multi_node.sh 2 8 --pty -- test/single_req_test.py models=Qwen3-235B-A22B models.ckpt_dir=/path/to/Qwen3-235B-A22B infer.dp_size=4 infer.tp_size=4 infer.ep_size=16
```

### Multi-Node Parallelism with Slurm and Docker/Apptainer

#### Use chitu.run (Recommended)

After building chitu.run (see [Build for chitu.run](#build-for-chiturun)), you can launch it across multiple nodes with a single command. The executable bundles the container image (Docker or Apptainer) and uses `srun` to dispatch the job to all nodes.

All arguments are defined in [Chitu CLI Arguments](CLI.md). The most relevant options for multi-node launching are under the `boot` section:

| Parameter | Default | Description |
| :--- | :------ | :--- |
| `boot.n_nodes` | `1` | Number of nodes (servers) to use. |
| `boot.n_gpus_per_node` | `1` | Number of GPUs per node to use. |
| `boot.platform` | `"auto"` | Container hardware platform. Explicit values bypass automatic SMI detection. |
| `boot.target` | `["-m", "chitu"]` | Target chitu program or script to run inside the container. |
| `boot.remote_launcher` | `"local"` | How to run on multiple nodes. Set to `srun` to use Slurm. |
| `boot.interactive_node_0` | `"auto"` | Make the first node interactive. `"auto"` decides automatically. |
| `boot.extra_srun_args` | `[]` | Additional arguments passed to `srun`. |
| `boot.extra_apptainer_args` | `[]` | Additional arguments passed to `apptainer run` (e.g. bind mounts). |
| `boot.extra_docker_args` | `[]` | Additional arguments passed to `docker run` (e.g. volume mounts). |

**Example 1 (local Apptainer, single node):**

```bash
./chitu.run boot.n_gpus_per_node=8 \
    "boot.target=[test/single_req_test.py]" \
    "boot.extra_apptainer_args=[-B,/path/to/models:/path/to/models]" \
    models=Qwen3-235B-A22B \
    models.ckpt_dir=/path/to/Qwen3-235B-A22B \
    infer.dp_size=4 infer.tp_size=4 infer.ep_size=16
```

**Example 2 (srun + Apptainer, multi-node):**

```bash
./chitu.run boot.n_nodes=2 boot.n_gpus_per_node=8 \
    boot.remote_launcher=srun \
    "boot.target=[test/single_req_test.py]" \
    "boot.extra_apptainer_args=[-B,/path/to/models:/path/to/models]" \
    models=Qwen3-235B-A22B \
    models.ckpt_dir=/path/to/Qwen3-235B-A22B \
    infer.dp_size=4 infer.tp_size=4 infer.ep_size=16
```

**Example 3 (srun + Docker, interactive with node 0):**

```bash
./chitu.run boot.n_nodes=2 boot.n_gpus_per_node=8 \
    boot.remote_launcher=srun \
    "boot.target=[test/single_req_test.py]" \
    "boot.interactive_node_0=True" \
    "boot.extra_docker_args=[-v,/path/to/models:/path/to/models]" \
    models=Qwen3-235B-A22B \
    models.ckpt_dir=/path/to/Qwen3-235B-A22B \
    infer.dp_size=4 infer.tp_size=4 infer.ep_size=16
```

**Example 4 (mount chitu code into the container):**

```bash
./chitu.run boot.n_nodes=2 boot.n_gpus_per_node=8 \
    boot.remote_launcher=srun \
    boot.source_path=. \
    "boot.target=[test/single_req_test.py]" \
    "boot.extra_apptainer_args=[-B,/path/to/models:/path/to/models]" \
    models=Qwen3-235B-A22B \
    models.ckpt_dir=/path/to/Qwen3-235B-A22B \
    infer.dp_size=4 infer.tp_size=4 infer.ep_size=16
```

> Note: Whether Docker or Apptainer is used at run time depends on how the executable was built (see [Build for chitu.run](#build-for-chiturun)). If a Docker image was bundled, `docker run` is used; otherwise `apptainer run` is used.

#### Directly Invoke Slurm and Docker/Apptainer

You can use the following script for Docker:

```bash
./script/srun_docker_run_multi_node.sh <num_nodes> <num_gpus_per_node> [[additional srun args]... --] [extra docker args]... <docker_image> torchrun [your command after torchrun]...
```

Or this script for Apptainer:

```bash
./script/srun_apptainer_run_multi_node.sh <num_nodes> <num_gpus_per_node> [[additional srun args]... --] [extra apptainer args]... <sif_file> torchrun [your command after torchrun]...
```

**Example 1 (with default arguments):**

Docker:

```bash
./script/srun_docker_run_multi_node.sh 2 8 --rm -v /path/to/models:/path/to/models your_image:your_version torchrun test/single_req_test.py models=Qwen3-235B-A22B models.ckpt_dir=/path/to/Qwen3-235B-A22B infer.dp_size=4 infer.tp_size=4 infer.ep_size=16
```

Apptainer:

```bash
./script/srun_apptainer_run_multi_node.sh 2 8 -B /path/to/models:/path/to/models /path/to/image.sif torchrun test/single_req_test.py models=Qwen3-235B-A22B models.ckpt_dir=/path/to/Qwen3-235B-A22B infer.dp_size=4 infer.tp_size=4 infer.ep_size=16
```

**Example 2 (interactive with node 0):**

Docker:

```bash
./script/srun_docker_run_multi_node.sh 2 8 --pty -- -it --rm -v /path/to/models:/path/to/models your_image:your_version torchrun test/single_req_test.py models=Qwen3-235B-A22B models.ckpt_dir=/path/to/Qwen3-235B-A22B infer.dp_size=4 infer.tp_size=4 infer.ep_size=16
```

Apptainer:

```bash
./script/srun_apptainer_run_multi_node.sh 2 8 --pty -- -B /path/to/models:/path/to/models /path/to/image.sif torchrun test/single_req_test.py models=Qwen3-235B-A22B models.ckpt_dir=/path/to/Qwen3-235B-A22B infer.dp_size=4 infer.tp_size=4 infer.ep_size=16
```

**Example 3 (mount chitu code to the container):**

Docker:

```bash
./script/srun_docker_run_multi_node.sh 2 8 --rm -v .:/workspace/chitu -v /path/to/models:/path/to/models -e PYTHONPATH=/workspace/chitu your_image:your_version torchrun test/single_req_test.py models=Qwen3-235B-A22B models.ckpt_dir=/path/to/Qwen3-235B-A22B infer.dp_size=4 infer.tp_size=4 infer.ep_size=16
```

Apptainer:


```bash
./script/srun_apptainer_run_multi_node.sh 2 8 -B .:/workspace/chitu -B /path/to/models:/path/to/models --env PYTHONPATH=/workspace/chitu /path/to/image.sif torchrun test/single_req_test.py models=Qwen3-235B-A22B models.ckpt_dir=/path/to/Qwen3-235B-A22B infer.dp_size=4 infer.tp_size=4 infer.ep_size=16
```

### Multi-Node Parallelism with Direct SSH Connection and Docker/Apptainer

Please first make sure you can connect to each host via SSH without a password.

#### Use chitu.run (Recommended)

This is similar to the [Slurm usage](#use-chiturun-recommended) above, except that you set `boot.remote_launcher=ssh` instead of `srun`, and provide the list of hosts via `boot.ssh_node_list` instead of relying on Slurm to allocate nodes. All other options remain the same.

Example:

```bash
./chitu.run boot.n_nodes=2 \
    "boot.ssh_node_list=[host1,host2]" \
    boot.n_gpus_per_node=8 \
    boot.remote_launcher=ssh \
    "boot.target=[test/single_req_test.py]" \
    "boot.extra_apptainer_args=[-B,/path/to/models:/path/to/models]" \
    models=Qwen3-235B-A22B \
    models.ckpt_dir=/path/to/Qwen3-235B-A22B \
    infer.dp_size=4 infer.tp_size=4 infer.ep_size=16
```

#### Directly Invoke SSH and Docker

Please start a docker container (not just preparing a image) on each node with the same container name. Then you can use the following script:

```bash
./script/ssh_docker_exec_multi_node.sh <docker-container-name> <pwd-in-container> <comma-separated-hosts> <num_gpus_per_node> [your command after torchrun]...
```

Example:

```bash
./script/ssh_docker_exec_multi_node.sh my_container /workspace "host1,host2" 2 test/single_req_test.py models=<model-name> models.ckpt_dir=<path/to/checkpoint> request.max_new_tokens=64 infer.cache_type=paged infer.tp_size=2
```

Apptainer is not supported in this direct script.

### Multi-Node Parallelism with Direct SSH Connection and host-installed Chitu

Please first make sure you can connect to each host via SSH without a password. Then you can use the following script:

```bash
./script/ssh_multi_node.sh <comma-separated-hosts> <num_gpus_per_node> [your command after torchrun]...
```

Example:

```bash
./script/ssh_multi_node.sh "host1,host2" 2 test/single_req_test.py models=<model-name> models.ckpt_dir=<path/to/checkpoint> request.max_new_tokens=64 infer.cache_type=paged infer.tp_size=2
```

### Fixing Input and Output Lengths for Performance Testing

You can set the input and output lengths, with the following command:

```bash
torchrun --nproc_per_node 1 test/single_req_test.py \
    models=<model-name> \
    models.ckpt_dir=<path/to/checkpoint> \
    request.prompt_tokens_len=128 \
    request.max_new_tokens=64 \
    infer.max_seq_len=192 \
    infer.max_batch_size=8
```

### Preprocess a model's state dict with a given config and save it to a new checkpoint, and skip preprocessing in the future

`script/preprocess_and_save.py` can be used for:
- Quantize from a full model and save it to a new checkpoint.
- Partition a model for TP or PP and save it to a new checkpoint.
- Merge Q/K/V or gate/up matrices and save it to a new checkpoint.

Usage:

First, run this script to preprocess and save the model:

```bash
CHITU_PREPROCESS_AND_SAVE_DIR=<target_directory> torchrun <torchrun_arguments> script/preprocess_and_save.py [your_additional_overrides_to_config]
```

Next, override the model path in your normal run:

```bash
<your normal command> models.ckpt_dir=<target_directory> models.tokenizer_path=<target_directory> skip_preprocess=True
```

Example usage for TP partitioning:

```bash
CHITU_PREPROCESS_AND_SAVE_DIR=<target_directory> torchrun <torchrun_arguments> script/preprocess_and_save.py models=<model-name> models.ckpt_dir=<path/to/checkpoint> infer.tp_size=2
torchrun <torchrun_arguments> test/single_req_test.py infer.tp_size=2 models.ckpt_dir=<target_directory> models.tokenizer_path=<target_directory> skip_preprocess=True
```

### CPU+GPU Hybrid Deployment

Chitu supports CPU and GPU heterogeneous hybrid deployment, which can be flexibly configured according to actual hardware resources and performance requirements. The following is a simple example:

First pull the latest code and install it, taking the H20 machine as an example

```bash
TORCH_CUDA_ARCH_LIST=9.0 CHITU_SETUP_JOBS=4 MAX_JOBS=4 pip install --no-build-isolation ".[cpu,flash_mla]"
```

Then refer to the startup script below. The layers whose MoE parts run on the CPU are selected by the model's `backend_config` (see `chitu/config/models/backend_config/`); `DeepSeek-R1-Q4_K_M` uses `cpu-mlp` by default.

```bash
torchrun --nproc_per_node 1 \ 
--master_port=22525 \ 
test/single_req_test.py \ 
models=DeepSeek-R1-Q4_K_M \ 
models.ckpt_dir=<path/to/your/model> \
models.tokenizer_path=<path/to/your/tokenizer> \
infer.use_cuda_graph=True \ 
quant=gguf \ 
infer.tp_size=1 \ 
infer.pp_size=1 \ 
infer.cache_type=paged \ 
infer.attn_type=flash_mla \ 
infer.mla_absorb=absorb-without-precomp \ 
infer.max_batch_size=1 \
infer.max_seq_len=256 \ 
request.max_new_tokens=100
```
## Start a Service

```bash
# Additional startup configuration for Ascend NPU
# 1. Set the inference attention type to npu
#   infer.attn_type=npu
# 2. Configure environment variables for performance tuning
#   export TASK_QUEUE_ENABLE=2        # Offload some operator adaptation tasks to the secondary pipeline to balance load and reduce dequeue wake-up latency
#   export CPU_AFFINITY_CONF=2        # Bind tasks to CPUs within the same NUMA node to avoid cross-NUMA memory access and lower scheduling overhead
#   export HCCL_OP_EXPANSION_MODE=AIV # Leverage the device’s AI Vector Core units to accelerate AllReduce operations

# Start service at localhost:21002
export WORLD_SIZE=8
torchrun --nnodes 1 \
    --nproc_per_node 8 \
    --master_port=22525 \
    -m chitu \
    serve.port=21002 \
    infer.cache_type=paged \
    infer.pp_size=1 \
    infer.tp_size=8 \
    models=DeepSeek-R1 \
    models.ckpt_dir=/data/DeepSeek-R1 \
    infer.attn_type=flash_infer \
    infer.mla_absorb=absorb-without-precomp \
    infer.raise_lower_bit_float_to=bfloat16 \
    infer.max_batch_size=1 \
    infer.max_seq_len=4096 \
    infer.use_cuda_graph=True
```

### Deploy with a Config File

Instead of passing every setting on the command line, you can write the settings of a deployment into one YAML file and tell Chitu to use that file. The file only needs to contain the items you want to change. All other items keep the values from the default config files installed with Chitu (`chitu/config`, described in [Chitu CLI Arguments](CLI.md)).

The following file contains the same settings as the command line example above:

```yaml
# /etc/chitu/prod.yaml
defaults:
  # Include the default config of Chitu. Items not written in this file take their values from it.
  - serve_config
  # Select the model, in the same way as `models=DeepSeek-R1` on the command line.
  - override models: DeepSeek-R1
  # Keep this as the last item of `defaults`, so that the items written below override the items above.
  - _self_

# Items to override, organized in the same structure as the command line arguments.
models:
  ckpt_dir: /data/DeepSeek-R1
infer:
  cache_type: paged
  pp_size: 1
  tp_size: 8
  attn_type: flash_infer
  mla_absorb: absorb-without-precomp
  raise_lower_bit_float_to: bfloat16
  max_batch_size: 1
  max_seq_len: 4096
  use_cuda_graph: True
serve:
  port: 21002
```

Start the service with the directory of the file and the file name:

```bash
# Start service at localhost:21002
export WORLD_SIZE=8
torchrun --nnodes 1 \
    --nproc_per_node 8 \
    --master_port=22525 \
    -m chitu \
    --config-dir=/etc/chitu \
    --config-name=prod
```

`--config-dir` and `--config-name` are command line options of [Hydra](https://hydra.cc/docs/intro/), the configuration library used by Chitu. `--config-dir` adds a directory to the directories where config files are searched, and `--config-name` selects the config file to start with. The test scripts and benchmarks in [Running and Testing without Starting a Service](#running-and-testing-without-starting-a-service) accept `--config-dir` and `--config-name` as well.

Command line arguments and config files serve different purposes. Use command line arguments to try out settings, for example while debugging or benchmarking. Use a config file when the same settings should be applied every time a service starts, for example for a production service. The two can be used in one command[^chitu-run-argument-order], and command line arguments override the items in the file. To print the final config without starting the service, append `--cfg job`.

[^chitu-run-argument-order]: With chitu.run, `--config-dir` and `--config-name` are supported only after all `key=value` arguments.

Please follow these rules when writing the file:

- The `defaults` list is required. Without `- serve_config`, none of the default items exist and Chitu fails to start.
- The names of the files in your config directory must differ from the names of the default config files. Chitu searches `chitu/config` before the directory given by `--config-dir`, so a file with the same name as a default one (e.g. `serve_config.yaml` or `models/Qwen2-7B-Instruct.yaml`) is ignored in favor of the default one. To customize a default file, copy it into your config directory under a new name (e.g. `models/my-qwen.yaml`) and select the new name with `- override models: my-qwen`.

When deploying with chitu.run, the service runs inside a container, so the config directory must be mounted into the container at the same path, and `--config-dir` must be an absolute path. The mount is passed to the container runtime through `boot.extra_apptainer_args` or `boot.extra_docker_args`.

For Apptainer:

```bash
./chitu.run boot.n_gpus_per_node=8 \
    "boot.extra_apptainer_args=[-B,/etc/chitu:/etc/chitu]" \
    --config-dir=/etc/chitu \
    --config-name=prod
```

For Docker:

```bash
./chitu.run boot.n_gpus_per_node=8 \
    "boot.extra_docker_args=[-v,/etc/chitu:/etc/chitu]" \
    --config-dir=/etc/chitu \
    --config-name=prod
```

> Note: The environment variables `CHITU_CONFIG_PATH` and `CHITU_CONFIG_NAME` work differently: they replace the default config directory entirely, so the directory must contain all the config files, including the model config files. Use `--config-dir` and `--config-name` when you only want to change some items.

### API Parameters

Test the service via OpenAI-compatible API:

```bash
curl localhost:21002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "system",
        "content": "You are a helpful assistant."
      },
      {
        "role": "user",
        "content": "What is machine learning?"
      }
    ]
  }'
```

Test the service via OpenAI text-completions API (`/v1/completions`, raw prompt, no chat template):

```bash
curl -s localhost:21002/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Kimi-K2.5",
    "prompt": "What is machine learning?",
    "max_tokens": 32,
    "temperature": 0
  }'
```

Test the service via OpenAI Responses API:

```bash
curl localhost:21002/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-R1",
    "instructions": "You are a helpful assistant.",
    "input": [
      {
        "role": "user",
        "content": [
          {"type": "input_text", "text": "Summarize this image input."},
          {"type": "input_image", "image_url": "https://example.com/cat.png"}
        ]
      }
    ]
  }'
```

Note: `input_image` / `input_file` blocks are currently accepted for compatibility and converted to text placeholders. Chitu does not perform real multimodal inference on `/v1/responses` yet.

Test the service via Anthropic-compatible API:

```bash
curl localhost:21002/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: example_key" \
  -d '{
    "model": "DeepSeek-R1",
    "max_completion_tokens": 128,
    "messages": [
      {
        "role": "user",
        "content": "What is machine learning?"
      }
    ]
  }'
```

Gracefully terminate the engine and API server (requires `{"confirm": true}` to prevent accidental shutdown). The endpoint returns HTTP 202 immediately and drains in-flight requests in the background. New inference requests are rejected once termination starts. Set `drain_timeout_s` to bound the drain wait; omit it to wait indefinitely, or use `0` to terminate in-flight requests immediately.

```bash
curl localhost:21002/terminate_engine \
  -X POST \
  -H "Content-Type: application/json" \
  -d '{"confirm": true, "drain_timeout_s": 60}'
```

If a client disconnects before its response is finished (for both streaming and
non-streaming requests), the HTTP layer notices the closed connection and tells
the engine to stop working on that request: the task is dropped, its KV cache
blocks are released, and no more tokens are generated for it. This applies to
standalone (single-instance) deployments as well as to multi-instance
deployments, including PD disaggregation, where both the Prefill and the Decode
instance are stopped. The closed connection is observed event-driven: the abort is
folded into the ASGI server's own connection-closed handling (uvicorn marks the
request's connection as disconnected when the socket closes), which runs once per
connection - an inference request carries no per-message watcher, and its response
stream costs nothing extra. An abandoned request is therefore stopped as soon as
the socket closes, without polling. This rests on uvicorn's HTTP protocols; if they
cannot be hooked, startup logs an error and abandoned requests are not stopped
early. CI covers all three deployments: `test/client_interrupt_test.py` checks
a single-instance engine, `test/client_interrupt_dp_test.py` a DP (non-PD)
multi-instance deployment, and `test/client_interrupt_pd_test.py` a PD
deployment - the last two through `boot.on_ready`, reading the instances' load
back from `/dp/debug`. Every case drives all the endpoints below in both the
streaming and the non-streaming shape: the OpenAI chat and text completions
APIs, the OpenAI Responses API, and the Anthropic messages and completions
APIs. The PD case additionally interrupts a request before its first token,
while its KV blocks are being transferred (the instances report how many
transfers they have on the wire, `kv_send_inflight`, next to their load in
`/dp/debug`), and while it still waits in the Router for a Prefill/Decode pair.

For OpenAI-compatible, OpenAI Responses, and Anthropic-compatible API parameters, see [API Parameters](./API_PARAMETERS.md). To adapt tool calling for a new model, see the [Tool Calling Adaptation Guide](./TOOL_CALL_ADAPTATION.md).

### Grafana Dashboard

Chitu includes a built-in Grafana dashboard that can be auto-started alongside the inference service, providing real-time visualization of performance metrics (throughput, GPU memory usage, KV cache utilization, etc.).

To enable Grafana, add the following arguments when starting a service:

| Parameter | Default | Description |
| :--- | :------ | :--- |
| `metrics.grafana_enabled` | `false` | Whether to auto-start a Grafana server on Rank 0 |
| `metrics.grafana_host` | `localhost` | Grafana server bind address. Set to `0.0.0.0` for external access |
| `metrics.grafana_port` | `9095` | Grafana HTTP port |

Once started, access the pre-configured dashboard at `http://<host>:<port>` in your browser.

> Note: Grafana is only started on the Rank 0 process. When deploying with Docker, map the Grafana port to the host (e.g. `-p 9095:9095`).

Example:

```bash
torchrun --nnodes 1 \
    --nproc_per_node 8 \
    --master_port=22525 \
    -m chitu \
    models=DeepSeek-R1 \
    models.ckpt_dir=/data/DeepSeek-R1 \
    infer.tp_size=8 \
    infer.cache_type=paged \
    infer.attn_type=flash_mla \
    infer.mla_absorb=absorb-without-precomp \
    infer.max_batch_size=8 \
    infer.max_seq_len=4096 \
    metrics.grafana_enabled=true \
    metrics.grafana_host=0.0.0.0 \
    metrics.grafana_port=9095
```

## Performance Benchmarking

The framework provides a comprehensive benchmarking tool to measure inference performance, including latency, throughput, and TPS (Tokens Per Second).

First start the service like above, then you can use the following command to benchmark the service. **Please note that `http://` can NOT be omitted.**

```bash
python benchmarks/benchmark_serving.py \
    --model "deepseek-r1" \
    --max-concurrency 1 \
    --num-requests 10 \
    --input-len 128 \
    --output-len 1024 \
    --warmup-requests 3 \
    --request-rate inf \
    --base-url http://localhost:21002
```

`--request-rate` controls request arrival and `--max-concurrency` limits the number of in-flight requests. For a saturated fixed-concurrency serving benchmark, set `--request-rate inf` with a finite `--max-concurrency`; each completed request is immediately replaced until that iteration's `--num-requests` is exhausted.

`--iterations` repeats the complete warmup → benchmark → result flow and emits one result per iteration. To reproduce three rounds that each submit eight concurrent requests and wait for the round to finish, use `--max-concurrency 8 --num-requests 8 --iterations 3 --request-rate inf`.

The benchmark follows the following assumption, and you should keep them consistent when comparing between frameworks or platforms:

- The output length of each request is fixed to the value you set, even if the answer has ended, which means EOS (end of sequence) is ignored.
- Default sampling parameters are used. See `class UserRequest` in `chitu/task.py` for default values.
- There is no caching between requests.

Note that the benchmarking script uses a lot of file handles when `--max-concurrency` is large, which may be over the limit by `ulimit`. **It is recommended to raise to limit before benchmarking, for example by `ulimit -n 65536`.**

## Performance Profiling

See [Profiling](PROFILING.md).

## Unit Tests

Some unit tests may be used for diagnosing potential issues:

**Single-GPU tests:**

```bash
pytest [pytest arguments...] ./test/pytest
```

Feel free to add any other [PyTest](https://docs.pytest.org/) arguments to control printing, filter cases, etc.

Many of the test cases also support benchmarking. Please append `-s` to `pytest` to show the result. By default the timing round is only 1, please also adjust it by appending `--warmup-round=<rounds> --timing-round=<rounds>` for accurate results.

Example:

``` bash
pytest --warmup-round=5 --timing-round=20 -s ./test/pytest
```

**Multi-GPU tests:**

```bash
torchrun [torchrun arguments...] --no-python ./run_pytest_with_pretty_print.sh [pytest arguments...] ./test/dist_pytest
```

It will perform tests that use GPUs no more than the GPUs you provide via the `torchrun` arguments.

Since errors in distributed programs often make communications hang, it is common that other tests cannot run after any previous test fails. It is recommended to make `pytest` exit on the first error by setting `-x` as a PyTest argument.

Example:

```bash
torchrun --nproc_per_node 8 --no-python ./test/dist_pytest/run_pytest_with_pretty_print.sh -x ./test/dist_pytest
```

## Environment Variables

Install time:

| Name                       | Possible Values              | Description                                            |
| -------------------------- | ---------------------------- | ------------------------------------------------------ |
| `CHITU_WITH_CYTHON`        | `0`, `1`                     | Compile Python sources with Cython.                    |
| `CHITU_ASCEND_BUILD`       | `0`, `1`                     | Build for Ascend.                                      |
| `CHITU_HYGON_BUILD`        | `0`, `1`                     | Build for Hygon.                                       |
| `CHITU_HYGON_BUILD_FOR_SHCA` | `0`, `1`                   | When `CHITU_HYGON_BUILD=1`, build is for SHCA NIC      |
| `CHITU_MUXI_BUILD`         | `0`, `1`                     | Build for Muxi (MetaX).                                |
| `CHITU_MOORE_BUILD`        | `0`, `1`                     | Build for MooreThreads.                                |
| `CHITU_SETUP_JOBS`         | Integer                      | Number of processes for compiling.                     |

Runtime:

| Name                            | Possible Values              | Description                                            |
| ------------------------------- | ---------------------------- | ------------------------------------------------------ |
| `CHITU_LOG_STACK_TRACE`         | `0`, `1`                     | Log stack trace after each log message.                |
| `CHITU_DEBUG`                   | `0`, `1`                     | Debug mode. Currently this flag enables some timers.   |
| `CHITU_CONFIG_PATH`             | Path to a directory          | Replace the config directory bundled with Chitu.       |
| `CHITU_CONFIG_NAME`             | Config file name w/o .yml    | Replace the entry config file bundled with Chitu.      |
| `CHITU_PREPROCESS_AND_SAVE_DIR` | Path to a directory          | Output directory for `script/preprocess_and_save.py`   |
| `CHITU_TORCH_PROFILER_OUTPUT_ROOT` | Path to a directory        | Root directory for Torch Profiler trace files. See [Profiling](./PROFILING.md). |
| `CHITU_MEM_TRACK`              | `0`, `1`                     | Enable startup-time CUDA memory tracking. See [Profiling](./PROFILING.md). |
| `CHITU_MEM_TRACK_MAX_ENTRIES`  | Integer                      | Ring-buffer size for CUDA memory tracking. See [Profiling](./PROFILING.md). |
| `CHITU_MEM_TRACK_SNAPSHOT_DIR` | Path to a directory          | Output directory for CUDA memory snapshots. See [Profiling](./PROFILING.md). |
| `CHITU_CLIENT_ABORT_POLL_INTERVAL_S` | Seconds (default `0.2`) | Fallback poll interval for a client disconnect, used only when requests are served without the built-in ASGI middleware. Lower values stop abandoned requests sooner at the cost of more frequent polling. |

`CHITU_CONFIG_PATH` and `CHITU_CONFIG_NAME` replace the default config directory as a whole. To change only some items, use `--config-dir` and `--config-name` instead; see [Deploy with a Config File](#deploy-with-a-config-file).
