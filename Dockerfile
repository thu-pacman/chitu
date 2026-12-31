# `ARG` used in a `FROM` must be defined on the top, and may be redefined below
# The base is torch 2.14.1 + CUDA 13.2, the newest torch whose nvshmem pin
# (3.4.5) still works with our DeepEP fork. torch 2.15+ requires nvshmem
# symbols only present in versions that break our DeepEP fork; see the
# version matrix in requirements-build-deep_ep-cu13.txt.
ARG base_image='pytorch/pytorch:2.14.1-cuda13.2-cudnn9-devel'
ARG is_at_least_blackwell='false'

#####################################
# Base Image Stage
FROM ${base_image} AS base

SHELL ["/bin/bash", "-c"]

ARG torch_cuda_arch_list='7.0 7.5 8.0 8.6 8.9 9.0+PTX'
ARG is_at_least_blackwell='false'
ARG optional_deps='flash_attn,flash_mla,flashinfer'
ARG chitu_setup_jobs=''
ARG enable_cython='true'
ARG enable_test='false'
ARG pypi_mirror=''

COPY ./script/is_at_least_blackwell.sh /tmp/is_at_least_blackwell.sh
RUN if /tmp/is_at_least_blackwell.sh "${torch_cuda_arch_list}" && [ "${is_at_least_blackwell}" != "true" ]; then \
    echo "--build-arg is_at_least_blackwell must be 'true' when you have >=10.0 arch in --build-arg torch_cuda_arch_list"; \
    exit 1; \
fi
RUN if ! /tmp/is_at_least_blackwell.sh "${torch_cuda_arch_list}" && [ "${is_at_least_blackwell}" != "false" ]; then \
    echo "--build-arg is_at_least_blackwell must be 'false' when you don't have >=10.0 arch in --build-arg torch_cuda_arch_list"; \
    exit 1; \
fi
RUN if [ "${enable_cython}" != "true" ] && [ "${enable_cython}" != "false" ]; then \
    echo "ARG enable_cython must either be 'true' or 'false'"; \
    exit 1; \
fi
RUN if [ "${enable_test}" != "true" ] && [ "${enable_test}" != "false" ]; then \
    echo "ARG enable_test must either be 'true' or 'false'"; \
    exit 1; \
fi


#####################################
# Environment Setter Stages
#
# Because Dockerfile does not support setting ENV conditionally, we have to
# use separate stages.
FROM base AS env_is_at_least_blackwell_true
ENV FLASH_MLA_DISABLE_SM100=0
ENV ENABLE_NVFP4=1

FROM base AS env_is_at_least_blackwell_false
ENV FLASH_MLA_DISABLE_SM100=1
ENV ENABLE_NVFP4=0


#####################################
# Basic Dependencies Stage
FROM env_is_at_least_blackwell_${is_at_least_blackwell} AS basic_deps

ENV FLASH_ATTENTION_FORCE_BUILD="TRUE"
ENV FLASH_ATTENTION_OFFLINE_BUILD="TRUE"
# fast-hadamard-transform guesses a prebuilt-wheel URL from torch/CUDA versions,
# but the guess never matches this image, and a failed download aborts the build
# instead of falling back to the source build. Always build from source, which is
# also the only way to honor `torch_cuda_arch_list`.
ENV FAST_HADAMARD_TRANSFORM_FORCE_BUILD="TRUE"

ENV CHITU_SETUP_JOBS=$chitu_setup_jobs
ENV MAX_JOBS=$CHITU_SETUP_JOBS

# Required for non-interactive apt install
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

ENV TORCH_CUDA_ARCH_LIST="${torch_cuda_arch_list}"

# The base image ships `libcuda.so` only as a link-time stub under the CUDA toolkit's
# `stubs` directory, and the real one is always provided by the host driver at runtime.
# The stub must be on the linker's search path for extensions that link the CUDA driver
# API directly (e.g. DeepEP and chitu's own backend). The NGC-based base images used to
# set this, but the official PyTorch ones do not.
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs

# DeepJIT uses C++20 std::format and elfutils. Ubuntu 22.04's archive does not
# ship GCC 13, so it needs the toolchain PPA. Ubuntu 24.04's archive already
# ships GCC 13, so the PPA (and `software-properties-common` providing
# `add-apt-repository`) is needed only on 22.04.
RUN apt-get update && \
    if [ "$(. /etc/os-release && echo "${VERSION_ID:-}")" = "22.04" ]; then \
        apt-get install -y --no-install-recommends software-properties-common && \
        add-apt-repository -y -n ppa:ubuntu-toolchain-r/test && \
        apt-get update; \
    fi && \
    apt-get install -y \
        git gcc-13 g++-13 libdw-dev libnuma-dev build-essential cmake ninja-build \
        libibverbs1 ibverbs-providers libibverbs-dev rdma-core infiniband-diags curl && \
    update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-13 130 \
        --slave /usr/bin/g++ g++ /usr/bin/g++-13

# Backward compatibily of include path for software developed for CUDA 12
RUN if python3 -c "import torch; print(int(torch.version.cuda.split('.')[0]) >= 13)" | grep -q "True"; then \
    ln -s /usr/local/cuda/include/cccl/cuda /usr/local/cuda/include/cuda; \
fi

# Download prometheus
RUN --mount=type=secret,id=tos_id \
    --mount=type=secret,id=tos_key \
    mkdir -p /workspace/prometheus && \
    case "$(uname -m)" in \
        x86_64|amd64) \
            GITHUB_URL="https://github.com/prometheus/prometheus/releases/download/v3.9.1/prometheus-3.9.1.linux-amd64.tar.gz" && \
            TOS_URL="tos://out-deliver/prometheus-3.9.1.linux-amd64.tar" && \
            TOOL_URL="https://tos-tools.tos-cn-beijing.volces.com/linux/tosutil" \
            ;; \
        aarch64|arm64) \
            GITHUB_URL="https://github.com/prometheus/prometheus/releases/download/v3.9.1/prometheus-3.9.1.linux-arm64.tar.gz" && \
            TOS_URL="tos://out-deliver/prometheus-3.9.1.linux-arm64.tar" && \
            TOOL_URL="https://m645b3e1bb36e-mrap.mrap.accesspoint.tos-global.volces.com/linux/arm64/tosutil" \
            ;; \
        *) \
            echo "Unsupport arch: $(uname -m)" && exit 1 \
            ;; \
    esac && \
    if [ -s /run/secrets/tos_id ] && [ -s /run/secrets/tos_key ]; then \
        echo "tos_id and tos_id exits, download prometheus from Tos" && \
        tos_id=$(cat /run/secrets/tos_id) && \
        tos_key=$(cat /run/secrets/tos_key) && \
        mkdir -p /workspace/prometheus && \
        mkdir -p /tmp && curl "${TOOL_URL}" --output /tmp/tosutil && chmod a+x /tmp/tosutil && \
        /tmp/tosutil cp -u -r -p=8 -j=8 -threshold=104857600 -k "${tos_key}" -i "${tos_id}" \
            -e tos-cn-beijing.volces.com -re out-deliver.tos-cn-beijing.volces.com "${TOS_URL}" /workspace && \
        tar -xf /workspace/prometheus-*.tar --strip-components=1 -C /workspace/prometheus && \
        rm -rf /workspace/prometheus-*.tar && \
        rm -rf /tmp/tosutil; \
    else \
        echo "Download prometheus from GitHub" && \
        curl -L --retry 3 --retry-delay 5 -o /workspace/prometheus.tar.gz "${GITHUB_URL}" && \
        tar -xzvf /workspace/prometheus.tar.gz --strip-components=1 -C /workspace/prometheus && \
        rm -rf /workspace/prometheus.tar.gz; \
    fi && \
    cp /workspace/prometheus/prometheus /usr/local/bin && \
    cp /workspace/prometheus/promtool /usr/local/bin/ && \
    rm -rf /workspace/prometheus && \
    prometheus --version

# Install Grafana
RUN --mount=type=secret,id=tos_id \
    --mount=type=secret,id=tos_key \
    mkdir -p /workspace/grafana && \
    case "$(uname -m)" in \
        x86_64|amd64) \
            CDN_URL="https://dl.grafana.com/grafana/release/12.4.1/grafana_12.4.1_22846628243_linux_amd64.tar.gz" && \
            TOS_URL="tos://out-deliver/grafana_12.4.1_22846628243_linux_amd64.tar.gz" && \
            TOOL_URL="https://tos-tools.tos-cn-beijing.volces.com/linux/tosutil" \
            ;; \
        aarch64|arm64) \
            CDN_URL="https://dl.grafana.com/grafana/release/12.4.1/grafana_12.4.1_22846628243_linux_arm64.tar.gz" && \
            TOS_URL="tos://out-deliver/grafana_12.4.1_22846628243_linux_arm64.tar.gz" && \
            TOOL_URL="https://m645b3e1bb36e-mrap.mrap.accesspoint.tos-global.volces.com/linux/arm64/tosutil" \
            ;; \
        *) \
            echo "Unsupported arch: $(uname -m)" && exit 1 \
            ;; \
    esac && \
    if [ -s /run/secrets/tos_id ] && [ -s /run/secrets/tos_key ]; then \
        echo "Download Grafana from TOS" && \
        tos_id=$(cat /run/secrets/tos_id) && \
        tos_key=$(cat /run/secrets/tos_key) && \
        mkdir -p /tmp && curl "${TOOL_URL}" --output /tmp/tosutil && chmod a+x /tmp/tosutil && \
        /tmp/tosutil cp -u -r -p=8 -j=8 -threshold=104857600 -k "${tos_key}" -i "${tos_id}" \
            -e tos-cn-beijing.volces.com -re out-deliver.tos-cn-beijing.volces.com "${TOS_URL}" /workspace && \
        tar -xzf /workspace/grafana_*.tar.gz --strip-components=1 -C /workspace/grafana && \
        rm -rf /workspace/grafana_*.tar.gz && \
        rm -rf /tmp/tosutil; \
    else \
        echo "Download Grafana from CDN" && \
        curl -L --retry 3 --retry-delay 5 -o /workspace/grafana.tar.gz "${CDN_URL}" && \
        tar -xzf /workspace/grafana.tar.gz --strip-components=1 -C /workspace/grafana && \
        rm -rf /workspace/grafana.tar.gz; \
    fi && \
    cp /workspace/grafana/bin/grafana-server /usr/local/bin/ && \
    cp /workspace/grafana/bin/grafana /usr/local/bin/ && \
    mkdir -p /usr/share/grafana && \
    cp -r /workspace/grafana/public /usr/share/grafana/public && \
    cp -r /workspace/grafana/conf /usr/share/grafana/conf && \
    rm -rf /workspace/grafana && \
    grafana-server -v

# The base image's Python is Ubuntu's system Python, which is marked as externally
# managed (PEP 668), and `pip install` refuses to run in such an environment. This
# image intentionally installs every dependency into the system Python, so remove
# the marker.
RUN rm -f /usr/lib/python3*/EXTERNALLY-MANAGED

# NOTE: Every pip step below that reaches the network mounts only pip's downloaded files
#       (`http-v2`), never the whole `~/.cache/pip`. The whole cache would also keep the wheels pip
#       builds itself, and those carry no record of the environment they were built in. Reusing
#       such a wheel after a base image change would put binaries compiled against the old torch
#       and CUDA into the new image. Caching the downloads alone still saves the network: a
#       rebuilt layer fetches only the packages that changed.
# NOTE: Don't add `--no-cache-dir` (or `PIP_NO_CACHE_DIR`) as a layer-size hygiene habit: it tells
#       pip to skip the cache altogether, so this mount would stay empty and every rebuild would
#       download everything again.
# Upgrade pip and set mirror. The mirror should be set AFTER upgrading pip
RUN --mount=type=cache,target=/root/.cache/pip/http-v2 \
    if [ "${pypi_mirror}" != "" ]; then \
        pip install -U "pip<25.3" -i "${pypi_mirror}"; \
    else \
        pip install -U "pip<25.3"; \
    fi
RUN if [ "${pypi_mirror}" != "" ]; then \
    pip config set global.index-url "${pypi_mirror}"; \
fi

# NOTE: Always apt update before apt install to avoid out-dated docker cache
# NOTE: Test dependencies include:
# - pytest is for test/pytest (for all platforms).
# - matplotlib is for op benchmarks in test/pytest, and benchmarks/visualize_response.py (for all platforms).
RUN --mount=type=cache,target=/root/.cache/pip/http-v2 \
    if [ "${enable_test}" = "true" ]; then \
        apt update -y && apt install -y expect vim tmux telnet htop lsof strace iputils-ping && \
        pip install pytest lark-oapi matplotlib; \
    fi

# Forcefully remove torch's constraint on nvidia-nvshmem-cu.*, because it is
# too strict and conflicts with our requirements. Locate torch's dist-info via
# `torch.__file__` so this works for any base image layout (conda or
# dist-packages): `torch.__file__` is inside the torch package, so the
# site-packages root is its grandparent directory.
RUN SITE_PACKAGES="$(python3 -c 'import torch, os; print(os.path.dirname(os.path.dirname(torch.__file__)))')"; \
    METADATA_FILE="$( \
        find "${SITE_PACKAGES}" -maxdepth 1 -name "torch-*.dist-info" -type d | head -1 \
    )/METADATA"; \
    if [ ! -f "${METADATA_FILE}" ]; then \
        echo "Cannot find torch's constraint file at ${METADATA_FILE}" >&2; \
        exit 1; \
    fi; \
    echo "Removing nvidia-nvshmem-cu.* from torch's constraint file: ${METADATA_FILE}"; \
    sed -i '/nvidia-nvshmem-cu.*/d' "${METADATA_FILE}"

# Always install build time dependencies. Some dependencies may fail to build
# if some build time dependencies are missing.
COPY ./requirements-build.txt /tmp/requirements-build.txt
COPY ./requirements-build-deep_ep-cu12.txt /tmp/requirements-build-deep_ep-cu12.txt
COPY ./requirements-build-deep_ep-cu13.txt /tmp/requirements-build-deep_ep-cu13.txt
RUN if [[ "${optional_deps}" == *"deep_ep"* ]]; then \
    if python3 -c "import torch; print(int(torch.version.cuda.split('.')[0]) == 13)" | grep -q "True"; then \
        cat /tmp/requirements-build-deep_ep-cu13.txt >> /tmp/requirements-build.txt; \
    elif python3 -c "import torch; print(int(torch.version.cuda.split('.')[0]) == 12)" | grep -q "True"; then \
        cat /tmp/requirements-build-deep_ep-cu12.txt >> /tmp/requirements-build.txt; \
    else \
        echo "Unsupported CUDA version"; \
        exit 1; \
    fi \
fi
RUN --mount=type=cache,target=/root/.cache/pip/http-v2 \
    pip install -r /tmp/requirements-build.txt \
        -c <(pip list --format freeze | grep -v -e "setuptools" -e "nvidia-nvshmem-cu.*")

# Triton's built-in assembler may be too old for blackwell. Use the system assembler
# as a workaround. See https://github.com/triton-lang/triton/issues/8539. Locate
# triton via `triton.__file__` so this works for any base image layout (conda or
# dist-packages).
RUN if [ "${is_at_least_blackwell}" = "true" ]; then \
    ln -s --force `which ptxas` "$(python3 -c 'import triton, os; print(os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas"))')"; \
fi


#####################################
# Dependency Resolver Stage
#
# The only purpose of this stage is to generate the PyPI requirements file and
# the local-package requirements file. This stage may trigger rebuild whenever
# there is any change in the source code, but this stage runs fast.
FROM basic_deps AS dependency_resolver

WORKDIR /workspace/chitu
COPY . .

RUN ./gen_tmp_requirements_txt.py "${optional_deps}" --kind pypi > /tmp/requirements-pypi.txt
RUN ./gen_tmp_requirements_txt.py "${optional_deps}" --kind local > /tmp/requirements-local.txt


#####################################
# Dependency Installer Stage
#
# This stage installs the PyPI dependencies listed in requirements-pypi.txt.
# The local kernel packages in requirements-local.txt are installed by the next
# stage, so a kernel change does not reinstall these packages. Some of them may
# require compilation, so this stage may take a long time, but this stage only
# triggers rebuild when the PyPI requirements or the base stage changes.
FROM basic_deps AS dependency_installer

WORKDIR /workspace/chitu
COPY --from=dependency_resolver /tmp/requirements-pypi.txt /tmp/requirements-pypi.txt

COPY ./script/pip-multi-indices.sh ./script/pip-multi-indices.sh

# NOTE: This stage may compile, and only the downloads are cached (see the pip cache note at the
#       `pip install -U` step), so everything it compiles is rebuilt instead of taken from a stale
#       wheel.
# NOTE: The wheels this stage builds are only needed during the install, and this stage is the base
#       of the final image, so delete them instead of shipping them inside the image.
# NOTE: Always set `--no-build-isolation` for packages dependent on `torch`, because: 1) `torch`
#       is a build-time dependency. 2) We must use the specific `torch` version already installed
#       in the image, which matches the hardware. If not, `pip` will download arbitrary `torch`
#       at build time.
# NOTE: We use `./script/pip-multi-indices.sh` to set `https://pypi.org/simple` as a fallback,
#       because some optional dependencies (e.g. `mooncake-transfer-engine-cuda13`) is not avaiable
#       in some PyPI mirrors.
# NOTE: `autoawq[kernels]`, which the `quant` extra enables, depends on `flash-attn` from PyPI.
#       `kernel_builder` builds and installs the same package from `third_party`, so this copy is
#       thrown away. Compile it as a stub instead of building all its kernels, which is the most
#       expensive part of this stage. Only do this when the local `flash_attn` extra is enabled:
#       otherwise nothing would replace the stub.
# TODO: gptqmodel 7.x dropped the prebuilt `gptqmodel_marlin_kernels` module
#       that chitu imports (marlin moved to runtime JIT), so we pin 6.0.3, the
#       last release shipping it. 6.0.3 hardcodes `-std=c++17`, which cannot
#       compile against torch headers that require C++20: on those torch
#       versions, download the 6.0.3 sdist, patch it to C++20, and install it
#       from the patched source; the requirements install below then sees the
#       `gptqmodel` requirement already satisfied. On torch that only requires
#       C++17 (e.g. 2.9), the sdist builds as-is from PyPI and this step is
#       skipped.
#       `CUDA_ARCH_LIST` bypasses the setup's `nvidia-smi` probe, which cannot
#       work inside a Docker build. `pypcre` is a build requirement of the
#       sdist that `--no-build-isolation` does not provide.
RUN --mount=type=cache,target=/root/.cache/pip/http-v2 \
    if [[ ",${optional_deps}," == *",quant,"* ]] && \
       grep -q "C++20 or later" "$(python3 -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "include", "torch", "csrc", "api", "include", "torch", "all.h"))')"; then \
        export CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" && \
        pip install pypcre && \
        pip download gptqmodel==6.0.3 --no-deps --no-binary :all: --no-build-isolation -d /tmp/gptqmodel-src && \
        tar -xzf /tmp/gptqmodel-src/gptqmodel-6.0.3.tar.gz -C /tmp/gptqmodel-src && \
        sed -i 's/-std=c++17/-std=c++20/g' /tmp/gptqmodel-src/gptqmodel-6.0.3/setup.py && \
        ./script/pip-multi-indices.sh install --no-build-isolation \
            -c <(pip list --format freeze | grep -v -e "pillow" -e "fsspec" -e "numpy" -e "transformers" -e "pytest" -e "build" -e "click") \
            -i "${pypi_mirror}" \
            -i https://pypi.org/simple \
            --timeout 60 --retries 10 \
            /tmp/gptqmodel-src/gptqmodel-6.0.3 && \
        rm -rf /tmp/gptqmodel-src; \
    fi

RUN --mount=type=cache,target=/root/.cache/pip/http-v2 \
    if [[ ",${optional_deps}," == *",flash_attn,"* ]]; then export FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE; fi; \
    ./script/pip-multi-indices.sh install --no-build-isolation -r /tmp/requirements-pypi.txt \
    -c <(pip list --format freeze | grep -v -e "pillow" -e "fsspec" -e "numpy" -e "transformers" -e "pytest" -e "build" -e "click") \
    -i "${pypi_mirror}" \
    -i https://pypi.org/simple \
    --timeout 60 --retries 10 && \
    rm -rf /root/.cache/pip/wheels

# The jit cache wheel is large and comes from a bare URL, so its download is cached like the
# step above.
RUN --mount=type=cache,target=/root/.cache/pip/http-v2 \
    set -eux; \
    VER="$(python -c "import importlib.metadata as m; \
print(next((d.version for d in m.distributions() if (d.metadata.get('Name') or '').lower()=='flashinfer-python'), ''))")"; \
    if [ -n "${VER}" ]; then \
        if python3 -c "import torch; print(torch.version.cuda == '12.9')" | grep -q "True"; then \
            CUDA_TAG="cu129"; \
        elif python3 -c "import torch; print(torch.version.cuda == '13.0')" | grep -q "True"; then \
            CUDA_TAG="cu130"; \
        else \
            echo "Unrecoginized CUDA version $(python3 -c 'import torch; print(torch.version.cuda)')" for flashinfer_jit_cache; \
            CUDA_TAG=""; \
        fi; \
        if [ -n "${CUDA_TAG}" ]; then \
            pip install flashinfer-jit-cache=="${VER}+${CUDA_TAG}" --index-url "https://flashinfer.ai/whl/${CUDA_TAG}"; \
        fi; \
    else \
        echo "flashinfer-python not installed; skip installing flashinfer_jit_cache"; \
    fi


#####################################
# Local Kernel Stage
#
# Build and install the local kernel packages from third_party and
# csrc/cpuinfer. This stage depends only on those sources, so changing one of
# them does not reinstall the PyPI dependencies from the stage above.
FROM dependency_installer AS kernel_builder

WORKDIR /workspace/chitu
COPY ./third_party/nvidia ./third_party/nvidia
# cpuinfer uses llama.cpp and llamafile from the CPU directory.
COPY ./third_party/cpu ./third_party/cpu
COPY ./csrc/cpuinfer ./csrc/cpuinfer
COPY --from=dependency_resolver /tmp/requirements-local.txt /tmp/requirements-local.txt
COPY ./script/gen_flash_attn_cuda_archs.sh ./script/gen_flash_attn_cuda_archs.sh

# TODO: The pinned flash-attention and hpc-ops hardcode C++17 (`-std=c++17` or
# CMake `CXX_STANDARD 17`), but torch 2.14+ headers require C++20 (a hard
# `#error` in torch/all.h rejects C++17, and they use C++20-only constructs
# like `std::strong_ordering` in c10/util/intrusive_ptr.h), so building them
# with C++17 fails. Patch them to C++20 at build time until the submodules
# move to C++20 themselves. The requirement is detected from torch's own
# headers so any base image works: on torch that only requires C++17 (e.g.
# 2.9), the submodules keep their own C++17 flags. flash_attn_3 (hopper)
# needs no patch: it uses torch's stable C API, which does not include those
# headers.
RUN if grep -q "C++20 or later" "$(python3 -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "include", "torch", "csrc", "api", "include", "torch", "all.h"))')"; then \
        sed -i 's/-std=c++17/-std=c++20/g' \
            third_party/nvidia/flash-attention/setup.py && \
        sed -i -e 's/-std=c++17/-std=c++20/g' \
               -e 's/CXX_STANDARD 17/CXX_STANDARD 20/g' \
               -e 's/CUDA_STANDARD 17/CUDA_STANDARD 20/g' \
            third_party/nvidia/hpc-ops/CMakeLists.txt; \
    fi

# Build wheels for the local kernels instead of installing them, so the final
# image can install them without copying the whole conda environment.
#
# flash-attn reads `FLASH_ATTN_CUDA_ARCHS` from its setup.py instead of `TORCH_CUDA_ARCH_LIST`,
# and only knows a subset of the architectures, so the list is derived from the image's
# `TORCH_CUDA_ARCH_LIST` by `script/gen_flash_attn_cuda_archs.sh`. It prints nothing when no
# architecture maps, and flash-attn then keeps its own default list.
RUN flash_attn_cuda_archs="$(bash ./script/gen_flash_attn_cuda_archs.sh "${torch_cuda_arch_list}")"; \
    if [ -n "${flash_attn_cuda_archs}" ]; then export FLASH_ATTN_CUDA_ARCHS="${flash_attn_cuda_archs}"; fi; \
    pip wheel --no-build-isolation --no-deps -w /tmp/kernel-wheels -r /tmp/requirements-local.txt


#####################################
# Rust Extension Stage
#
# Builds the shared `chitu_rs` native library from the `chitu-rs-frontend` and
# `chitu-rs-parse` crates; it becomes the top-level `chitu_rs` extension module. The stage starts from the same `base` image as the rest of the
# image, so PyO3 sees the same Python and glibc the extensions will run with.
# It needs no CUDA, so a change to kernels or Python dependencies leaves this
# stage cached.
#
# The toolchain version comes from csrc/rust/rust-toolchain.toml, the same file
# every dev box uses. rustup and the toolchain stay in this stage; only the built `.so` is copied into the source tree.
FROM base AS rust_builder

# The base image has no curl, which rustup's installer needs. Its /tmp is also
# not writable by apt's sandbox user, so apt-key cannot create a temporary file
# there; fix that before apt runs.
RUN if ! command -v curl >/dev/null 2>&1; then \
        chmod 1777 /tmp \
        && apt-get update \
        && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends curl ca-certificates \
        && rm -rf /var/lib/apt/lists/*; \
    fi

ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH

WORKDIR /workspace/chitu
COPY ./csrc/rust/rust-toolchain.toml ./csrc/rust/rust-toolchain.toml
RUN version="$(sed -n 's/^channel *= *"\(.*\)"/\1/p' csrc/rust/rust-toolchain.toml)" \
    && base="https://mirrors.ustc.edu.cn/rust-static" \
    && if ! curl -fsS --max-time 30 -o /dev/null "${base}/dist/channel-rust-${version}.toml"; then base="https://static.rust-lang.org"; fi \
    && export RUSTUP_DIST_SERVER="${base}" RUSTUP_UPDATE_ROOT="${base}/rustup" \
    && curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 5 -sSf https://sh.rustup.rs \
        | sh -s -- -y --profile minimal --default-toolchain "${version}"

COPY ./script/build_rust.sh ./script/build_rust.sh
COPY ./csrc/rust ./csrc/rust

# Cache both the crate downloads and the compiled target directory: a change
# that touches only Rust source then recompiles those crates and relinks, instead
# of rebuilding every dependency. The cache mount is not part of the layer, so
# copy the artifacts out in the same RUN.
# --locked turns a stale Cargo.lock into a build failure instead of a silent
# version bump.
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,id=chitu-rust-target-root,target=/workspace/chitu/csrc/rust/target,sharing=locked \
    PYO3_PYTHON="$(command -v python3 || command -v python)" \
    PATH="/usr/local/cargo/bin:$PATH" \
    bash script/build_rust.sh


#####################################
# Wheel build Stage
#
# This stage build wheel file of chitu.
FROM kernel_builder AS wheel_builder

ARG enable_cython

WORKDIR /workspace/chitu
COPY . .

# The extension is a top-level module. The rust stage already built it at
# the source root, so this stage only copies the prebuilt file and tells
# setup.py to package it without rebuilding.
COPY --from=rust_builder /workspace/chitu/chitu_rs.abi3.so ./chitu_rs.abi3.so
ENV CHITU_RUST_PREBUILT=1

# build wheel of chitu
RUN ./script/build_for_dist.sh "${enable_cython}"

RUN mkdir -p /tmp/wheels/ && cp dist/*.whl /tmp/wheels/

RUN rm -rf /workspace/chitu/*


#####################################
# Final Stage
# 
# Start from dependency_installer, not basic_deps: the PyPI dependencies are
# installed there, and this stage must not copy the conda tree to get them.
FROM dependency_installer AS final

WORKDIR /workspace/chitu
COPY --from=kernel_builder /tmp/kernel-wheels /tmp/kernel-wheels

# Install prebuilt wheels only. `--no-index --no-deps` keeps this stage from
# downloading or resolving anything. `--force-reinstall` makes these wheels win over an installed
# wheel of the same version: `dependency_installer` may have installed the same distribution from
# PyPI (FlashAttention is pulled there by `autoawq[kernels]`), and `pip` silently keeps the
# installed copy when the version matches.
RUN --mount=from=wheel_builder,source=/tmp/wheels,target=/tmp/wheels \
  pip install --no-index --no-deps --force-reinstall /tmp/kernel-wheels/*.whl /tmp/wheels/*.whl \
  && rm -rf /tmp/kernel-wheels


RUN rm -rf /tmp/*
COPY ./test ./test
# The host-only planner regression test compiles against this production header.
COPY ./csrc/cuda/topk/nvidia_indexer_topk_plan.h ./csrc/cuda/topk/nvidia_indexer_topk_plan.h
COPY ./script ./script
COPY ./benchmarks ./benchmarks
COPY ./chitu/metrics/grafana ./grafana

# These are optimization flags for NCCL, but according to our tests, they only make things
# worse, so we don't use them.
ENV NCCL_GRAPH_MIXING_SUPPORT=0
ENV NCCL_GRAPH_REGISTER=0

# Update entrypoint. The base image has no entrypoint of its own, so chitu's
# entrypoint is the only one.
#
# If you want to change the base image, use
# `docker inspect --format='Entrypoint: {{.Config.Entrypoint}}' <image>`
# to check its entrypoint, and chain it here if it has one.
COPY ./script/entrypoint.sh /chitu-entrypoint.sh
ENTRYPOINT ["/chitu-entrypoint.sh"]
