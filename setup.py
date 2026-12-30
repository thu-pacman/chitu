# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

# We use CUDAExtension instead of CMake for native sources, because many of the non-NVIDIA GPUs have
# their custom CUDAExtension, but not their custom CMake support.

import os
import glob
import subprocess
import sys

import setuptools
from setuptools import Extension, setup, find_packages
from setuptools.command.build_py import build_py
from setuptools.command.build_ext import build_ext as setuptools_build_ext
import packaging.version
from Cython.Build import cythonize

try:
    import torch
except ImportError:
    raise RuntimeError(
        "torch is required to build chitu. Please install torch (with the correct CUDA version) before installing chitu.\n"
        "For example: pip install torch --index-url https://download.pytorch.org/whl/cu124"
    )
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

assert packaging.version.parse(setuptools.__version__) >= packaging.version.parse(
    "62.3.0"
), "setuptools>=62.3.0 is required for `**` wildcard in package_data."

import csrc.setup_build as operators
from get_requires import install_requires, extras_require

# In case of OOM, volunteerly make OOM killer more likely to kill this process, and less
# likely to hang the system.
try:
    pid = os.getpid()
    with open(f"/proc/{pid}/oom_score_adj", "w") as f:
        f.write("1000")
except Exception as e:
    print(f"Unable to volunteer to OOM killer: {e}")


if (
    os.environ.get("CHITU_ASCEND_BUILD", "0") == "1"
    or os.environ.get("CHITU_MOORE_BUILD", "0") == "1"
):
    ext_modules = []
else:
    ext_modules = operators.get_extensions()

cython_unsafe_files = (
    glob.glob("chitu/ops/triton_ops/**/*.py", recursive=True)  # Triton kernels inside
    + glob.glob(
        "chitu/ops/tilelang_ops/**/*.py", recursive=True
    )  # Tilelang kernels inside
    + glob.glob("chitu/moe/experts/*.py")  # Triton kernels inside
    + glob.glob("chitu/native_layout/*.py")  # plum inside
    + [
        "chitu/moe/batched_routed_activation.py",  # plum inside
        "chitu/quantization/base.py",  # plum inside
        "chitu/quantization/blockint4.py",  # plum inside
        "__main__.py",
    ]
)


def is_cython_unsafe(path):
    for unsafe_file in cython_unsafe_files:
        if str(path).endswith(unsafe_file):
            return True
    return False


def find_py_modules(directory):
    modules = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith(".py"):
                if not is_cython_unsafe(os.path.join(root, file)):
                    module_name = os.path.splitext(os.path.join(root, file))[0].replace(
                        os.sep, "."
                    )
                    modules.append(module_name)
    return modules


def create_cython_extensions(directory):
    extensions = []
    for module in find_py_modules(directory):
        extension = Extension(module, [module.replace(".", os.sep) + ".py"])
        extensions.append(extension)
    return extensions


def get_setup_jobs():
    for key in ("CHITU_SETUP_JOBS", "MAX_JOBS"):
        jobs_env = os.environ.get(key, "")
        if jobs_env != "":
            return int(jobs_env)
    return os.cpu_count() or 1


class ChituBuildPy(build_py):
    def run(self):
        repo_root = os.path.dirname(os.path.abspath(__file__))
        if os.environ.get("CHITU_RUST_PREBUILT") != "1":
            env = os.environ.copy()
            env["PYO3_PYTHON"] = sys.executable
            try:
                subprocess.run(
                    ["bash", os.path.join(repo_root, "script", "build_rust.sh")],
                    cwd=repo_root,
                    env=env,
                    check=True,
                )
            except subprocess.CalledProcessError as e:
                raise RuntimeError(
                    "Failed to build the Rust extension. Make sure rustup is "
                    "installed and the toolchain in csrc/rust/rust-toolchain.toml "
                    "is available."
                ) from e

        src = os.path.join(repo_root, "chitu_rs.abi3.so")
        if not os.path.isfile(src):
            raise RuntimeError(
                "chitu_rs.abi3.so was not found. Set CHITU_RUST_PREBUILT=1 only "
                "when the prebuilt extension is in the repository root."
            )

        super().run()
        os.makedirs(self.build_lib, exist_ok=True)
        self.copy_file(src, os.path.join(self.build_lib, "chitu_rs.abi3.so"))


class SkipBuildPy(ChituBuildPy):
    def find_package_modules(self, package, package_dir):
        modules = super().find_package_modules(package, package_dir)
        filtered_modules = [
            (pkg, mod, file) for (pkg, mod, file) in modules if is_cython_unsafe(file)
        ]
        return filtered_modules


class HybridBuildExtension(BuildExtension):
    def build_extension(self, ext):
        if getattr(self, "_chitu_building_cython_extensions", False):
            return setuptools_build_ext.build_extension(self, ext)
        return super().build_extension(ext)

    def build_extensions(self):
        cython_extensions = [
            ext for ext in self.extensions if getattr(ext, "_chitu_cython", False)
        ]
        native_extensions = [
            ext for ext in self.extensions if not getattr(ext, "_chitu_cython", False)
        ]

        original_extensions = self.extensions
        original_parallel = getattr(self, "parallel", None)
        try:
            if cython_extensions:
                self.extensions = cython_extensions
                self.parallel = get_setup_jobs()
                self._chitu_building_cython_extensions = True
                setuptools_build_ext.build_extensions(self)
                self._chitu_building_cython_extensions = False

            if native_extensions:
                self.extensions = native_extensions
                self.parallel = None
                BuildExtension.build_extensions(self)
        finally:
            self.extensions = original_extensions
            self.parallel = original_parallel
            self._chitu_building_cython_extensions = False


my_build_py = ChituBuildPy
if os.environ.get("CHITU_WITH_CYTHON", "0") != "0":
    nthreads = get_setup_jobs()
    cython_extensions = cythonize(create_cython_extensions("chitu"), nthreads=nthreads)
    for extension in cython_extensions:
        extension._chitu_cython = True
    ext_modules += cython_extensions
    my_build_py = SkipBuildPy

# Cython extensions are compiled in parallel across modules with setuptools' normal
# compiler path. Native PyTorch/CUDA extensions are built afterwards with
# BuildExtension's Ninja backend, which uses MAX_JOBS for within-extension
# parallelism. Keeping these phases separate avoids concurrent writes to PyTorch's
# build.ninja files.
os.environ["MAX_JOBS"] = str(get_setup_jobs())

# The information here can also be placed in setup.cfg - better separation of
# logic and declaration, and simpler if you include description/version in a file.
setup(
    name="chitu",
    version="0.6.0",
    python_requires=">=3.10",
    install_requires=install_requires,
    extras_require=extras_require,
    packages=find_packages(),
    ext_modules=ext_modules,
    cmdclass={"build_ext": HybridBuildExtension, "build_py": my_build_py},
    # `chitu_rs` is a top-level extension module built by script/build_rust.sh
    # (or the Dockerfile's rust_builder stage) and copied into the wheel root by
    # ChituBuildPy. It is not an ext_modules entry because cargo builds it.
    # `optdep/*.pyi` is the type stub for `chitu.optdep`. Without it, an
    # installed wheel has no completion for optional dependencies.
    package_data={"chitu": ["config/**/*.yaml", "optdep/*.pyi"]},
)
