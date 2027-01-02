"""Explicit offline build of an optional FA2 BF16/D128 plugin for Windows SM120.

Run with the training venv in an x64 VS developer prompt. No network access, no
installs on import and no changes to an existing plugin. See THIRD_PARTY.md.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor

SOURCE_SHA256 = "1e71dd64a9e0280e0447b8a0c2541bad4bf6ac65bdeaa2f90e51a9e57de0370d"
MODULE = "lp_flash_bf16_128"


def variant(source):
    # Instantiate only the two kernels actually supported by the runtime.
    for direction in ("fwd", "bwd"):
        signature = rf"void run_mha_{direction}\(Flash_{direction}_params &params, cudaStream_t stream[^\n]+"
        start = re.search(signature, source).end()
        end = source.index("\n}", start)
        source = source[:start] + f"""
    TORCH_CHECK(params.d == 128 && params.is_bf16 && !params.is_causal, "BF16, D128, non-causal only");
    run_mha_{direction}_<cutlass::bfloat16_t,128,false>(params,stream);""" + source[end:]
    return re.sub(r'^    m.def\("(?:fwd|bwd|fwd_kvcache)".*$', "", source, flags=re.M)


def build(temp, toolkit, torch_path, jobs):
    root = temp / "flash_attn-2.8.3/csrc/flash_attn"
    (temp / "variant.cpp").write_text(variant((root / "flash_api.cpp").read_text("utf8")), "utf8")
    python = Path(sys.base_prefix)
    incs = (root, root / "src", root.parent / "cutlass/include", torch_path / "include",
            torch_path / "include/torch/csrc/api/include", python / "Include", toolkit / "include")
    disabled = ("DROPOUT", "ALIBI", "SOFTCAP", "UNEVEN_K", "LOCAL")
    flags = [*("-I" + str(p) for p in incs), *("-DFLASHATTENTION_DISABLE_" + s for s in disabled),
             "-DNOMINMAX", "-DWIN32_LEAN_AND_MEAN", "-DTORCH_EXTENSION_NAME=" + MODULE, "-D_CRT_SECURE_NO_WARNINGS"]
    common = ["/MD", "/O2", "/EHsc", "/Zc:__cplusplus", "/bigobj", "/utf-8", "/wd4819", "/wd4244",
              "/wd4267", "/Zc:preprocessor"]
    cl = Path(shutil.which("cl.exe")).resolve()
    commands = [[str(cl), "/nologo", *common, "/std:c++20", *flags, "/c", "variant.cpp", "/Fo:api.obj"]]
    for direction in ("fwd", "bwd"):
        commands.append([str(toolkit / "bin/nvcc.exe"), "-std=c++20", "-O3", "-arch=sm_120", "--use_fast_math",
                         "--expt-relaxed-constexpr", "--expt-extended-lambda", "-Xcompiler", ",".join(common),
                         *flags, "-c", str(root / "src" / f"flash_{direction}_hdim128_bf16_sm80.cu"),
                         "-o", direction + ".obj"])

    def run(cmd):
        subprocess.run(cmd, cwd=temp, check=True, creationflags=subprocess.CREATE_NO_WINDOW)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(run, commands))
    run([str(cl.with_name("link.exe")), "/nologo", "/DLL", "api.obj", "fwd.obj", "bwd.obj", "/OUT:" + MODULE + ".pyd",
         *("/LIBPATH:" + str(p) for p in (toolkit / "lib/x64", torch_path / "lib", python / "libs")),
         "torch.lib", "c10.lib", "torch_cpu.lib", "c10_cuda.lib", "torch_cuda.lib", "torch_python.lib",
         f"python{sys.version_info.major}{sys.version_info.minor}.lib", "cudart.lib"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Official flash_attn-2.8.3.tar.gz from PyPI")
    parser.add_argument("--output", type=Path, default=Path(sysconfig.get_path("platlib")))
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    options = parser.parse_args()
    if sys.platform != "win32" or not shutil.which("cl.exe") or "CUDA_PATH" not in os.environ:
        parser.error("Use a Windows x64 VS developer prompt with CUDA_PATH and the CUDA toolkit installed.")
    if sys.prefix == sys.base_prefix and options.output == Path(sysconfig.get_path("platlib")):
        parser.error("Use a virtual environment or choose --output.")
    import torch

    if not torch.version.cuda:
        parser.error("The target interpreter needs CUDA PyTorch.")
    output = options.output.resolve()
    binary = output / (MODULE + ".pyd")
    license_path = output / (MODULE + ".LICENSE.txt")
    if binary.exists() or license_path.exists():
        parser.error("Choose an empty output location. Existing files will not be replaced.")
    with tempfile.TemporaryDirectory(prefix="lp-fa-") as scratch:
        temp = Path(scratch)
        with options.archive.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SOURCE_SHA256:
                parser.error("Unexpected FlashAttention source archive.")
            stream.seek(0)
            with tarfile.open(fileobj=stream, mode="r:gz") as tar:
                tar.extractall(temp, filter="data")
        build(temp, Path(os.environ["CUDA_PATH"]), Path(torch.__file__).parent, options.jobs)
        output.mkdir(parents=True, exist_ok=True)
        with license_path.open("xb") as out:
            out.write((temp / "flash_attn-2.8.3/LICENSE").read_bytes())
        with binary.open("xb") as out:
            out.write((temp / binary.name).read_bytes())
    print(binary)


if __name__ == "__main__":
    main()
