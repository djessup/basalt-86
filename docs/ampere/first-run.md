# SM86 candidate builds

The candidate workflow builds Windows and Linux binaries from `main`, runs the CPU suite without requiring AVX-512, and uploads passing archives. The same HC8 Qwen4 smoke prompt generated matching token IDs on native Windows and WSL2 on an RTX 3070 Ti. [SM86 candidate workflow](https://github.com/djessup/basalt-86/actions/workflows/sm86.yml)

## Build locally

Prerequisites: CUDA 13-compatible driver and CUDA 13 toolkit, CMake 3.24+, Ninja, Python 3.12+, Visual Studio 2022 C++ tools on Windows (use x64 Native Tools prompt), or the compiler specified in upstream platforms.md on Linux.

From PowerShell in a suitable MSVC environment:

```powershell
git clone https://github.com/djessup/basalt-86.git
cd basalt-86
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
cmake -S . -B build-sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 "-DBASALT_MODELS=qwen4exp;inkling2" -DBUILD_TESTING=ON -DWERROR=OFF -DPython3_EXECUTABLE="$PWD/.venv/Scripts/python.exe"
cmake --build build-sm86 --parallel 6
ctest --test-dir build-sm86 -L cpu -LE avx512 --output-on-failure
```

On Linux use the same CMake flags with `.venv/bin/python` and the Linux build tools. To use a candidate archive, download it from a passing workflow run, extract its inner archive, and install the Python and CUDA runtime dependencies. [Platform requirements](../platforms.md)

## Smoke test on the RTX 3070 Ti

From the checkout or extracted archive on Windows, use a compatible Qwen4-35B-A3B HC8 pack already on disk. The smoke run uses a shipped prompt fixture and requests four generated tokens.

```powershell
$pack = 'path\to\qwen4-hc8.basalt'
$ids = (Get-Content .\data\bench\conv.ids -Raw).Trim()
.\bin\basalt.exe --model $pack --tokens $ids --max-new 4 --max-context 512 --gpu 0 --spec 2 --prefill 64 --kv int8 --mmap-experts --vram-reserve-mib 1024 --ram-reserve-mib 4096 --expert-profile .\data\profiles\qwen4exp-40x256.prof
```

The community Qwen4 HC8 pack used for this test needed normalized metadata because it counted the separate draft block among the main blocks. Inkling 2 Mini inference on one 8 GiB card remains unverified.

On SM86, FP8 hyperconnection packs require `--exp fp8_pack_sm86=1`. To try the official Qwen4-35B-A3B NVFP4 pack, set `$pack` to that file and add `--exp fp8_pack_sm86=1 --drafter mtp` to the command. The row-scaled FP8 projection passed CPU-reference parity, and the official pack generated on Windows and WSL2. Served DFlash 2 and a switch to resident experts changed greedy tokens in smoke tests with that pack. [Official NVFP4 pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/blob/main/Qwen4-35B-A3B-NVFP4.basalt)

## Docker image

The Docker workflow builds the Qwen4 and Inkling 2 image and starts the packaged binary. Run the same check from the checkout root with a Linux Docker daemon. [SM86 Docker workflow](https://github.com/djessup/basalt-86/actions/workflows/sm86-docker.yml)

```sh
docker build --build-arg BASALT_CUDA_ARCH=86 --build-arg 'BASALT_MODELS=qwen4exp;inkling2' -t basalt-sm86:ci .
docker run --rm --network none --entrypoint basalt basalt-sm86:ci --version
```

For GPU inference, use a Linux Docker engine with the NVIDIA container runtime or Docker Desktop with WSL2 GPU support. From PowerShell, bind the same HC8 pack read-only and use the fixture and profile packaged in the image.

```powershell
$pack = (Resolve-Path -LiteralPath 'path\to\qwen4-hc8.basalt').Path
$smoke = @'
ids=$(tr -d '\r\n' < data/bench/conv.ids)
exec basalt --model /models/qwen4-hc8.basalt --tokens "$ids" \
    --max-new 4 --max-context 512 --gpu 0 --spec 2 --prefill 64 --kv int8 \
    --mmap-experts --vram-reserve-mib 1024 --ram-reserve-mib 4096 \
    --expert-profile data/profiles/qwen4exp-40x256.prof
'@
docker run --pull never --rm --network none --gpus all `
    --mount "type=bind,source=$pack,target=/models/qwen4-hc8.basalt,readonly" `
    --entrypoint /bin/sh basalt-sm86:ci -ec $smoke
```

On the RTX 3070 Ti, the image identified compute capability 8.6 and emitted `2 417 9009 7610`. Both native candidate archives produced the same token IDs with this pack and fixture.

## Open gates

- Long-context, concurrent request, and mixed-GPU inference.
- End-to-end inference quality with official FP8 packs.

The SM86 candidate uses the upstream AVX2 and AVX-VNNI CPU dispatch on supported hosts.
