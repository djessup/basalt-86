# SM86 candidate builds

The candidate workflow builds Windows and Linux binaries from `main`, runs the CPU suite without requiring AVX-512, and uploads passing archives. The same HC8 Qwen4 smoke prompt generated matching token IDs on native Windows and WSL2 on an RTX 3070 Ti. [SM86 candidate workflow](https://github.com/djessup/basalt-86/actions/workflows/sm86.yml)

## Build locally

Prerequisites include a CUDA 13-compatible driver, CUDA 13 toolkit, Python 3.12+, and the native toolchain for your platform. [Platform requirements](../platforms.md)

On Windows, install Visual Studio 2022 C++ tools and `uv`, then clone the fork. From the checkout root, double-click `Build Basalt-86.cmd` or run it from PowerShell. The launcher sets up x64 MSVC, installs Python packages, and starts fresh when the cached toolchain is incompatible. [Windows build launcher](../../Build%20Basalt-86.cmd)

```powershell
& '.\Build Basalt-86.cmd'
```

For a manual Windows build, use an x64 Visual Studio Developer shell and explicitly select MSVC on the first configure. Use a fresh build directory when changing compilers.

```powershell
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
cmake -S . -B build-sm86-first-run-msvc -G Ninja -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 "-DBASALT_MODELS=qwen4exp;inkling2" -DBUILD_TESTING=ON -DWERROR=OFF -DPython3_EXECUTABLE="$PWD/.venv/Scripts/python.exe"
cmake --build build-sm86-first-run-msvc --parallel 6
ctest --test-dir build-sm86-first-run-msvc -L cpu -LE avx512 --output-on-failure
```

On Linux use the native build tools and `.venv/bin/python`, and omit the two `cl` flags. To use a candidate archive, download it from a passing workflow run, extract its inner archive, and install the Python and CUDA runtime dependencies.

## Smoke test on the RTX 3070 Ti

### HC8 pack

From the checkout or extracted archive on Windows, use a compatible Qwen4-35B-A3B HC8 pack already on disk. The smoke run uses a shipped prompt fixture and requests four generated tokens.

```powershell
$pack = 'path\to\qwen4-hc8.basalt'
$ids = (Get-Content .\data\bench\conv.ids -Raw).Trim()
.\bin\basalt.exe --model $pack --tokens $ids --max-new 4 --max-context 512 --gpu 0 --spec 2 --prefill 64 --kv int8 --mmap-experts --vram-reserve-mib 1024 --ram-reserve-mib 4096 --expert-profile .\data\profiles\qwen4exp-40x256.prof
```

The community Qwen4 HC8 pack used for this test needed normalized metadata because it counted the separate draft block among the main blocks.

### Migrate an older 41-block HC8/MTP pack

Some older Qwen4 packs declare 41 blocks even though their main dense and expert directories contain 40 layers and their MTP drafter is already in separate `mtp/` sections. Create a corrected copy with the offline migrator; it refuses an existing output or a source alias, checks the directory layout and section hashes, and leaves the source untouched.

The supported layout must be unambiguous: the main `dense.index` and `experts.layout` list layers 0 through 39, `meta.tensors` contains trailing block-40 records with at least one explicit `blk.40.nextn.*` marker, and the separate MTP sections are complete. If `qwen4exp.nextn_predict_layers` is present it must equal 1. Any block-40 `dense.index` row must also be explicitly named `blk.40.nextn.*` and match a block-40 metadata record; generic trailing rows and block-40 records pointing outside the source `gguf` section are refused. The tool changes only `meta` and `dense.index`; it preserves every payload section byte-for-byte.

```powershell
python .\tools\convert\migrate_qwen4_legacy.py `
    'path\to\legacy-qwen4-hc8-mtp.basalt' `
    'path\to\legacy-qwen4-hc8-mtp-40-layer.basalt'
```

After the command reports `40 main layers; separate MTP sections preserved and verified`, set `$pack` in the HC8 smoke command below to the new output path and run that command from the checkout root. On the reference HC8/MTP pack, the four-token conversation fixture should produce token IDs `2 417 9009 7610`. The migration validates the container and its tensor directories; only this engine smoke confirms that the specific pack loads and generates on the selected build and GPU.

### Official NVFP4 pack

This pack uses FP8 hyperconnections, so SM86 requires the experimental opt-in. The CLI needs `--spec 2` or higher for this pack. The command below selects the MTP drafter used for the reference smoke test. [Official Qwen4-35B-A3B NVFP4 pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/blob/main/Qwen4-35B-A3B-NVFP4.basalt)

```powershell
$pack = 'path\to\Qwen4-35B-A3B-NVFP4.basalt'
$ids = (Get-Content .\data\bench\conv.ids -Raw).Trim()
.\bin\basalt.exe --model $pack --tokens $ids --max-new 4 --max-context 512 --gpu 0 --spec 2 --prefill 64 --kv int8 --mmap-experts --vram-reserve-mib 1024 --ram-reserve-mib 4096 --expert-profile .\data\profiles\qwen4exp-40x256.prof --exp fp8_pack_sm86=1 --drafter mtp
```

The reference run on the RTX 3070 Ti produced `2 417 12 6330`. The row-scaled FP8 projection passed CPU-reference parity, and the official pack generated on Windows and WSL2.

### Inkling 2 Mini

Inkling 2 Mini is still unqualified on one 8 GiB card: the official MX8 pack's native Windows RTX 3070 Ti attempt needed a 154 MiB KV pool at max-context 1,024 and the final placement check found 0 MiB. It exited before reading model weights or producing token IDs; see the [issue-30 qualification record](execplans/issue-30-inkling2-qualification.md).

### Compare expert placement

To try keeping the experts that spill from VRAM in system RAM, replace `--mmap-experts` with `--resident-experts`. Keep the other options fixed for the comparison. Check `experts live in VRAM` in the startup log for the actual VRAM, RAM and SSD split. Loading experts into RAM can add startup time. [Memory floors](../running.md#memory-floors)

The four-token smoke checks startup and generation. Measure longer runs for performance. Served DFlash 2 and a switch to resident experts changed greedy tokens in previous smoke tests with the official pack. [Served DFlash 2 tracking](https://github.com/djessup/basalt-86/issues/28) · [Expert residency tracking](https://github.com/djessup/basalt-86/issues/29)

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

The WSL2 mapped-alias refusal reproduction and pageable fallback evidence are in [issue-13 qualification](issue-13-wsl2-alias-refusal.md).

## Open gates

- Long-context, concurrent request, and mixed-GPU inference.
- End-to-end inference quality with official FP8 packs.

The SM86 candidate uses the upstream AVX2 and AVX-VNNI CPU dispatch on supported hosts.
