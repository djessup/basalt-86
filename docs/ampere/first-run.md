# First SM86 candidate: Windows / Linux

Status: experimental source integration, not an Ampere-validated release. Build candidate workflow: https://github.com/djessup/basalt-86/actions/workflows/sm86.yml. The workflow compiles SM86 on native Windows and Linux, runs CPU-labelled tests excluding AVX-512, and uploads an archive only when those steps pass. CI has no GPU; passing it does not establish inference correctness.

## Build locally

Prerequisites: CUDA 13-compatible driver and CUDA 13 toolkit, CMake 3.24+, Ninja, Python 3.12+, Visual Studio 2022 C++ tools on Windows (use x64 Native Tools prompt), or the compiler specified in upstream platforms.md on Linux.

From PowerShell in a suitable MSVC environment:

```powershell
git clone --branch feat/sm86-core https://github.com/djessup/basalt-86.git
cd basalt-86
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
cmake -S . -B build-sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 "-DBASALT_MODELS=qwen4exp;inkling2" -DBUILD_TESTING=ON -DWERROR=OFF -DPython3_EXECUTABLE="$PWD/.venv/Scripts/python.exe"
cmake --build build-sm86 --parallel 6
ctest --test-dir build-sm86 -L cpu -LE avx512 --output-on-failure
```

Linux uses the same CMake flags, Python path .venv/bin/python and appropriate installed tools. Alternatively download the candidate artifact from the successful CI job, extract its inner archive, install its Python requirements and CUDA runtime libraries as described in upstream platforms.md. It is not a portable CUDA runtime bundle.

## Initial smoke test

Use one request at a time, a 4096-token context, no vision, drafting disabled, and keep some VRAM spare for the Windows desktop. Start with Inkling 2 Mini as an *unvalidated candidate*; its published pack is approximately 19.6 GB. The Giocom source lineage tested it on two RTX 3060s, not this integrated revision or an 8 GiB card.

```powershell
uvx --from huggingface_hub hf download jesdga/Inkling-2-Mini-Basalt Inkling-2-Mini-NVFP4-MX8.basalt --local-dir models
.\bin\basalt.exe --help
.\bin\basalt.exe serve .\models\Inkling-2-Mini-NVFP4-MX8.basalt --gpu 0 --kv int8 --max-context 4096 --max-running 1 --spec 1 --vram-reserve-mib 1024 --ram-reserve-mib 4096 --port 8080
```

In another PowerShell terminal:

```powershell
$models = Invoke-RestMethod http://127.0.0.1:8080/v1/models
$id = $models.data[0].id
$body = @{ model = $id; messages = @(@{role="user"; content="Reply with exactly: Ampere smoke test"}); max_tokens=64; temperature=0 } | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8080/v1/chat/completions -ContentType "application/json" -Body $body
```

Record the entire startup log and response. Stop if the output is corrupt, the process reports illegal access, a GPU trap or a watchdog timeout. Do not run unattended.

## Qwen4 pack restrictions

The current official Qwen4-35B-A3B NVFP4 pack uses FP8 hyperconnection rows whose Blackwell FP8 mix chain is not ported. This candidate refuses those rows explicitly. A compatible HC8/BF16-based pack is required for the first Qwen smoke test. The older ildargiv Qwen4 pack is a candidate to investigate, not a verified compatible download. Do not bypass the refusal. Some other TMA-only paths are guarded with traps if reached; additional dispatch and parity work is necessary.

## Open gates

- Successful Windows/Linux build and CPU tests.
- SM86 GPU parity and end-to-end correctness, including long contexts.
- Audit static GDN scratch lifetime and verify concurrency before enabling more than one request.
- Support current FP8 hyperconnection packs without approximation, and check remaining TMA-only dispatch paths.
- Run paired performance and quality tests before publishing speed claims.

The default Blackwell build architecture and upstream AVX2/AVX-VNNI/AVX-512 CPU dispatch remain unchanged. The primary host needs no AVX-512. No new AVX-512 features were imported.
