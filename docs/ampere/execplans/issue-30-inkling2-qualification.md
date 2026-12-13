# Qualify Inkling 2 Mini on one 8 GiB SM86 card

This ExecPlan is a living document. Keep Progress, Surprises & Discoveries, Decision Log, and Outcomes & Retrospective current. Follow the repository ExecPlan conventions.

## Purpose / Big Picture

This work will establish whether the official Inkling 2 Mini NVFP4-MX8 pack can load and answer short and extended prompts on the native Windows RTX 3070 Ti with 8 GiB of VRAM. A reviewer should be able to verify the exact pack and engine build, inspect the memory placement, and replay the short request from the recorded command and prompt fixture. These are correctness and capacity checks; they do not support performance claims.

## Progress

- [x] (2026-12-14) Fetched issue #30 and checked the model guide, source, shipped profile, fixtures, and issue-12 build configuration.
- [x] (2026-12-14) Identified the partial pack from the prior failed download, checked its SHA-256, confirmed sample ranges match the pinned public source, and resumed a separate copy under K:/basalt-86-work/out/issue-30.
- [x] (2026-12-14) Completed the resumed copy, verified the exact size and published SHA-256, and moved it to the final pack path without changing the old partial.
- [x] (2026-12-14) Copied the issue-12 engine binary into this worktree and confirmed its SHA-256 matches the independently verified clean build. Inspected its native dependencies and confirmed their runtime paths.
- [x] (2026-12-14) After GPU0 was assigned for #30, attempted the fixed-settings direct short smoke in two fresh processes and saved the raw stdout, stderr and status files externally. Both reached Inkling placement planning, then refused the 154 MiB KV pool; neither completed model weight reads or generated tokens.
- [x] (2026-12-14) Reproduced the initial `generate` command-token parse failure as a CPU-only check, saved its error, and corrected the direct command to the flags-only syntax accepted by this binary.
- [x] (2026-12-14) Checked the existing WSL Ubuntu 24.04 candidate package and Windows/WSL memory headroom. No matching issue-12 Linux binary is available, the candidate lacks CUDA 13 runtime/cuBLAS libraries, and current Windows host memory is below the planned pinned spill plus reserve budget.
- [x] (2026-12-14) Updated first-run documentation with the observed one-card blocker and linked this evidence.
- [ ] Served short requests and normal restart: NOT RUN; the direct model start refuses the KV pool before weight reads or a request can run.
- [ ] Extended-context matrix: NOT RUN; do not repeat a multi-gigabyte pinned spill allocation until the placement accounting and host-memory budget are resolved.

## Surprises & Discoveries

- Issue #30 asks for max-context 512, but src/models/inkling2/model.cpp rejects values below 1,024. The first valid smoke therefore uses 1,024. A 512-token configuration is not part of successful qualification unless the code and model documentation change.
- The plan's original `basalt generate --model ...` command is rejected as `unknown argument: generate`. The help text advertises that syntax in src/program/cli/help.cpp:17, but src/program/cli/startup.cpp:121 only dispatches `serve`; the flags-only `basalt --model ...` form reaches the engine parser. The parser-only reproduction is saved as direct-short-command-compat.stderr.txt and direct-short-command-compat.status.txt.
- Both fixed-settings direct attempts used the corrected flags-only form and exited 1 after reporting that a 1,024-token context needs a 154 MiB INT8 KV pool but has 0 MiB left. The first planned placement was 2,593 experts in RAM (12.58 GiB), 3.02 GiB on-card and 1,004 MiB of prompt staging. The second was 2,398 experts in RAM (11.72 GiB), 3.85 GiB on-card and 972 MiB of staging. Both showed the same KV refusal.
- The planner's `short_now()` in src/models/inkling2/model.cpp:570-572 includes `pool_on(0)` and its VMM margin. `size_pool()` at line 516 reports the final 0 MiB after `load_experts()` is called at lines 654-658. The evidence shows a planned-versus-final VRAM accounting gap; it does not show that the planner omitted KV bytes. No exact cause or code fix is established.
- The two plan lines differ by 0.83 GiB in reported free VRAM (6.17 then 7.00 GiB) with no intervening GPU workload on GPU0; the second planner kept 0.83 GiB more experts on-card, yet both final checks returned 0 MiB for KV. The source of this variation is unknown and should be measured around the allocation stages.
- The short attempts reached the custom expert load path, which pins the planned spill buffer and maps staging before the final `size_pool()` check. The error occurs before queued pack-weight reads and token generation. Host RAM was not sampled during those brief allocations. Later Windows samples ranged from 10.65 to 14.65 GiB available, then stabilized around 13.14-13.22 GiB.
- The requested placement needs about 12.58 GiB for spilled experts plus the 0.86 GiB pinned token embedding and 12 GiB RAM reserve: at least about 25.44 GiB available before additional OS, engine and server overhead. Current Windows host availability is below that lower bound, so further pinned allocations are deferred.
- WSL Ubuntu 24.04 sees a 31 GiB guest with 30 GiB available and GPU0, but its available Linux SM86 package is the older main-80a6fd98f candidate, an ancestor of the issue-12 build. Its `basalt` cannot run because libcudart.so.13, libcublas.so.13 and libcublasLt.so.13 are missing. No dependencies were installed and no WSL inference was run. See K:/basalt-86-work/out/issue-30/wsl-host-memory-check.txt.
- The local file named Inkling-2-Mini-NVFP4-MX8.basalt in the performance-discovery folder is only 5,462,826,688 bytes. Its SHA-256 is F0FF8B40977E89D7337F851E363E8AD7FF4EBCA0950AD81B199CCF7D3B2198E4, not the published pack digest. Its prior report records curl exit 56 while downloading from the same pinned revision. Four 4 KiB ranges sampled at byte offsets 0, 1 GiB, 3 GiB, and 5 GiB match the public file. It remains an incomplete artifact and must never be executed.
- The pinned public file reports 19,606,374,189 bytes and SHA-256 28ec70723feaa037942a02f55b9d5e898276f3e62a3b1fa083745f932a041b99. The repo and Hugging Face metadata identify the source license as Apache-2.0.
- The resumed file matched the exact published SHA and byte count before it was moved into K:/basalt-86-work/out/issue-30/Inkling-2-Mini-NVFP4-MX8.basalt. The original partial is still unchanged.
- The issue-12 build at commit 728f8a272a0e0c2de795d8c671fabd1d98c613a8 has inkling2 enabled, Release mode, CUDA architecture 86, and the profile data/profiles/inkling2-24x128.prof. Its bin/basalt.exe SHA-256 is BD2164780F175BE78776DAC45FFFDA3226759F0DE7588D5E8F16E43315A404D2, matching the independently verified clean build; an identical copy is staged in issue-30/bin/basalt.exe.
- Static inspection of the copied Windows executable lists cublas64_13.dll and cublasLt64_13.dll, MSVC runtime DLLs, and Windows system DLLs. CUDA 13.5 x64 is present on PATH; cuBLAS is under its bin/x64 folder; the MSVC runtimes and nvcuda.dll are present under Windows system/VC redist paths. The corrected model command ran twice; neither run reached pack-weight reads or inference.
- The short prompt fixture data/bench/inkling2/conv.ids contains 38 token IDs. The extended fixture data/bench/inkling2/prefill.ids contains 15,806 token IDs.
- This issue-12 tree has no Python virtual environment. Python 3.12.9 is available as python3 but lacks FastAPI; Python 3.13.1 is available as python and has FastAPI, Uvicorn, and Pydantic installed. If a server run is used, pass --python python explicitly; do not install packages as part of this qualification.

## Decision Log

- Decision: use an issue-30/bin copy of the issue-12 engine binary without rebuilding it. Rationale: its source commit and SHA match the independently verified clean build; the copied file gives the run a local executable while preserving the exact baseline build.
- Decision: require the complete published digest before model execution. Rationale: the pre-existing discovery file is incomplete, and issue #30 requires a publisher-digest check.
- Decision: use max-context 1,024 for the short smoke. Rationale: the Inkling loader rejects max-context below 1,024, despite the issue text asking for 512.
- Decision: use one GPU, an explicit shipped Inkling expert profile, INT8 KV, one running slot, and fixed reserve values for the initial smoke. Rationale: these keep the 8 GiB placement and host-memory use inspectable. Record the actual placement reported by the engine instead of inferring it from the command.
- Decision: remove the undocumented `generate` token from the command after the binary rejected it before CUDA. The flags-only command matches the current parser.
- Decision: stop after two identical fixed-settings placement failures. Rationale: both post-load checks refused the minimum 1,024-token KV pool, and current host memory cannot preserve the requested 12 GiB reserve beside the planned spill.
- Decision: leave the served and extended rows NOT RUN and release GPU0. Rationale: neither can establish a completion after the direct start refusal; another start would pin multi-gigabyte spill memory without clearing the accounting gap or host-memory limit.

## Outcomes & Retrospective

The official pack remains at the external output path with its pinned 19,606,374,189-byte size and SHA-256 28ec70723feaa037942a02f55b9d5e898276f3e62a3b1fa083745f932a041b99. The issue-12 binary at commit 728f8a272a0e0c2de795d8c671fabd1d98c613a8 and the staged copy both have SHA-256 BD2164780F175BE78776DAC45FFFDA3226759F0DE7588D5E8F16E43315A404D2. The official short configuration was attempted twice on the RTX 3070 Ti (GPU 0), CUDA driver/runtime 13.5/13.5, 200 W limit, INT8 KV, spec 2, one slot, max-context 1,024, and the shipped profile. Both runs exited 1 with: `inkling2: --max-context 1024 with 1 slot needs a KV pool of 154 MiB on CUDA0; 0 MiB are left beside the weights and the slots' own buffers (about 0 positions)`. The model did not read its queued weight data or emit token IDs or text.

Raw stdout, stderr and status files are in the external issue-30 output directory: preflight.txt; direct-short-command-compat.stdout.txt, direct-short-command-compat.stderr.txt, direct-short-command-compat.status.txt; direct-short-1.stdout.txt, direct-short-1.stderr.txt, direct-short-1.status.txt; direct-short-2.stdout.txt, direct-short-2.stderr.txt, direct-short-2.status.txt; and wsl-host-memory-check.txt. GPU0 was released with 4 MiB in use and 0% utilization. The two plan-level free-memory values differed by 0.83 GiB; record this unexplained spread in any follow-up.

Sanitized verbatim excerpts copied from `direct-short-1.stderr.txt` and `direct-short-2.stderr.txt` in the external `out/issue-30` directory. The selected lines contain no personal paths or process identifiers.

Run 1:

    basalt inkling2: card plan: 6.17 GiB free; experts 14.62 GiB, the slots' own 0.02 GiB (21.3 MiB each), shared and spare 2.96 GiB, the least pool 0.15 GiB
    basalt inkling2: experts: 2593 of 3072 in RAM (12.58 GiB, the least routed by the profile), 3.02 GiB on the card with 1004 MiB of prompt staging, so --max-context 1024 fits
    basalt: error: inkling2: --max-context 1024 with 1 slot needs a KV pool of 154 MiB on CUDA0; 0 MiB are left beside the weights and the slots' own buffers (about 0 positions)

Run 2:

    basalt inkling2: card plan: 7.00 GiB free; experts 14.62 GiB, the slots' own 0.02 GiB (21.3 MiB each), shared and spare 2.96 GiB, the least pool 0.15 GiB
    basalt inkling2: experts: 2398 of 3072 in RAM (11.72 GiB, the least routed by the profile), 3.85 GiB on the card with 972 MiB of prompt staging, so --max-context 1024 fits
    basalt: error: inkling2: --max-context 1024 with 1 slot needs a KV pool of 154 MiB on CUDA0; 0 MiB are left beside the weights and the slots' own buffers (about 0 positions)

Issue #30 explicitly accepts the first actionable failure as a blocked outcome if its log and minimum fix or hardware requirement are tracked. That evidence is now recorded, but this is not a successful qualification: no cold completion, repeat completion, served request, restart, token ID, or extended prompt was observed. See the [sizing follow-up plan](issue-30-inkling2-sizing-follow-up.md). No source fix, performance claim, parity claim, or commit is part of this qualification.

## Context and Orientation

The model implementation is under src/models/inkling2. Its model loader in src/models/inkling2/model.cpp validates the requested context before allocating the session. The model guide docs/models/inkling2.md describes the pack and memory behavior. On one card, its weights include approximately 1.10 GiB of dense tensors, 14.71 GiB of experts, and 0.48 GiB of drafter weights; therefore the 8 GiB run depends on the supported expert spill path and host RAM. Record the actual VRAM, RAM, and file-backed placement from startup output.

The issue-30 worktree is at commit 728f8a272a0e0c2de795d8c671fabd1d98c613a8. The identical built engine is staged at bin/basalt.exe. Its Inkling profile and fixtures are under data/profiles and data/bench/inkling2.

The pack is pinned to Hugging Face revision 9a5ef396a53796613dac88d671324d4d987e349c at https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/tree/9a5ef396a53796613dac88d671324d4d987e349c. Store the verified copy in the external issue-30 output directory as Inkling-2-Mini-NVFP4-MX8.basalt. Keep any transfer-in-progress in a separate .part file, retain the old partial unchanged, and do not start the model until the final file size and SHA match the pinned artifact.

## Plan of Work

The range-resumed transfer is complete. The final file at K:/basalt-86-work/out/issue-30/Inkling-2-Mini-NVFP4-MX8.basalt is 19,606,374,189 bytes and has SHA-256 28ec70723feaa037942a02f55b9d5e898276f3e62a3b1fa083745f932a041b99. The earlier partial remains untouched.

Before inference, check that the issue-12 GPU0 run has finished, record the 3070 Ti model, driver, power limit, free VRAM, host RAM, source commit, binary hash, pack digest, context, KV format, speculation setting, and profile. Use only GPU 0 for this issue. Do not run a timing comparison.

Run the short direct-engine smoke twice in separate processes using the 38-token Inkling conversation fixture. Then use the server path for two identical short chat requests in one process and repeat after a normal server restart. Finally, scale the context through the extended-prompt matrix. Save stdout, stderr, returned text, generated token IDs where available, and the model's placement and SSD-read lines under K:/basalt-86-work/out/issue-30, never in the source tree.

## Exact Validation Matrix

The fixed settings for the initial one-card checks are GPU 0, INT8 KV, speculation window 2, the shipped Inkling profile, a 1,024 MiB VRAM reserve, a 12,288 MiB RAM reserve, and one running slot. Leave the model's normal expert placement behavior enabled; do not force a file-only or alternate kernel path.

| Stage | Input and context | Repetitions | Acceptance evidence |
| --- | --- | --- | --- |
| Artifact preflight | The pinned 19,606,374,189-byte pack | One hash check | SHA-256 exactly matches 28ec70723feaa037942a02f55b9d5e898276f3e62a3b1fa083745f932a041b99 before execution. |
| Short engine smoke | data/bench/inkling2/conv.ids, 38 prompt IDs, max-context 1,024, max-new 32 | Two fresh engine processes | Both finish successfully and emit generated T token-ID lines; greedy token IDs match; startup identifies CUDA 0 and actual VRAM/RAM/file placement; no invalid memory access, missing expert, or unexplained SSD read. |
| Short served request | Text prompt: What is 9 plus 7? Answer with the sum only. max-context 2,048 to leave room for the chat template and answer, max_tokens 1,024, temperature 0, reasoning_effort none | Two identical requests, then one request after graceful server restart | Each returns nonempty text, the HTTP request succeeds, the server stops and restarts normally, and logs show the configured card, context, expert placement, and any SSD reads. |
| Extended context | First try data/bench/inkling2/prefill.ids, 15,806 prompt IDs, max-context 16,384, max-new 32 | One run after the short checks pass | The request completes, or the first refusal/resource error is captured verbatim. Do not report a context as supported from load success alone. |
| Context fallback | If 16,384 does not fit, retry 8,192 with the first 7,168 fixture IDs; then 4,096 with the first 3,072 IDs if needed | One run per lower context until one passes or the 4,096 attempt fails | Record the largest completed prompt/context pair and the exact next failure. Do not extrapolate beyond a completed request. |

The direct-engine command, run from the issue-12 worktree, is (the `generate` token shown in help is rejected by the binary):

    $pack = (Resolve-Path -LiteralPath '..\out\issue-30\Inkling-2-Mini-NVFP4-MX8.basalt').Path
    $profile = '.\data\profiles\inkling2-24x128.prof'
    .\bin\basalt.exe --model $pack --tokens-file '.\data\bench\inkling2\conv.ids' --max-new 32 --max-context 1024 --gpu 0 --kv int8 --spec 2 --expert-profile $profile --vram-reserve-mib 1024 --ram-reserve-mib 12288

Use the same command for the second cold process. For the extended request, replace the token file and max-context with the matrix row values; keep the remaining settings fixed.

For the served request, write this v2 config under the external output directory. The 2,048-token context gives the serialized chat prompt and answer room while staying at a short context. The issue-12 profile path is absolute so the config resolves the same file regardless of its working directory:

    {
      "version": 2,
      "models": [{
        "model": "K:\\basalt-86-work\\out\\issue-30\\Inkling-2-Mini-NVFP4-MX8.basalt",
        "alias": "inkling2-issue30",
        "gpu": "0",
        "max-context": 2048,
        "kv": "int8",
        "spec": 2,
        "vision": "off",
        "max-running": 1
      }],
      "engine": {
        "expert-profile": "K:\\basalt-86-work\\issue-12\\data\\profiles\\inkling2-24x128.prof",
        "vram-reserve-mib": 1024,
        "ram-reserve-mib": 12288
      },
      "server": { "host": "127.0.0.1", "port": 18770 }
    }

From the issue-12 tree, start:

    .\bin\basalt.exe serve --config 'K:\basalt-86-work\out\issue-30\inkling2-smoke.json' --python python

Post the same JSON body twice to http://127.0.0.1:18770/v1/chat/completions with model inkling2-issue30, the prompt above, temperature 0, max_tokens 1,024, and reasoning_effort none. Confirm the response body is nonempty. Stop the process normally, start the same command again, and repeat once. Do not install Python dependencies; the selected Python runtime already has the server modules.

## Concrete Steps

Working directories are explicit because the engine runs beside the source tree and reads its profile and fixtures by relative path.

1. In PowerShell, complete the resumed download only at K:/basalt-86-work/out/issue-30/Inkling-2-Mini-NVFP4-MX8.basalt.part. The immutable source URL is https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/resolve/9a5ef396a53796613dac88d671324d4d987e349c/Inkling-2-Mini-NVFP4-MX8.basalt:

       curl.exe --fail --location --continue-at - --retry 2 --connect-timeout 25 --max-time 1500 --silent --show-error --output 'K:\basalt-86-work\out\issue-30\Inkling-2-Mini-NVFP4-MX8.basalt.part' 'https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/resolve/9a5ef396a53796613dac88d671324d4d987e349c/Inkling-2-Mini-NVFP4-MX8.basalt'

   After curl exits, check the exact byte count and use Get-FileHash -Algorithm SHA256. The file must be exactly 19,606,374,189 bytes with SHA-256 28ec70723feaa037942a02f55b9d5e898276f3e62a3b1fa083745f932a041b99 before moving it to the final .basalt path. If curl reports a connection reset, confirm its process exited and rerun the same resume command. Never use --continue-at on the original partial in the discovery folder.
2. From K:/basalt-86-work/issue-12, run the short engine smoke twice, saving each raw log under the external output directory.
3. If Python server dependencies remain available, write the v2 smoke config under the external output directory, start the server with the explicit Python command above, send two identical chat requests, stop normally, and repeat after restart.
4. After both short checks pass, run the extended-context rows in order. Stop at the first passing usable context if higher attempts fail, recording the exact error and placement.
5. Update Progress, Surprises & Discoveries, and Outcomes with hashes, commands, run outcomes, placement, errors, and links or paths to raw logs. Mark every unexecuted row NOT RUN.

## Validation and Acceptance

This is model qualification, not a kernel change. Do not claim kernel parity, quality-suite coverage, or performance gain from these runs. Acceptance for this issue requires the verified published pack, a cold short completion and a repeat completion on the RTX 3070 Ti, a normal restart or cancellation path, and at least one extended prompt attempt with the actual usable context recorded. A failed extended attempt is useful only if its first actionable error and the last context that completed are captured.

Every run record must include the source commit, engine SHA-256, pack SHA-256, Windows and CUDA driver versions, GPU name and free VRAM, system RAM, profile path, context, KV format, speculation setting, exact fixture and input-token count, completed output-token count, actual expert placement, SSD reads, raw stdout/stderr, and whether the run was cold or warm. Do not combine rows from different builds or packs.

## Idempotence and Recovery

The verified pack output is outside the repository. Never overwrite an existing final pack or the prior partial; resume only to a new .part file and validate it before an atomic rename. A failed digest leaves the candidate quarantined and unexecuted. Engine runs are read-only with respect to the model pack; save their logs under unique names. If a context fails for capacity, lower only the context for the next matrix row. If the GPU0 slot is unavailable, wait for the owner to release it rather than moving the test to another card.

## Artifacts and Notes

Expected external artifacts are the verified pack, the smoke config, direct-engine and server logs, prompt fixture counts, and the final matrix results. No generated report or model file belongs in the source tree. The older 5.46 GB partial remains at its original path and is not a runnable model.

## Interfaces and Dependencies

Use the issue-12 build's basalt.exe for engine generation and server startup, with the issue-12 data/profiles/inkling2-24x128.prof profile. Use the source-tree fixtures data/bench/inkling2/conv.ids and data/bench/inkling2/prefill.ids. The server path requires Python with FastAPI, Uvicorn, and Pydantic; on this machine, pass --python python to select Python 3.13.1, because python3 resolves to Python 3.12.9 without FastAPI. The model's minimum context is 1,024 tokens.

Revision note (2026-12-14): Replaced the second-run summary with concise, verbatim stderr excerpts for both starts, preserving the measured placement difference and identical KV refusal. The excerpts omit absolute paths and process identifiers.
