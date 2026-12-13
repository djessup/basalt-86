# Isolate cluster-free GDN scratch

This is a living ExecPlan. Keep `Progress`, `Surprises & Discoveries`, `Decision Log`, and `Outcomes & Retrospective` current at every handoff. The repository-wide ExecPlan instructions are in `~/.codex/PLANS.md`; the fork scope and required validation rules are in `docs/ampere/engineering.md` and `docs/ampere/validation.md`.

## Purpose / Big Picture

On supported SM86 GPUs, independent inference requests can execute GDN recurrence work at the same time without overwriting one another's intermediate values. Segmented recurrence can process up to the public 256-row batch limit and wider value-head counts, provided its caller supplies enough scratch. CUDA Graph capture remains safe because all scratch is allocated by the model or verifier before capture; the recurrence wrappers do not allocate memory. A user can observe the change by running the SM86 GDN parity tests, including concurrent streams with graph replay, and by completing a small concurrent server smoke with a local model pack.

## Progress

- [x] (2026-12-13 08:20 +11) Read the issue, fork scope, patch manifest, validation protocol, upstream contribution rules, and the GDN wrapper and production caller implementations.
- [x] (2026-12-13 08:20 +11) Choose per-invocation caller-owned scratch and reuse already allocated model/verifier buffers; preserve the Blackwell cluster implementation.
- [x] (2026-12-13 08:22 +11) Remove the process-wide SM86 device buffers and require explicit scratch capacities on the cluster-free wrapper paths.
- [x] (2026-12-13 08:23 +11) Migrate every production wrapper caller to pass preallocated output and, for segmented recurrence, gates scratch with its actual capacity.
- [x] (2026-12-13 08:23 +11) Audit production call sites, allocation sizes, and preserved Blackwell dispatch; `git diff --check` is clean.
- [x] (2026-12-13 08:49 +11) Migrate test callers and build the issue worktree plus five focused parity targets; the SM86 tests passed on the RTX 3060 (GPU 1, exposed as CUDA device 0) after confirming it was idle.
- [x] (2026-12-13 08:55 +11) Build affected SM120 kernel, Qwen4 engine and parity targets; compile the changed dense forward translation unit with the same MSVC/CUDA flags because this build tree excludes the dense model.
- [x] (2026-12-13 09:05 +11) Complete the controlled two-slot server smoke and serial baseline comparison on the RTX 3070 Ti, using the local HC8 pack and an unmodified 58063618 baseline.
- [x] (2026-12-13) Recheck the candidate revision, baseline provenance, retained CTest log and current diff status. No source or test files were changed during this final review; no commit was created as part of it.

## Surprises & Discoveries

- Observation: The dense batch path already uses model-owned `WindowScratch::y` and `WindowScratch::gab` and calls the lower-level split functions directly. It does not use the wrapper that previously acquired the process-wide buffers.
  Evidence: `src/dense/forward.cpp`, `batch_gdn` calls `dec_gdn_gates` and `dec_gdn_rec_seg_split` with `b.y` and `b.gab`.
- Observation: The production wrapper callers are in dense single-window forward and the Qwen4 verifier. Both already own buffers sized for the active row count, so the fix can avoid new allocation and remain safe during capture.
  Evidence: `WindowScratch::y` is allocated for `Model::rows * value_width`; verifier `y_` and `gab_` are allocated in `src/models/qwen4exp/decode/verify/lifecycle.cpp` for its window capacity.
- Observation: A raw pointer equality such as `o == y` does not prove how many floats the allocation contains. Each cluster-free wrapper call therefore needs an explicit capacity, even when output and scratch alias.
  Evidence: The required output geometry is `rows * 128 * mapped_heads`; a caller can pass an aliased pointer whose allocation is smaller unless capacity is checked.
- Observation: The cluster-free dense path needs a 32-row shared-memory specialization only for the 5120-wide geometry, and its shared state exceeds the default static shared-memory limit.
  Evidence: `RecSmem<20, 32, true>` is 59,648 bytes; the RTX 3060 reports a 99 KiB opt-in per-block limit. `dec_gdn_parity` exercised the 32-row 5120-wide path and reported CPU maximum relative error `7.27732892e-07`.
- Observation: The dynamic shared-memory opt-in must be initialized without a process-wide data race and separately on each active device.
  Evidence: The split32 launcher now tracks opt-in with `std::atomic<bool>[64]` indexed by `cudaGetDevice`; the SM120 incremental build compiled `gdn_window.cu` successfully. The SM86 parity run covers the runtime path.
- Observation: The sandbox denied the default model cache/log directory before the first model load; redirecting `USERPROFILE` for the server process to a unique writable temporary workspace directory allowed the smoke to run. The temporary cache and logs were removed after shutdown, and no persistent configuration or GPU settings changed.
- Observation: Greedy text differed between solo and two-slot responses and between duplicate concurrent trials on both the issue build and the unmodified 58063618 baseline. Every response was coherent and on-topic, and the 48-token outputs ended with `finish_reason=length`; no malformed or obviously corrupted output appeared. The client barrier did not force server admission order, so exact per-trial concurrent output equality across builds is not claimed.
  Evidence: Both builds matched exactly for each prompt when run serially. Solo-versus-concurrent and repeated concurrent text differed on both builds, including the baseline, so the smoke does not attribute that variation to the candidate change.
- Limitation: The multi-stream stress tests establish output parity for separate workspaces and successful CUDA Graph replay after warm-up; they do not establish that the GPU executed the tested kernels at the same time. No profiler trace or overlap measurement was collected.

## Decision Log

- Decision: Replace global SM86 scratch with per-call metadata in `DecRecWorkspace`, while keeping the scratch pointer in the existing `DecRecArgs::o` field.
  Rationale: This lets current model-owned buffers serve as scratch, avoids allocating inside captured regions, and keeps each concurrent invocation independent.
  Date/Author: 2026-12-13 / Codex.
- Decision: Require the caller to state the O scratch capacity and, for segmented recurrence, the gates scratch pointer and capacity. Do not infer capacity from `o == y`.
  Rationale: Pointer aliasing does not establish allocation size; an inferred size could hide an overflow or a missing caller migration.
  Date/Author: 2026-12-13 / Codex.
- Decision: Leave the Blackwell cluster kernels and their dispatch intact; only the `DM_REC_NO_CLUSTERS` branch consumes the new workspace.
  Rationale: The fork requires preserving the upstream Blackwell behavior and the workspace is only needed by the cluster-free fallback.
  Date/Author: 2026-12-13 / Codex.
- Decision: Make the split32 dynamic shared-memory opt-in atomic and per device.
  Rationale: Multiple serving threads can make the first wide call together, and an opt-in recorded for one GPU must not suppress initialization on another GPU.
  Date/Author: 2026-12-13 / Codex.
- Decision: Treat the two-slot server check as a concurrent completion and no-error smoke; compare seeded serial outputs between builds, but do not require exact output equality across solo and batched execution.
  Rationale: The same serial requests matched exactly across the candidate and baseline, while the baseline reproduced the concurrent text variation seen on the candidate.
  Date/Author: 2026-12-13 / Codex.

## Outcomes & Retrospective

The production implementation removes the two process-wide SM86 arrays, validates caller-declared O and gates capacities, and makes the 32-row split kernel's dynamic shared-memory opt-in thread-safe and per device. Dense single-window and verifier wrappers reuse buffers allocated before graph capture. The SM86 issue build and all five focused parity tests passed on an idle RTX 3060; the wide 32-row dense geometry matched its CPU reference within `7.28e-7` maximum relative error, while the concurrent stream and graph tests were bitwise identical to their serial references through 256 rows and 80 value heads. The SM120 incremental build and separate dense-forward compile also succeeded. The detailed CTest output remains in `build-sm86/Testing/Temporary/LastTest.log`.

The controlled Windows server check used candidate binary SHA256 `FE64A76D063CD6E7FE0F7C8F27F475D17BCFE72B63FF4EFD52359D075BC38302` built from candidate source HEAD `4fdb4a1c1b28bd3703576b035333a24e6566330f` (parent `58063618f1995f40bf0ada4b50dc41442cfe9032`), and baseline binary SHA256 `9FE39C0F6DC7129ECC0762B316131530903602B8D2D46646ACA526C64EAC9B24` built from the unmodified baseline source `58063618f1995f40bf0ada4b50dc41442cfe9032`. The SHA256 values were checked against the candidate and baseline executables in their respective worktrees. Both used the 36,144,750,004-byte community-normalized HC8 pack at `<run-artifacts>/sm86/qwen4-community-normalized.basalt`, SHA256 `7AD1C82F55B9DCCA4DCCD01B83170FB631F5D1B541E5316A00B7B8E2789E0187`, `data/profiles/qwen4exp-40x256.prof`, the RTX 3070 Ti (GPU 0, SM86, 200 W power limit), `--max-running 2`, `--max-context 512`, `--kv int8`, `--mmap-experts`, `--prefill 64`, `--spec 2`, `--prompt-cache 0`, `--seed 42`, `--request-lines`, and `--totals-file none`. The exact serving command and request bodies are recorded under Concrete Steps.

For each binary, `GET /health` returned HTTP 200 with `loaded=true`, and `/v1/status` reported two serving slots. Each build completed two serial requests and two pairs of concurrent requests: all twelve responses returned HTTP 200 with a non-empty choice, 48 completion tokens, `finish_reason=length`, and `cached_tokens=0`. `/metrics` observed `active=2`, `total=2`, `queue_depth=0` in 22 and 20 samples for the candidate's concurrent trials and 22 and 19 samples for the baseline's. Candidate and baseline serial outputs matched exactly for both prompts. Solo-versus-concurrent text and duplicate concurrent text differed on both builds. All outputs were coherent, and neither server emitted a CUDA or GDN error. This was a correctness smoke, not a performance measurement. Both servers were stopped with Ctrl+C, port 8093 was released, GPU 0 returned to 0% utilization and 0 MiB, and the temporary profile/cache directories were removed. The temporary HTTP transcript and per-sample metrics were not retained; the pass counts and observations here are the contemporaneous summary, not a replayable raw request artifact.

Final read-only review is complete. `git diff --check` returned no errors. Candidate source provenance is the local issue revision `4fdb4a1c1b28bd3703576b035333a24e6566330f`, based on the exact unmodified baseline revision `58063618f1995f40bf0ada4b50dc41442cfe9032`. The current worktree also contains sibling-owned CMake and issue-test edits; they were left untouched. No new commit was made during this plan update.

Limits: these checks did not measure throughput, the 100-request stability gate, the full quality suite, or actual simultaneous kernel execution. Those items remain NOT RUN. The server smoke only establishes that the tested two-slot requests completed without reported CUDA/GDN errors; it does not prove concurrent outputs are identical or deterministic.

## Context and Orientation

Issue #22 in `djessup/basalt-86` describes two fixed process-wide device arrays in `src/kernels/cuda/gdn_window.cu`. Those arrays are shared by all requests on a GPU, so concurrent streams can overwrite the same recurrence output and gates. They also only cover 32 rows and 64 value heads, while the segmented API in `include/basalt/kernels/gdn_window.hpp` permits 256 rows.

GDN means gated delta network, the stateful recurrence used by Qwen4. The SM86 implementation splits its work into CUDA kernels: an O scratch array holds the raw recurrence values until a later normalization kernel consumes them, and the segmented wrapper additionally needs gates scratch. A CUDA Graph records kernel launches and replays them later, so every pointer it records must already be valid and must not be shared with work that can run at the same time.

`DecRecArgs` contains the recurrence inputs and the existing `o` pointer. `DecRecWorkspace` carries the caller's declared float capacities and, for segmented calls, the gates scratch pointer. Dense inference owns `WindowScratch` in `src/dense/internal.hpp`; the verifier owns its row buffers in `src/models/qwen4exp/decode/verify/lifecycle.cpp`. The wrapper APIs live in `include/basalt/kernels/gdn_window.hpp`, and the cluster-free wrapper implementations live in `src/kernels/cuda/gdn_window.cu`.

## Plan of Work

Keep scratch ownership at the call site. The dense single-window caller uses its existing output buffer as O scratch and declares capacity for every model row. The verifier uses its existing `y_` buffer for O and `gab_` for segmented gates, sized to the verifier's active row count. The dense batch path already passes its own `y` and `gab` directly to the split functions and needs no new allocation.

In `gdn_window.cu`, remove the fixed `__device__` arrays and their symbol-address helpers. For SM86 `dec_gdn_rec`, validate the O pointer and capacity against `n_tok * 128 * mapped_heads(a)` before queuing work. For `dec_gdn_rec_seg`, validate O against `n_rows * 128 * h_v`, validate gates against `2 * n_rows * h_v`, then use only those caller buffers. Keep the `#if !DM_REC_NO_CLUSTERS` launch branch unchanged apart from accepting and ignoring the workspace argument.

Migrate production calls in `src/dense/forward.cpp` and `src/models/qwen4exp/decode/verify/record_gdn.cpp`. Migrate all test calls that exercise the cluster-free wrappers, including segmented tests, using separate buffers for overlapping invocations. Add or retain a GPU parity case that runs segmented and non-segmented recurrence concurrently on separate streams, replays a captured graph, and covers more than 32 rows and more than 64 value heads.

## Concrete Steps

Run repository commands from `<issue-worktree>` in PowerShell. Inspect the current worktree before each change so another contributor's shared edits are preserved. The SM86 build directory already present in the worktree is `build-sm86`.

After production and test sources are stable, build the engine and focused GPU tests from PowerShell with:

    cmd.exe /d /s /c '"<vsdevcmd-path>\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build build-sm86 --target basalt gdn_sm86_stream_graph_parity gdn_sm86_stream_graph_wide_parity gdn_sm86_stream_graph_max_rows_parity gdn_seg_split_parity dec_gdn_parity --parallel 8'

Select the idle RTX 3060 with `$env:CUDA_VISIBLE_DEVICES='1'` in PowerShell, then run:

    ctest --test-dir build-sm86 --output-on-failure -R '^(gdn_sm86[^;]*|gdn_seg_split_parity|dec_gdn_parity)$'

Run on an SM86 GPU; on other architectures the SM86-specific test is expected to report skipped, not pass.

For the SM120 object and parity build, use the existing `build-sm120` configuration and target only `kernels`, `model_qwen4exp_engine`, `gdn_seg_split_parity`, `gdn_sm86_stream_graph_parity`, `gdn_sm86_stream_graph_wide_parity`, `gdn_sm86_stream_graph_max_rows_parity`, `dec_gdn_parity`, `gdn_head_split_parity`, and `mid_chain_parity`. This tree is configured with `BASALT_MODELS=qwen4exp`, so it has no `dense` target. Compile `src/dense/forward.cpp` separately with the build's MSVC 14.44, CUDA 13.5 include paths, `/std:c++20`, and `BASALT_CUDA_CC=120`, sending the object to `%TEMP%`.

Before a server smoke, inspect current GPU processes and free VRAM with `nvidia-smi`; do not start if another workload is active on the selected card. Coordinate distinct cards with the parity-test owner. From the checkout root, the community-normalized HC8 pack was `<run-artifacts>\sm86\qwen4-community-normalized.basalt`, and the candidate engine was `bin\basalt.exe`. The pack was 36,144,750,004 bytes. The controlled run used GPU 0 with two slots and short context.

For a controlled smoke, set `USERPROFILE` only in the server process to a unique writable temporary directory under `<run-artifacts>\issue22\profile\<run-id>`. From the issue worktree, start the candidate executable with:

    .\bin\basalt.exe serve --model <run-artifacts>\sm86\qwen4-community-normalized.basalt --alias issue22-controlled --host 127.0.0.1 --port 8093 --gpu 0 --max-running 2 --max-context 512 --kv int8 --mmap-experts --prefill 64 --spec 2 --vram-reserve-mib 1024 --ram-reserve-mib 4096 --expert-profile .\data\profiles\qwen4exp-40x256.prof --prompt-cache 0 --seed 42 --request-lines --totals-file none

Use the same options and working directory with the baseline executable built from source revision `58063618f1995f40bf0ada4b50dc41442cfe9032`. Wait for `GET /health` to return HTTP 200 and `loaded=true`. Then send each request body once serially and twice as a simultaneous A/B pair, using a client-side barrier and polling `/metrics` for the active-slot count:

    {"model":"issue22-controlled","messages":[{"role":"user","content":"Explain briefly how a lighthouse helps ships at night. Use two complete sentences and no list."}],"temperature":0,"seed":42,"reasoning_effort":"none","max_tokens":48}
    {"model":"issue22-controlled","messages":[{"role":"user","content":"Explain briefly how roots help plants during dry weather. Use two complete sentences and no list."}],"temperature":0,"seed":42,"reasoning_effort":"none","max_tokens":48}

Confirm both HTTP 200 responses contain a non-empty choice, `/v1/status` reports two serving slots, and `/metrics` observes two active slots with no queue. Compare serial and concurrent text, but record exact output equality only where measured; a client barrier does not control server admission order. Stop the server with Ctrl+C. Keep this a correctness smoke, not a speed measurement, and do not alter persistent GPU profiles or power settings.

The completed SM86 run used the RTX 3060 (28 SMs, 2 MiB L2, 99 KiB opt-in shared memory), selected as GPU 1 with `CUDA_VISIBLE_DEVICES=1`. All five tests passed: `gdn_seg_split_parity`, `gdn_sm86_stream_graph_parity`, `gdn_sm86_stream_graph_wide_parity`, `gdn_sm86_stream_graph_max_rows_parity`, and `dec_gdn_parity`. The segmented graph cases matched bitwise at 48 and 256 rows, including 80 value heads; `dec_gdn_parity` reported `tree 32 dense geometry CPU max relative error 7.27732892e-07`. These tests replay graphs after warm-up and establish result parity, not actual simultaneous kernel overlap. The SM120 incremental build completed all 76 Ninja steps for the listed targets; the separately compiled `src/dense/forward.cpp` succeeded with existing alignment warnings and C4244 at line 1499. Final diff, provenance and test-status review is complete as described in Outcomes & Retrospective.

## Validation and Acceptance

The source-inspection gate is that no `g_sm86_o_scratch`, `g_sm86_g_scratch`, symbol-address helper, or global scratch accessor remains, and every production call to either wrapper supplies a capacity backed by an allocation that survives queued work and capture. The change must preserve the Blackwell `dec_gdn_rec` and `dec_gdn_rec_seg` kernel launches.

The correctness gate is exact parity against the existing reference and split paths for the current test geometries, including more than 32 rows and more than 64 value heads. The concurrency gate is that separate streams with distinct workspaces match their serial references and captured graph replay completes. The server gate is that two concurrent requests finish on the issue binary with the local pack. Any gate not run must be reported as NOT RUN.

## Idempotence and Recovery

Repeated builds and test invocations are safe. Scratch buffers must be allocated during existing model/verifier initialization and live until all queued kernels that use them finish. Never allocate or free scratch inside a captured call. If capacity validation rejects a call, identify that call site and correct its allocation or declared bound; do not restore shared global scratch or guess a capacity. If the GPU is busy, postpone hardware validation and report it as not run rather than interrupting another workload.

## Artifacts and Notes

The intended code changes are confined to the public GDN wrapper header, its CUDA implementation, existing production callers, and focused test registration and code. The issue is `https://github.com/djessup/basalt-86/issues/22`. The accepted design uses each invocation's existing owner-managed buffers; it does not introduce a scratch allocator or a runtime setting. The SM86 build and parity evidence is recorded above; the SM120 build avoided the `bin/basalt.exe` target, and the dense translation unit was compiled to `%TEMP%`.

## Interfaces and Dependencies

The final public interface retains the output pointer in `DecRecArgs::o` and declares capacities through `DecRecWorkspace`:

    struct DecRecWorkspace {
        size_t o_floats;
        float* gates_scratch;
        size_t gates_scratch_floats;
    };

    void dec_gdn_rec(const DecRecArgs&, int n_tok, void* stream, DecRecWorkspace workspace = {});
    void dec_gdn_rec_seg(const DecRecArgs&, const SegRow*, size_t state_off, int n_rows, int max_n, void* stream,
                         const SegDst* dst = nullptr, size_t off_c = 0, size_t off_hv = 0,
                         DecRecWorkspace workspace = {});

For `dec_gdn_rec`, `o_floats` must be at least `n_tok * 128 * mapped_heads(a)`. For `dec_gdn_rec_seg`, `o_floats` must be at least `n_rows * 128 * a.h_v`, and `gates_scratch_floats` must be at least `2 * n_rows * a.h_v`. `gates_scratch` stores all alpha rows followed by all beta rows. The Blackwell cluster path does not consume these workspace fields.

Plan update (2026-12-13): Final review recorded candidate source `4fdb4a1c1b28bd3703576b035333a24e6566330f` and baseline `58063618f1995f40bf0ada4b50dc41442cfe9032`, corrected the binary provenance, and replaced machine-specific absolute paths with placeholders. The five focused SM86 tests and SM120 build remain PASS as recorded above. The 3070 Ti server smoke completed on both binaries; serial text matched across builds, while concurrent text varied on both, including the baseline. The plan now records that stream stress and warm graph replay do not demonstrate simultaneous kernel execution, and that raw HTTP/per-sample metrics logs were not retained. No new commit was made. Final review is complete; performance, 100-request stability, full quality, and kernel-overlap measurements remain NOT RUN.
