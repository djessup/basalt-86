# Inkling 2 Mini 8 GiB sizing follow-up

This is the minimum follow-up for issue #30. It records the unresolved start-budget gap separately from the qualification result. No source fix has been made.

## Evidence

- Source: `728f8a272a0e0c2de795d8c671fabd1d98c613a8`; Windows engine SHA-256 `BD2164780F175BE78776DAC45FFFDA3226759F0DE7588D5E8F16E43315A404D2`.
- Pack SHA-256 `28ec70723feaa037942a02f55b9d5e898276f3e62a3b1fa083745f932a041b99`.
- Fixed configuration: GPU 0 RTX 3070 Ti, 1,024 context, INT8 KV, spec 2, one slot, shipped `inkling2-24x128.prof`, 1,024 MiB VRAM reserve, 12,288 MiB RAM reserve.
- Two fresh direct starts reached the expert spill plan and then exited with a 154 MiB KV-pool requirement and 0 MiB available. Raw logs are in `K:/basalt-86-work/out/issue-30`.
- `src/models/inkling2/model.cpp` includes the pool and VMM margin in `short_now()` before `plan_spill()`. The final `size_pool()` check runs after `load_experts()` and refuses the start. The observed failure is a planned-versus-final VRAM budget mismatch; the available evidence does not establish its cause.
- The first start reached the custom expert path with a planned 12.58 GiB spill buffer; the second planned 11.72 GiB. The path maps prompt staging before the final check. The queued pack-weight reads and inference did not run. Host memory was not sampled during those allocations.
- The planned spill, pinned 0.86 GiB token embedding and 12 GiB RAM reserve require about 25.44 GiB available host memory, plus other process overhead. Recent Windows samples were 13.14-13.22 GiB available. WSL reports a 31 GiB guest, but host memory is the limiting resource; its existing Linux candidate also lacks CUDA runtime/cuBLAS libraries.

Sanitized verbatim excerpts copied from the captured stderr files in `out/issue-30`; absolute paths and process identifiers are omitted.

Run 1:

    basalt inkling2: card plan: 6.17 GiB free; experts 14.62 GiB, the slots' own 0.02 GiB (21.3 MiB each), shared and spare 2.96 GiB, the least pool 0.15 GiB
    basalt inkling2: experts: 2593 of 3072 in RAM (12.58 GiB, the least routed by the profile), 3.02 GiB on the card with 1004 MiB of prompt staging, so --max-context 1024 fits
    basalt: error: inkling2: --max-context 1024 with 1 slot needs a KV pool of 154 MiB on CUDA0; 0 MiB are left beside the weights and the slots' own buffers (about 0 positions)

Run 2:

    basalt inkling2: card plan: 7.00 GiB free; experts 14.62 GiB, the slots' own 0.02 GiB (21.3 MiB each), shared and spare 2.96 GiB, the least pool 0.15 GiB
    basalt inkling2: experts: 2398 of 3072 in RAM (11.72 GiB, the least routed by the profile), 3.85 GiB on the card with 972 MiB of prompt staging, so --max-context 1024 fits
    basalt: error: inkling2: --max-context 1024 with 1 slot needs a KV pool of 154 MiB on CUDA0; 0 MiB are left beside the weights and the slots' own buffers (about 0 positions)

The qualification record, including pack and engine hashes plus the complete run matrix, is [issue-30-inkling2-qualification.md](issue-30-inkling2-qualification.md).

## Minimum corrective work

1. Measure CUDA free memory at the start of the expert plan, after the spill mappings are created, and immediately before the final pool check. Include the planned device bytes and staging size at those points. Do not infer the missing amount from the current error alone.
2. Reconcile the estimated and actual bytes so the start either leaves at least the requested 154 MiB pool and existing VMM margin, or refuses before allocating and zeroing a multi-gigabyte pinned spill buffer. Keep the fixed reserve contract explicit.
3. If the accounting helper changes, add a CPU test for one-slot INT8 pool bytes, the VMM margin, expert spill bytes, and staging. A CPU test can validate the equation; the Windows GPU run must validate driver mappings and actual placement.
4. Repeat qualification only when host availability can preserve the 12 GiB reserve beside the spill and embedding, and when GPU0 is released. Require two cold completions with token IDs, the served request/restart path, and one extended-context attempt before marking issue #30 qualified.

## Current option findings

- `--expert-cache N` limits the total experts kept on-card in the Inkling spill plan; lowering it increases host spill. It is not a safe way to recover KV room under the current host-memory limit.
- `--resident-budget-gib` has no Inkling 2 spill-path call site. The Inkling custom `cudaHostAlloc()` path does not consult the RAM reserve before allocating its spill buffer.
- `--vram-reserve-mib` is a supported placement knob, but reducing the 1,024 MiB qualification reserve changes the requested configuration and may reduce host spill by keeping more experts on-card. It was not used as a workaround.
- No separate Inkling KV-byte budget is exposed. `--kv-pool off` is invalid for a single slot and would charge the full context to slot memory.

No issue was filed and no code, GPU, or performance result is claimed by this follow-up.

Revision note (2026-12-14): Added the sanitized stderr lines for both observed starts and linked the full qualification record, so the measured placement variation and exact refusal are reviewable from this follow-up.
