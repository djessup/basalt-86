# Basalt-86 engineering scope

Basalt-86 is an upstream-tracking patch series for NVIDIA compute capability 8.6, initially targeting consumer Ampere GPUs with 8–24 GiB VRAM on native Windows and Linux. SM80 is a separate future target, not an implied supported configuration. Preserve upstream Blackwell behavior, model pack compatibility, MIT licensing and third-party attribution.

Baseline: upstream jesdga95/basalt @ 03718b9a0848be2d71a2899b89dfb80c096b8758 (2026-12-08, v0.7.1+). The initial branch is documentation only. No Ampere build or hardware result is claimed.

## Fork-specific rules

Upstream CONTRIBUTING.md and AGENTS.md remain the default rules. For this fork only, the following exceptions apply:

- Standalone SM86 is in scope. Architecture-specific implementations may coexist through capability-based dispatch; Blackwell defaults must remain unchanged.
- Experimental scheduling and kernel alternatives may exist behind explicit diagnostic/experimental switches until evidence supports a default. Never silently omit experts or substitute missing results.
- Reproducible benchmark and deployment tooling is in scope; keep it separate from engine code.
- Preserve original license headers and commit authorship. Prefer cherry-pick -x for intact commits; adapted changes cite the original repository and full SHA, retain applicable attribution, and explain changes.
- Publish small coherent commits to the authorized fork; no force pushes, no amends, no unrelated upstream PRs.
- Mark every result as source-inspected, compiled, CPU-tested, GPU-tested, or end-to-end validated. Never infer a passing test from a build or a community benchmark.

## Design principles

1. One capability abstraction; no indiscriminate global architecture substitutions. Distinguish compilation support, device capabilities, model support and runtime dispatch.
2. Use native FP16/BF16/INT8 operations on SM86; explicitly guard unavailable FP8/FP4 MMA, TMA, clusters, and PDL.
3. Preserve numerics and scratch-layout invariants when choosing quantized kernels. Compare against reference and existing paths.
4. Prioritize reducing fixed VRAM allocations, avoiding oversubscription and minimizing CPU/GPU critical-path stalls. Profile prefill and decode separately.
5. Prefer upstream mechanisms for adaptive placement, saved profiles, elastic KV and SIMD dispatch. Add new mechanisms only where a measured gap exists.
6. Use bounded waits with explicit failure and valid state recovery, not zero-filled missing expert outputs.

## Milestones

| ID | Deliverable | Exit gate |
|---|---|---|
| M0 | Scope, patch manifest, benchmark protocol | Reviewed baseline and provenance; runnable harness pending validation |
| M1 | Standalone SM86 conservative execution | Build on Windows/Linux; GPU probe and smoke inference |
| M2 | Correctness and reliability | Kernel parity, memory layout checks, cancellation and timeout tests |
| M3 | Prefill | Quantization-specific MMQ/MMA paths; paired prefill and decode results |
| M4 | Decode | Fused kernels with reference parity and paired measurements |
| M5 | CPU SIMD | Retain AVX2 and AVX-VNNI; optimize supported dispatch/pool only; no new AVX-512 work |
| M6 | Adaptive scheduling | Calibrated CPU/PCIe/GPU scheduling; no silent approximation |
| M7 | Multi-GPU | Homogeneous SM86 and optional heterogeneous peer validation |
| M8 | Distribution | Native Windows, Linux and Docker; tested instructions |

Target profiles: SM86 8 GiB (primary RTX 3070 Ti, i7-12700K, 64 GiB host RAM), 12 GiB, 16–24 GiB, and multiple cards. Hardware availability determines which gates can actually be validated. No production-readiness claim until those gates pass.

CPU scope: the primary host has not exposed AVX-512. Preserve existing upstream AVX-512 code, but do not import new AVX-512-specific patches or require it for SM86 execution. Confirm AVX-VNNI by runtime detection before use; keep the AVX2 fallback.
