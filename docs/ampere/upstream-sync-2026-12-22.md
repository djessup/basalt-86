# Upstream 0.10.0 integration candidate

This merge integrates upstream `8d6c007a12f53d7272e9399062c84e2370516fe3` into the previous fork tip `b120b5b72218207dddcebbb5b650dec61649ba58`. The common ancestor is `03718b9a0848be2d71a2899b89dfb80c096b8758`. The 49 textual conflicts were resolved against upstream's current interfaces rather than resetting either side. This is not yet a GPU-qualified release.

## Patch placement

| Concern | Integration choice |
|---|---|
| Build targets | Native SM86 limits the built-in models to Qwen4 and Inkling 2; SM120/121 keep upstream model choices and optional expert peer images. |
| CI and packaging | Keep upstream toolchain and lockfile; use the current version for SM86 candidate archives, not the former v0.7.1 tag. |
| AVX2 / VNNI | Retain upstream dispatch and fork ISA-isolation checks; no new AVX-512-only optimization. |
| GPU selection | Upstream now has the capability-aware peer implementation, including SM80 and SM86, and its mode/role checks supersede the original fork patch; native SM86 uses same-capability cards. Tensor mode remains disabled there. |
| FP4 dense / MoE | Keep upstream Blackwell TMA paths; native SM86 uses software E2M1/scale conversion and FP16 MMA. Pass the current static-scale and F32 epilogues through the fallback. |
| MXFP8 | Preserve upstream grouping/layout and hoist software conversion for native SM86; map upstream E2M1 W4 path through software decode. |
| GDN | Keep caller-owned recurrence scratch, 32-row split launch and state-out behavior alongside upstream's current recurrence and prompt pipeline. |
| Qwen4 hyperconnections | Preserve SM86 reference FP8 conversion and non-cluster path; keep upstream FP8/TMA path on supported hardware. |
| Qwen4 decode routing | Port the SM86 split single-card route and completion broadcast into the new host/launch split, retaining generic routing for unsupported cases. |
| KV / cache | Preserve transaction accounting and side-specific cache shrink; upstream's variable-size expert slots remain excluded from fixed-stride trades. Newly added NVFP4 cache decode has a software fallback. |
| Inkling 2 | Keep clusterless attention, per-device MMQ allocation and detailed KV refusal; upstream's reorganized model and prompt files remain in place. |
| CPU pool / WSL2 / PLE | Preserve explicit worker affinity, host-registration fallback, platform boundary and completion-based reader progress; use current upstream interfaces. |
| Pack conversion and serving | Keep single-v2 legacy migration (reject multipart migration rather than corrupt it), JSONC and Windows wizard; respect upstream flag table, pack layouts and Python lockfile. |

## Validation gates

- Native SM86 compile and CPU tests on Linux and Windows; upstream Blackwell builds must retain their behavior.
- GPU parity for changed kernels and Qwen4/Inkling smoke on RTX 3070 Ti and RTX 3060; no GPU correctness claims are inferred from compilation.
- Single and dual-card routing, context growth, saved expert placement, abort/retry and real pack generation remain runtime gates.
- No AVX-512 hardware is required for the SM86 candidate. The previous working fork tip must remain available until the candidate passes the integration build.
