# Candidate patch manifest

Baseline: 03718b9a0848be2d71a2899b89dfb80c096b8758. Entries are source-inspected candidates, not an executable cherry-pick sequence. Resolve dependencies, compare against HEAD, preserve authorship and record the resulting fork commit and verification in each implementation PR. Do not merge old fork branches wholesale.

| ID | Milestone | Source commits or reference | Intent | Integration decision |
|---|---|---|---|---|
| A01 | M1 | [Giocom 18ff62cb](https://github.com/giocom/basalt-3060X2/commit/18ff62cb), [67134a7c](https://github.com/giocom/basalt-3060X2/commit/67134a7c) | SM86 compilation, fallback kernels and graph capture | Reconcile with A02; use recent Giocom integration as reference |
| A02 | M1 | [Marecabo 7fdae9ed](https://github.com/marecabo/basalt_ampere/commit/7fdae9ed) and preceding Ada port | Architecture gating, exact E4M3 conversion, native FP16 MMA | Reconcile overlapping implementations, not sequentially apply |
| A03 | M1 | [Giocom 5464b6aab](https://github.com/giocom/basalt-3060X2/commit/5464b6aab), [01063912](https://github.com/giocom/basalt-3060X2/commit/01063912), [cc484813c](https://github.com/giocom/basalt-3060X2/commit/cc484813c) | Recent architecture guards and TMA handling | Audit against latest upstream |
| B01 | M2 | [Giocom 06915513](https://github.com/giocom/basalt-3060X2/commit/06915513) | MMQ scratch sizing matches dispatch | Required invariant |
| B02 | M2 | [Giocom 56730eb4](https://github.com/giocom/basalt-3060X2/commit/56730eb4), [Demoonk f168603b](https://github.com/demoonk/basalt-ampere-3060/commit/f168603b) | Avoid GPU spin and L2 prefetch deadlocks | Reconcile; timeout must abort, not fabricate output |
| B03 | M2 | [Marecabo c7e6b343](https://github.com/marecabo/basalt_ampere/commit/c7e6b343), [5aca5d9d](https://github.com/marecabo/basalt_ampere/commit/5aca5d9d) | Staged copy completion and residency validity | Verify upstream equivalence |
| B04 | M2 | [ACSmith a731144b](https://github.com/ACSmith1337/Basalt-Ampere/commit/a731144b) | WSL2 pinned-memory fallback | Adapt independently; test native Windows and WSL2 |
| B05 | M2 | [Pencho 996416c3](https://github.com/penchopenchov/basalt-ampere/commit/996416c3), [0636c6c5](https://github.com/penchopenchov/basalt-ampere/commit/0636c6c5) | Cancellation and SSD watchdog | Check current upstream before importing |
| C01 | M3 | [Giocom 59c60ce5](https://github.com/giocom/basalt-3060X2/commit/59c60ce5), [15bbfa4a](https://github.com/giocom/basalt-3060X2/commit/15bbfa4a), [d3b5fd61](https://github.com/giocom/basalt-3060X2/commit/d3b5fd61) | Native INT8 MMQ, peer alignment and per-device init | Validate layout, numerical quality and prefill/decode |
| C02 | M3 | [Marecabo 251ee236](https://github.com/marecabo/basalt_ampere/commit/251ee236), [b4319d93](https://github.com/marecabo/basalt_ampere/commit/b4319d93), [6b81b1a0](https://github.com/marecabo/basalt_ampere/commit/6b81b1a0) | Q8 and MXFP8 fallback GEMMs; per-device capability | Reconcile with Giocom alternatives |
| D01 | M4 | [Marecabo 63d4030e](https://github.com/marecabo/basalt_ampere/commit/63d4030e), [1019dca9](https://github.com/marecabo/basalt_ampere/commit/1019dca9), [8282cd40](https://github.com/marecabo/basalt_ampere/commit/8282cd40), [b6ea3b7d](https://github.com/marecabo/basalt_ampere/commit/b6ea3b7d), [d0a009b6](https://github.com/marecabo/basalt_ampere/commit/d0a009b6), [e5aa2f4d](https://github.com/marecabo/basalt_ampere/commit/e5aa2f4d) | Fused GDN, routing, hyperconnection kernels | Dependency audit; independent tests; no blanket enablement |
| E01 | M5 | [Giocom 90504ef2](https://github.com/giocom/basalt-3060X2/commit/90504ef2), [5427e4f9](https://github.com/giocom/basalt-3060X2/commit/5427e4f9) | AVX512 VNNI dispatch without unnecessary VBMI requirement | Deferred: primary host lacks AVX-512. Preserve upstream AVX2/AVX-VNNI; do not import these patches. |
| G01 | M6 | [Marecabo 4e274ca8](https://github.com/marecabo/basalt_ampere/commit/4e274ca8), [Pencho dfeba102](https://github.com/penchopenchov/basalt-ampere/commit/dfeba102) | Solo CPU/PCIe/GPU staging | Alternative implementations, experimental; benchmark separately |
| G02 | M6 | [Demoonk 8b4ae8d0](https://github.com/demoonk/basalt-ampere-3060/commit/8b4ae8d0) | CPU affinity | Compare upstream policy; optional only |
| G03 | M7 | [ACSmith ddac2dff](https://github.com/ACSmith1337/Basalt-Ampere/commit/ddac2dff) | SM86 peer support and weighted assignment | Separate from standalone support; calibrate shares |
| H01 | M8 | [Ildargiv scripts and release](https://github.com/ildargiv/basalt-3060-12gb) | Windows deployment and packaging | Reuse necessary tooling only; preserve upstream conversion format |
| H02 | M8 | [Giocom Docker tooling](https://github.com/giocom/basalt-3060X2) | Linux/Docker deployment | Adapt current upstream container |
| T01 | M0 | [ACSmith stdbench](https://github.com/ACSmith1337/Basalt-Ampere/tree/v0.7.0-ampere/tools/stdbench) | Reproducible harness | Adapt, remove hard-coded hardware ordering, retain provenance |

## Decisions

- Upstream saved expert profiles, RAM budget, elastic KV, continuous batching, adaptive placement, and AVX-VNNI paths are not new fork features.
- MMQ for larger groups/prefill and DP4A/MMVQ for small groups are complementary, with thresholds measured per format and hardware. Demoonk's crossover is evidence for one kernel, not a universal rule.
- Reject zero-filling on timed-out expert output ([Demoonk 6ea194ed](https://github.com/demoonk/basalt-ampere-3060/commit/6ea194ed)); use explicit abort/recovery.
- No default lossy routing, refusal/control vectors, language-specific filters or unrelated feature changes.
- Fixed peer share is an initial optional policy, not a universal scheduling rule.
- Never transplant an old fallback if upstream already supplies an equivalent safe path.
- All rows are pending implementation and validation. Short SHAs are source locators, not proof that a patch applies.

Priority update: M5 new AVX-512 work is out of scope. Existing upstream AVX-512 support is retained unchanged. Focus on AVX2/AVX-VNNI and runtime dispatch on the reference host.
