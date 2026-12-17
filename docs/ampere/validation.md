# Ampere validation protocol

Use upstream basalt-bench, parity tests and quality suite wherever possible. This is a protocol, not measured evidence. The reusable automation harness is a separate M0 deliverable. Use this command to cap a soak run at 100 requests:

    tools/serve_soak.py BASE soak --secs 1800 --requests 100 --out soak.jsonl

It admits at most 100 requests during the admission window, then drains them. The final JSONL summary event separates completed, cancelled, failed, expected-rejection and timed-out requests. A 100-request count is a harness setting, not evidence that the hardware qualification ran.

## Record before each run

Record exact candidate and baseline git SHAs, build flags, compiler/CUDA/driver versions, OS, GPU name/SM count/compute capability/VRAM/power limit, CPU ISA and core topology, host RAM speed and capacity, measured host and PCIe bandwidth, model pack checksum and quantization. Record context limit, KV format, speculation setting, prompt and response fixture hashes, seed, worker affinity, expert-cache size and actual placement, SSD reads, free VRAM and system memory.

## Tests

- Start with Qwen4-35B-A3B and Inkling 2 Mini. Add Qwen3.6-35B-A3B and Flash-Next after successful smoke tests. Model support is earned individually.
- Prefill: 512, 4096, 16384, 32768 and 65536 input tokens; short and long non-repetitive fixtures.
- Decode: conversation, code, JSON and prose; 320 and 1000 generated tokens. Measure server-reported prefill and decode rates separately, as well as client wall time and TTFT.
- Compare speculation off, supported small windows, and auto. Do not assume every model supports every window.
- Test cold and warm prefixes, partial prefix reuse, cancellation, context overflow, repeated requests and concurrent requests.
- Measure CPU and GPU utilisation, peak RAM/VRAM, SSD expert reads, memory faults, expert tier hit/miss rates, verification time and passes/s, power and throttling.
- For CPU ISA changes, test each valid dispatch path with identical weights and activations. Check CPUID and OS state, including XCR0 where necessary. The reference host does not expose AVX-512; do not require or enable it. Retain existing upstream paths for other hosts. Test AVX2 and AVX-VNNI only when runtime detection permits.

## Comparison procedure

Keep expert tiers, fixture order, power limit and model packs identical. Alternate baseline/candidate/candidate/baseline (ABBA), with controlled warm-up per upstream benchmark protocol. Report all four measurements, dispersion, raw logs and any dropped/failed run with reason. Do not extrapolate throughput from short response bursts. Do not call an approximate path lossless simply because text is coherent.

Kernel parity: test random and real geometry, CPU double reference and existing implementation, including window width and position. Exact claims require exact evidence. Changed numerics require paired upstream quality-suite KLD/top-1/PPL results and error bars before enabling by default.

## Acceptance

- No silent omitted experts, invalid outputs or unexplained numerical regression.
- No crashes in a 100-request stability test including cancellation and long-context requests.
- No unexpected disk expert reads when host memory is sufficient for the selected placement.
- Repeated performance gain on at least one supported profile; other profiles must remain safe and use appropriate dispatch.
- Preserve upstream Blackwell behavior. A test not executed is marked NOT RUN, not PASS.

Evidence format: baseline/candidate SHAs, commands, configs, raw ABBA outputs, hardware and model metadata, parity/quality results, caveats and decision. Store bulky logs in durable run artifacts rather than the source tree.
