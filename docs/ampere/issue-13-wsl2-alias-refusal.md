# WSL2 pageable fallback after mapped-alias refusal

This record covers the alias-creation failure in [issue #13](https://github.com/djessup/basalt-86/issues/13). The existing `host_registration_test` exercises WSL2's whole-registration refusal; this fixture reaches the separate path where `cudaHostRegister` succeeds and `cudaHostGetDevicePointer` refuses the mapped alias.

## Reproduce on WSL2

Use a fresh process, an SM86 Linux build, and a compatible Qwen4-35B-A3B HC8 pack whose resident RAM complement is at least 8 GiB. The fixture delegates registration and unregistration to CUDA, and refuses the first successful mapped registration of at least 8 GiB. Its process-local destructor fails unless the alias was refused and the real unregister succeeded. Set `LD_PRELOAD` only on the Basalt invocation.

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -fPIC -shared \
    tests/fixtures/wsl2/refuse_alias.c -ldl -o /tmp/basalt-refuse-alias.so
installed=/path/to/unpacked/basalt-v0.7.1-sm86.candidate-linux-x64
pack=/path/to/qwen4-community-normalized.basalt
ids=$(tr -d '\r\n' < "$installed/data/bench/conv.ids")
export LD_LIBRARY_PATH=/path/to/linux-package/cuda-lib:/usr/lib/wsl/lib
timeout 240 env LD_PRELOAD=/tmp/basalt-refuse-alias.so "$installed/bin/basalt" \
    --model "$pack" --tokens "$ids" --max-new 4 --max-context 512 \
    --gpu 0 --spec 2 --prefill 64 --kv int8 \
    --expert-profile "$installed/data/profiles/qwen4exp-40x256.prof" \
    --vram-reserve-mib 1024 --resident-experts --resident-budget-gib 16 \
    --ram-reserve-mib 4096
```

Count the run as a pass only when all three checks hold:

- The fixture prints `PASS` at process exit. Its preceding messages show the real registration size, the forced alias refusal and unregister result `0`.
- Basalt reports the pageable resident-RAM fallback and the alias-refusal reason.
- The conversation fixture produces token IDs `2 417 9009 7610`.

The first-run guide has the HC8 pack and smoke context: [SM86 candidate builds](first-run.md#smoke-test-on-the-rtx-3070-ti).

## Recorded run

The WSL2 replay was captured on 2026-12-09 on an RTX 3070 Ti (compute capability 8.6), with CUDA driver 13.5/runtime 13.0 and 28.9 GiB host RAM free. It used the digest-verified Linux candidate from commit `80a6fd98f830602d373947aa2c8661760b7751a7`, the normalized community Qwen4-35B-A3B HC8 pack, the packaged 37-token conversation fixture, 512-token context, INT8 KV, `--resident-experts --resident-budget-gib 16`, a 4,096 MiB RAM reserve, and the shipped Qwen4 expert profile. The model pack digest was not included in the capture.

The historical interposer observed a real mapped registration of 15,959,326,720 bytes, refused its alias lookup, and logged successful unregister (`0`). Basalt reported 0 pinned and 14.86 GiB pageable resident expert RAM, logged the refusal reason, and generated `2 417 9009 7610`. That interposer logged the cleanup result but did not assert it at process exit; the checked-in fixture adds that assertion for future replays. The run details are also recorded in [issue #13](https://github.com/djessup/basalt-86/issues/13). The linked [candidate workflow run](https://github.com/djessup/basalt-86/actions/runs/48239093415) identifies the packaged commit; its CI jobs did not run the WSL2 interposer scenario.

The registered-memory code and `host_registration_test` are unchanged between that candidate and the current issue-13 branch. This record does not claim a new GPU run on the current checkout.