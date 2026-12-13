# Migrate legacy Qwen4 packs safely

This ExecPlan is a living document. Keep `Progress`, `Surprises & Discoveries`, `Decision Log`, and `Outcomes & Retrospective` current. Follow `C:/Users/DJ/.codex/PLANS.md` and the repository's `AGENTS.md`, `CONTRIBUTING.md`, and `docs/ampere/` scope and validation rules.

## Purpose / Big Picture

An owner of the older community Qwen4-35B-A3B HC8/MTP Basalt pack can create a corrected copy that advertises 40 main blocks while retaining its separate draft weights. The command must refuse ambiguous layouts and output collisions, leave the input untouched, and validate the copy before publishing it. A synthetic 41-to-40 fixture proves the rewrite without reading or writing a real model pack.

## Progress

- [x] (2026-12-13 15:20 +11) Read live issue #14, current converter, pack reader/writer, Qwen4 metadata normalization, and pack verification logic.
- [x] (2026-12-13 15:20 +11) Choose a streaming copy that changes only `meta` and the main `dense.index`; preserve all other section bytes and hashes.
- [x] (2026-12-13 15:47 +11) Add and review the strict, atomic migration command with metadata, directory, section-hash, and MTP checks.
- [x] (2026-12-13 15:47 +11) Run the focused synthetic converter suite: 9 tests passed, including malformed MTP metadata refusal.
- [x] (2026-12-13 15:47 +11) Document the invocation and engine smoke verification in the SM86 first-run guide.
- [x] (2026-12-13 15:47 +11) Migrate the real pack to a new output, verify every section, and run the Windows GPU smoke on the selected build.
- [x] (2026-12-13 16:07 +11) Tighten draft-layer evidence and JSON integer validation; 14 synthetic tests pass and the real source passes the new read-only eligibility checks.
- [x] (2026-12-14 06:46 +11) Re-run the stricter migrator on the real source to a fresh output; source stayed unchanged and the new output SHA-256 matches the previously validated output.
- [x] (2026-12-14 06:46 +11) Run the 14-test CPU-only synthetic suite in Ubuntu-24.04 WSL using a disposable environment with project requirements; the WSL real-pack migration remains not run.
- [ ] WSL2 real-pack validation remains not run; only the synthetic CPU suite ran under WSL.

## Surprises & Discoveries

- Observation: The current GGUF converter already drops the final `nextn_predict_layers` blocks and trims all Qwen4 per-layer metadata arrays whose length matches the original block count.
  Evidence: `tools/convert/arch/qwen4exp.py::Qwen4Exp.drop_nextn`.
- Observation: The ordinary experts layout lists main layer IDs, while MTP expert weights use a separate layout whose layer ID is the original block count.
  Evidence: `tools/convert/checkpoint_qwen35moe.py` and the Qwen4 converter's `mtp/experts.layout` writer.
- Observation: The real legacy pack migrated successfully without changing the original file; an independent pass verified every source and output section against its SHA-256 and compared all unchanged section digests.
  Evidence: The original stayed 36,135,836,006 bytes with SHA-256 `81a64183b78259e459b0ac6042ecff1fe9efe27b7b079921a935c9176a648b71`; the output is 36,135,834,172 bytes. `mtp/dense`, `mtp/dense.index`, and `mtp/experts` retained their original digests.
- Observation: A four-token Windows GPU load run produced the expected conversation-fixture tokens on GPU0.
  Evidence: Issue-38 build revision `58063618`, RTX 3070 Ti (SM 8.6), output `2 417 9009 7610`; the engine placed 15.4 GiB of the 18.8 GiB model on SSD, so this smoke establishes loading and token output, not useful speed.
- Observation: The real source has an architecture-level next-token count and explicit next-token tensor names, while its active main directories independently stop at layer 39.
  Evidence: Read-only `inspect_legacy` passed with `qwen4exp.block_count=41`, `qwen4exp.nextn_predict_layers=1`, three `blk.40.nextn.*` metadata records, dense-index layers 0-39 with no layer-40 rows, expert-layout layers 0-39 with 256 experts, and all three separate MTP sections present. All 16 block-40 metadata records point to the source `gguf` section.

## Decision Log

- Decision: Reuse one Qwen4 metadata trimming helper in both GGUF conversion and pack migration.
  Rationale: A single rule keeps the existing converter and the new offline migration consistent about block count, next-token count, and per-layer arrays.
  Date/Author: 2026-12-13 / Codex.
- Decision: Require the exact supported one-block shape, contiguous 40-layer main directory, and complete separate MTP sections; reject other shapes.
  Rationale: Removing a trailing record is safe only when dense, expert, metadata, and draft directories agree on which block is separate.
  Date/Author: 2026-12-13 / Codex.
- Decision: Rebuild the container with `ModelWriter`, streaming unchanged sections and modifying only `meta` and `dense.index`.
  Rationale: The original is never edited, each section is hashed as it is copied, and atomic exclusive publication avoids overwriting an existing output.
  Date/Author: 2026-12-13 / Codex.
- Decision: Require `meta.mtp` to be a non-empty object before interpreting its source field.
  Rationale: A malformed truthy list or scalar must fail with a clear migration error before output creation, rather than leaking an attribute error while checking optional MTP layout metadata.
  Date/Author: 2026-12-13 / Codex.
- Decision: Treat only a well-supported trailing block as the one draft block being removed.
  Rationale: Require dense and expert directories to identify exactly main layers 0-39, at least one explicit `blk.40.nextn.*` metadata name, complete separate MTP sections, and source-`gguf` placement for every block-40 metadata record. If a dense index has block-40 rows, each must be explicitly nextn-marked and cross-listed in metadata. This rejects generic or conflicting trailing rows instead of guessing that they are drafts.
  Date/Author: 2026-12-13 / Codex.
- Decision: Parse JSON integer metadata without `int()` truncation or boolean coercion.
  Rationale: `int(41.5)` silently becomes 41 and `int(True)` becomes 1; either can make an invalid pack appear to match the supported layout. Present integer fields now accept integers and decimal integer strings only. An absent nextn count is accepted only when the explicit tensor marker, 40-layer directories, and separate MTP payload provide the other evidence.
  Date/Author: 2026-12-13 / Codex.

## Outcomes & Retrospective

The migration command, synthetic tests, and first-run instructions are present in the issue-14 worktree. The current focused CPU suite passed all 14 tests, including malformed numeric metadata and ambiguous block-40 rejection cases. A real copy was created earlier at `K:\basalt-86-work\out\issue-14\Qwen4-35B-A3B-UD-Q4_K_M-MTP-40main-issue14-20261213.basalt`; its main block count and per-layer arrays are 40, and no `blk.40.*` names remain in the normalized main tensor directory. The source SHA-256 remained `81a64183b78259e459b0ac6042ecff1fe9efe27b7b079921a935c9176a648b71`. An independent `ModelFile.verify` pass validated all source and output sections and confirmed matching digests for every unchanged section, including all three MTP payload sections.

After tightening the eligibility checks, the original source was inspected read-only and passed them. The existing output was not overwritten or regenerated; it predates the stricter preflight but was produced from this same source, which the stricter check confirms has the required 40-layer directories, explicit draft marker, and complete MTP payload. No migration writes were made during this stricter verification.

On Windows, issue-38 build revision `58063618` loaded that output on GPU0, an RTX 3070 Ti with compute capability 8.6, and generated the expected `2 417 9009 7610` fixture tokens. This is an end-to-end load and correctness smoke, not a performance benchmark: the runtime reported 15.4 GiB still on SSD and warned generation would be slow. WSL2 real-pack validation was not run; only the synthetic CPU suite ran there.

On 2026-12-14, reran the stricter migrator against the original real pack using a fresh destination, `K:\basalt-86-work\out\issue-14\Qwen4-35B-A3B-UD-Q4_K_M-MTP-40main-issue14-strict-20261214.basalt`. The exact invocation was `python .\tools\convert\migrate_qwen4_legacy.py 'K:\basalt-models\Qwen4-35B-A3B-UD-Q4_K_M-MTP.basalt' 'K:\basalt-86-work\out\issue-14\Qwen4-35B-A3B-UD-Q4_K_M-MTP-40main-issue14-strict-20261214.basalt'`. The command exited 0, reported 40 main layers with separate MTP sections preserved and verified, and confirmed the source SHA-256 was unchanged. The source SHA-256 was `81a64183b78259e459b0ac6042ecff1fe9efe27b7b079921a935c9176a648b71`. The fresh output SHA-256 is `C82BB8831EDFEA8BC1F9F9746F9DD875C8069EDDA1ECFF4BCB38703352E0F6DE`, identical to the previous validated output; that earlier file was left in place. No GPU was used. The Ubuntu-24.04 WSL synthetic suite passed all 14 tests in 0.729 seconds after `requirements.txt` was installed into a disposable venv under `out/issue-14`; the venv was removed after the run. The 36GB real pack was not read in WSL, so WSL real-pack validation remains unrun.

## Context and Orientation

`tools/model_file.py` reads and writes the version-2 Basalt container. It stores an aligned table of sections with SHA-256 digests. `tools/convert/arch/qwen4exp.py` owns the Qwen4-specific rule for removing trailing next-token prediction blocks. `tools/convert/verify_pack.py` has parsers for the main dense index and expert layouts, but its full verifier needs a source GGUF; `tools/convert/migrate_qwen4_legacy.py` performs the relevant container and range checks directly for an already-built pack.

The migration command lives at `tools/convert/migrate_qwen4_legacy.py`. It accepts an input `.basalt` path and a distinct output path. The supported source has 41 declared Qwen4 blocks, exactly 40 main dense-index and expert-layout layers, explicit block-40 nextn tensor metadata, and separate dense and expert MTP sections. If present, `qwen4exp.nextn_predict_layers` must equal 1. Every block-40 metadata record must point to the original `gguf` section; optional block-40 dense-index rows must be explicitly named `blk.40.nextn.*` and match metadata. Ambiguous generic rows, other block-40 sections, or layers beyond 40 are refused. The command never edits the source and never accepts an existing destination.

## Plan of Work

The implementation extracts the converter's metadata trimming behavior into a reusable Qwen4 architecture helper and keeps `drop_nextn` using it. The offline command validates the source section table and hashes, architecture, metadata arrays, dense-index rows and ranges, tensor-directory ranges, expert layout IDs and MTP section completeness; removes only the trailing block-40 draft records; rebuilds `meta` and `dense.index`; streams every other section unchanged through a temporary file; verifies the temporary copy's section hashes and structure; and publishes it only when the output name is still unused.

The fixture in `tools/convert/test_migrate_qwen4_legacy.py` proves successful 41-to-40 normalization and input immutability, then rejects mismatched counts, incomplete MTP sections, corrupt offsets, malformed MTP metadata, source/output aliases, and an existing destination. `docs/ampere/first-run.md` documents the command and four-token HC8/MTP engine smoke.

## Concrete Steps

From `K:\basalt-86-work\issue-14`, run the focused CPU-only fixture with:

    python tools/convert/test_migrate_qwen4_legacy.py

The latest recorded run was `Ran 14 tests ... OK`. The fixture uses temporary synthetic packs only; it does not open a real pack or allocate a model-sized file. The real migration command used was:

    python .\tools\convert\migrate_qwen4_legacy.py `
        'K:\basalt-models\Qwen4-35B-A3B-UD-Q4_K_M-MTP.basalt' `
        'K:\basalt-86-work\out\issue-14\Qwen4-35B-A3B-UD-Q4_K_M-MTP-40main-issue14-20261213.basalt'

It reported `40 main layers; separate MTP sections preserved and verified` and `source SHA-256 unchanged`. It refuses to run if the output exists or resolves to the input. An independent post-migration pass called `ModelFile.verify` for all source and output sections; all non-`meta`/non-`dense.index` digests matched. The three unchanged MTP digests were `mtp/dense` `5c081e3d658b60df8e83ace9aefa2c83dda746a35bb485d2d1b881edfe662e7e`, `mtp/dense.index` `db53b6db9698cf1eaa6ea325860137137fda35af351dfa9fa4e78b76ed45fa40`, and `mtp/experts` `6b8dae3e347b57abb63917562ae4262d826c4974b9879c8612ea9075f3728c8b`.

After tightening the eligibility rules, inspect the real source without creating another pack:

    python -c "import pathlib,sys; sys.path[:0]=[r'K:\basalt-86-work\issue-14\tools',r'K:\basalt-86-work\issue-14\tools\convert']; import migrate_qwen4_legacy as m; m.inspect_legacy(pathlib.Path(r'K:\basalt-models\Qwen4-35B-A3B-UD-Q4_K_M-MTP.basalt')); print('read-only eligibility: PASS')"

This read-only preflight passed on the original pack: the active dense and expert layouts cover layers 0-39, the metadata contains explicit block-40 nextn names, and all three separate MTP sections are valid. Do not run the migrator against the existing output; it is already present and the command refuses overwrite.

The documented engine smoke was run from the same checkout with the issue-38 executable and migrated output:

    $pack = 'K:\basalt-86-work\out\issue-14\Qwen4-35B-A3B-UD-Q4_K_M-MTP-40main-issue14-20261213.basalt'
    $ids = (Get-Content .\data\bench\conv.ids -Raw).Trim()
    & 'K:\basalt-86-work\issue-38\bin\basalt.exe' --model $pack --tokens $ids --max-new 4 --max-context 512 --gpu 0 --spec 2 --prefill 64 --kv int8 --mmap-experts --vram-reserve-mib 1024 --ram-reserve-mib 4096 --expert-profile .\data\profiles\qwen4exp-40x256.prof

The process exited 0 and printed `output  : 2 417 9009 7610`.

## Validation and Acceptance

The 14-test synthetic suite proves that `qwen4exp.block_count` becomes 40, `qwen4exp.nextn_predict_layers` is removed when present, 41-entry Qwen4 per-layer arrays are shortened to 40, and all block-40 next-token records are absent from the main `dense.index` and `meta.tensors`. It also proves the main expert layout has IDs 0 through 39, an explicit nextn-marked trailing dense-index row is removed, ambiguous generic rows and conflicting sections are rejected, fractional, boolean, and null integer metadata is rejected, a missing nextn count is accepted only with the remaining independent evidence, the separate MTP sections remain byte-identical, every other non-metadata section hash remains identical, the source file's bytes do not change, and malformed MTP metadata is rejected without publishing a destination.

Malformed or ambiguous layouts, an incomplete MTP payload, corrupt indexes or offsets, malformed MTP metadata, fractional or boolean integer fields, unmarked trailing dense-index rows, block-40 records outside the source `gguf` section, and an existing output fail before publishing a destination. The tightened read-only preflight accepted the real source: `dense.index` and `experts.layout` list exactly 0-39, metadata has three explicit `blk.40.nextn.*` entries, no block-40 dense-index rows, and complete separate MTP sections. The first-run guide command uses `data/bench/conv.ids`, `--max-new 4`, `--prefill 64`, `--kv int8`, `--spec 2`, and `data/profiles/qwen4exp-40x256.prof`. On the migrated real pack, issue-38 revision `58063618` ran it on the RTX 3070 Ti and returned exactly `2 417 9009 7610`. The run completed despite a warning that 15.4 GiB remained SSD-backed; this validates load and output, not performance. WSL2 validation remains unrun.

## Idempotence and Recovery

The input is opened read-only. A unique temporary file is created beside the requested destination using exclusive creation. On any error before publication, the temporary file is removed and no destination is created. The final name is created atomically without replacement; a concurrent writer that wins the name causes a clean failure. Repeating the command with an existing destination refuses to overwrite it.

## Artifacts and Notes

The unit tests use synthetic packs only; the migrated real packs are separate artifacts at `K:\basalt-86-work\out\issue-14\Qwen4-35B-A3B-UD-Q4_K_M-MTP-40main-issue14-20261213.basalt` and `K:\basalt-86-work\out\issue-14\Qwen4-35B-A3B-UD-Q4_K_M-MTP-40main-issue14-strict-20261214.basalt` and are not part of the repository. The source remains at `K:\basalt-models\Qwen4-35B-A3B-UD-Q4_K_M-MTP.basalt` with SHA-256 `81a64183b78259e459b0ac6042ecff1fe9efe27b7b079921a935c9176a648b71`. The output's unchanged MTP section hashes are recorded above. The Windows GPU smoke used issue-38 executable revision `58063618`; only the synthetic CPU suite ran under WSL, and WSL2 real-pack validation remains unrun.

## Interfaces and Dependencies

The command uses `tools/model_file.py::ModelFile`, `ModelWriter`, and the existing streaming `add_file` method. It uses `tools/convert/arch/qwen4exp.py` for Qwen4 metadata normalization and `tools/convert/verify_pack.py::parse_layout` for the main and MTP expert layout format. Python's standard library handles argument parsing, temporary-file naming, hashing, JSON, path safety, and atomic publication; no new dependency is required.

Plan update (2026-12-13 15:20 +11): Added the streaming-copy design and the test-only synthetic validation boundary before implementation.

Plan update (2026-12-13 15:47 +11): Recorded the 9-test CPU result, real-pack migration and source checksum, independent hashes for all sections including MTP, and the Windows RTX 3070 Ti smoke output. Added a type check and regression fixture for malformed `meta.mtp`; WSL2 remains unvalidated.

Plan update (2026-12-13 16:07 +11): Tightened source eligibility so removal requires an explicit nextn marker, exact 40-layer dense and expert directories, and consistent MTP and section evidence. Integer metadata now rejects floats and booleans instead of coercing them. Added rejection tests and verified the real source with the new preflight in read-only mode; retained the existing output without overwriting it.

Plan update (2026-12-13 16:10 +11): Rejected a present null nextn count while keeping an absent count compatible only when the other independent draft evidence is complete. Added a synthetic acceptance case for that supported layout; 14 tests pass.

Plan update (2026-12-14 06:46 +11): Re-ran the stricter real-pack migration to a fresh exclusive output, confirmed the source hash remained `81a64183b78259e459b0ac6042ecff1fe9efe27b7b079921a935c9176a648b71`, and verified the new output hash matched the prior validated output. Ran the 14-test synthetic suite under Ubuntu-24.04 WSL in a disposable venv. WSL real-pack validation remains unrun.
