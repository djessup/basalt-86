# Share JSONC parsing across serving entry points

This ExecPlan follows `~/.codex/PLANS.md` and issue [#39](https://github.com/djessup/basalt-86/issues/39).

## Goal

Allow the Python server and Windows serving wizard to read the same v2 serving profiles with `//` line comments, `/* ... */` block comments, and trailing commas in objects and arrays. Keep ordinary JSON valid, preserve string contents, keep current v2 and option validation, and report syntax errors with the file path and line/column.

## Design

- Implement a small JSONC-to-JSON lexical reader in one Python module. Blank comments and trailing commas outside quoted strings while preserving character offsets and newlines, then use Python's JSON parser for structure and position-aware errors.
- Make `serve.config.read_config()` use that reader; `load_config_file()` continues applying the existing v2 shape and option checks.
- Add a small `python -m serve.config_cli` entry point that validates a profile with the same config functions and prints normalized JSON. The PowerShell wizard calls it using the same `.venv/Scripts/python.exe` fallback order as `basalt serve`, then consumes the JSON result with `ConvertFrom-Json`. This keeps one JSONC parser for both paths.
- Let the wizard list `.jsonc` profiles alongside existing `.json` profiles. Its saved profiles remain ordinary strict JSON and keep their current naming.
- Document the supported syntax, extension, profile location and wizard selection path. Do not add JSON5-only features such as single quotes or unquoted keys.

## Work

- [x] Read issue #39, serving config parser, PowerShell profile loader, existing config tests, docs and applicable project rules.
- [x] Implement the shared parser and profile-reader CLI; wire server and wizard to it.
- [x] Add focused CPU tests for comments, trailing commas, marker-like strings, paths, malformed input context and CLI output.
- [x] Document JSONC syntax and wizard profile discovery.
- [x] Run focused tests and inspect the final diff. Do not commit or push.

## Validation

Run the config/parser tests and the server config tests without starting a model or touching a GPU. Check the sample profile through both `load_config_file()` and the wizard's profile-reader CLI. Syntax failures must include the supplied path, line and column; invalid config keys and option values must still fail through existing validation.

## Risks and boundaries

The wizard will depend on the same Python 3.12 runtime that `basalt serve` already requires. The profile reader only parses and validates configuration; it does not start the server or load weights. Advanced one-line JSON overrides and the JSON string-array CLI prompt remain strict JSON because they are not serving profile files.

## Verification record (2026-12-13)

- `python -m unittest serve.tests.test_config serve.tests.test_config_cli -v` — 65 tests run, 63 passed, 2 skipped (no built `bin/basalt`; POSIX-only symlink case).
- `python -m unittest discover -s serve/tests -t .` — not completed: Windows Python 3.13.1 terminated with fatal exception `0xc0000008` in `selectors._select` on a `serve_forever` thread while `Server.shutdown()` was cleaning up. The process exited 1 without a unittest summary; do not count this as a pass.
- A real `pwsh` 7 run of `Start-Basalt.ps1` listed and loaded a `.profile.jsonc` with comments and trailing commas, preserved a URL containing `//`, commas, braces and comment markers in the preview, and reached Cancel without starting the server. A second run saved the JSONC profile as `default.profile.json` and `last.json`; both were accepted by `python -m json.tool` and `python -m serve.config_cli --config`. A profile filename containing spaces was also loaded.
- The built `issue-38/bin/basalt.exe` was run with the `issue-39` Python sources selected through `PYTHONPATH` and `PYTHONSAFEPATH=1`. `basalt serve --config <JSONC profile>` parsed the file, then exited 2 on the intentionally absent model file, before an engine/model load.
- `Start-Basalt.ps1` remains CRLF, matching its tracked version. Plain `git diff --check` reports the CR characters on added lines; `git -c core.whitespace=cr-at-eol diff --check` is clean for that line-ending convention.
