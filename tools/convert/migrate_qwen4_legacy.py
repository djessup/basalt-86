"""Create a corrected copy of a Qwen4 pack that counted its separate next-token block as a main block."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import struct
import sys
from uuid import uuid4

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import arch as A  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import (ENTRY, HEADER, HEADER_BYTES, MAX_SECTIONS, SECTION_ALIGN, LEGACY_VERSION, ModelFile,
                        ModelWriter)
from verify_pack import parse_index, parse_layout  # noqa: E402

ARCH = A.for_architecture("qwen4exp")
LEGACY_BLOCKS = 41
MAIN_BLOCKS = 40
DRAFT_LAYER = MAIN_BLOCKS
BLOCK_RE = re.compile(r"^blk\.(\d+)\.")
TRAILING_RE = re.compile(r"^blk\.40\.")
NEXTN_RE = re.compile(r"^blk\.40\.nextn\.")
PER_LAYER_KEYS = ("qwen4exp.attention.recurrent_layers", "qwen4exp.attention.compress_ratios")
INDEX_HEADER_RE = re.compile(r"^# align (\d+) pool (\d+) tensors (\d+)$")


class MigrationError(Exception):
    """A pack that is invalid, incomplete, or outside the migration's supported legacy shape."""


def _error(path: pathlib.Path, message: str):
    raise MigrationError(f"{path}: {message}")


def _metadata_int(path: pathlib.Path, value, field: str) -> int:
    """Read an integer JSON field without accepting bools or lossy float-to-int conversion."""
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
        return int(value)
    _error(path, f"{field} must be an integer")


def _hash_range(path: pathlib.Path, offset: int, size: int) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        f.seek(offset)
        remaining = size
        while remaining:
            chunk = f.read(min(64 << 20, remaining))
            if not chunk:
                raise MigrationError(f"{path}: short read at section offset {offset}")
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.digest()


def _hash_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(64 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _container(path: pathlib.Path) -> ModelFile:
    """Read and validate the version-2 section table and every section checksum."""
    try:
        mf = ModelFile(str(path), versions=(LEGACY_VERSION,), one_file=True)
    except (OSError, ValueError, struct.error, UnicodeDecodeError, IndexError) as e:
        _error(path, f"cannot read Basalt container: {e}")
    try:
        with path.open("rb") as f:
            head = f.read(HEADER_BYTES)
    except OSError as e:
        _error(path, f"cannot read container header: {e}")
    if len(head) != HEADER_BYTES:
        _error(path, "truncated container header")
    magic, version, count, file_bytes, part, extra, _, _ = HEADER.unpack_from(head)
    if version != LEGACY_VERSION or part != 0 or extra != 0:
        _error(path, f"container version {version}, expected single-file {LEGACY_VERSION}")
    if count <= 0 or count > MAX_SECTIONS:
        _error(path, f"invalid section count {count}")
    if file_bytes != path.stat().st_size:
        _error(path, f"header says {file_bytes} file bytes, found {path.stat().st_size}")
    if magic != b"BASALTMF":
        _error(path, "invalid Basalt magic")

    entries = {}
    spans = []
    for i in range(count):
        name_raw, offset, size, digest, pt, _ = ENTRY.unpack_from(head, HEADER.size + i * ENTRY.size)
        try:
            name = name_raw.rstrip(b"\0").decode("utf-8")
        except UnicodeDecodeError:
            _error(path, f"section {i} has a non-UTF-8 name")
        if not name or name in entries:
            _error(path, f"empty or duplicate section name {name!r}")
        end = offset + size
        if pt != 0 or offset < HEADER_BYTES or offset % SECTION_ALIGN or end < offset or end > file_bytes:
            _error(path, f"section {name} has invalid range {offset}+{size}")
        entries[name] = (offset, size, digest)
        spans.append((offset, end, name))
    spans.sort()
    for previous, current in zip(spans, spans[1:]):
        if current[0] < previous[1]:
            _error(path, f"sections {previous[2]} and {current[2]} overlap")
    if entries != mf.sections:
        _error(path, "section table could not be read consistently")
    for name, (offset, size, digest) in entries.items():
        if _hash_range(path, offset, size) != digest:
            _error(path, f"section {name} SHA-256 does not match the header")
    return mf


def _read_dense_index(path: pathlib.Path, raw: bytes, section_size: int):
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError:
        _error(path, "dense.index is not UTF-8")
    if len(lines) < 2 or lines[0] != "# dense index v3":
        _error(path, "dense.index is not the supported v3 format")
    header = INDEX_HEADER_RE.fullmatch(lines[1])
    if not header:
        _error(path, "dense.index has no valid pool header")
    align, pool_bytes, declared_rows = map(int, header.groups())
    if align != S.ALIGN or pool_bytes != section_size:
        _error(path, f"dense.index says align {align} and pool {pool_bytes}, dense section has {section_size} bytes")
    try:
        rows = parse_index(raw)
        if len(rows) != declared_rows:
            _error(path, f"dense.index declares {declared_rows} tensors but lists {len(rows)}")
        for name, row in rows.items():
            if len(row) < 12:
                _error(path, f"dense.index row for {name} has only {len(row)} fields")
            numbers = [int(row[i]) for i in range(1, 12)]
            if any(value < 0 for value in numbers):
                _error(path, f"dense.index row for {name} has a negative field")
            source_offset, source_size = int(row[3]), int(row[4])
            pool_offset, pool_size = int(row[5]), int(row[6])
            if source_offset + source_size > section_size or pool_offset + pool_size > section_size:
                _error(path, f"dense.index row for {name} points outside the dense section")
            if row[2] == "0" and (source_size != 0 or pool_size != 0):
                _error(path, f"dense.index native row for {name} unexpectedly names dense bytes")
        return lines, rows, header
    except (UnicodeDecodeError, ValueError, IndexError) as e:
        if isinstance(e, MigrationError):
            raise
        _error(path, f"malformed dense.index: {e}")


def _layer(name: str):
    match = BLOCK_RE.match(name)
    return int(match.group(1)) if match else None


def _validate_layout(path: pathlib.Path, raw: bytes, section_size: int, expected_layers: set[int], role: str):
    try:
        layers, n_expert, total = parse_layout(raw)
    except (UnicodeDecodeError, ValueError, IndexError, AttributeError) as e:
        _error(path, f"malformed {role} layout: {e}")
    if n_expert < 1 or total != section_size or set(layers) != expected_layers:
        _error(path, f"{role} layout has {len(layers)} layers, {n_expert} experts and {total} bytes; "
                      f"expected layer IDs {sorted(expected_layers)} and {section_size} bytes")
    spans = []
    for layer, (_, _, _, offset, blob) in layers.items():
        if offset < 0 or blob <= 0 or offset + blob * n_expert > total:
            _error(path, f"{role} layer {layer} has invalid expert range {offset}+{blob}*{n_expert}")
        spans.append((offset, offset + blob * n_expert, layer))
    spans.sort()
    for previous, current in zip(spans, spans[1:]):
        if current[0] < previous[1]:
            _error(path, f"{role} layers {previous[2]} and {current[2]} overlap")
    return layers


def _validate_mtp(path: pathlib.Path, mf: ModelFile, meta: dict) -> None:
    mtp_meta = meta.get("mtp")
    if not isinstance(mtp_meta, dict) or not mtp_meta:
        _error(path, "meta.mtp must be an object describing the separate draft payload")
    required = {"mtp/dense", "mtp/dense.index", "mtp/experts"}
    missing = sorted(required - set(mf.sections))
    if missing:
        _error(path, "separate MTP payload is incomplete; missing " + ", ".join(missing))
    dense_size = mf.section("mtp/dense")[1]
    try:
        lines = mf.read("mtp/dense.index").decode("utf-8").splitlines()
    except UnicodeDecodeError:
        _error(path, "mtp/dense.index is not UTF-8")
    if not any(line.strip() and not line.startswith("#") for line in lines):
        _error(path, "mtp/dense.index has no draft tensor rows")
    if lines and lines[0].startswith("# dense index "):
        _, rows, _ = _read_dense_index(path, mf.read("mtp/dense.index"), dense_size)
        if not rows:
            _error(path, "mtp/dense.index has no draft tensor rows")
    else:
        for line in lines:
            if not line.strip() or line.startswith("#"):
                continue
            row = line.split()
            if len(row) != 6:
                _error(path, f"malformed mtp/dense.index row {line!r}")
            try:
                rows, cols, offset, size = map(int, row[2:6])
            except ValueError:
                _error(path, f"malformed mtp/dense.index dimensions in {line!r}")
            if rows <= 0 or cols <= 0 or offset < 0 or size <= 0 or offset + size > dense_size:
                _error(path, f"mtp/dense.index row for {row[0]} points outside mtp/dense")
    if mf.section("mtp/experts")[1] <= 0:
        _error(path, "mtp/experts is empty")
    if "mtp/experts.layout" in mf.sections:
        _validate_layout(path, mf.read("mtp/experts.layout"), mf.section("mtp/experts")[1], {DRAFT_LAYER}, "MTP expert")
    elif mtp_meta.get("source") == "gguf":
        _error(path, "GGUF-backed MTP payload has no mtp/experts.layout")


def inspect_legacy(path: pathlib.Path):
    mf = _container(path)
    required = {"meta", "dense", "dense.index", "experts", "experts.layout"}
    missing = sorted(required - set(mf.sections))
    if missing:
        _error(path, "not a supported Qwen4 pack; missing " + ", ".join(missing))
    try:
        meta = json.loads(mf.read("meta"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        _error(path, f"invalid metadata JSON: {e}")
    if not isinstance(meta, dict) or meta.get("arch") not in (None, "qwen4exp"):
        _error(path, "meta.arch conflicts with qwen4exp")
    kv = meta.get("gguf_kv")
    if not isinstance(kv, dict) or kv.get("general.architecture") != "qwen4exp":
        _error(path, "meta.gguf_kv does not identify a Qwen4 model")
    block_count = _metadata_int(path, kv.get("qwen4exp.block_count"), "qwen4exp.block_count")
    if block_count != LEGACY_BLOCKS:
        _error(path, f"qwen4exp.block_count is {block_count}, expected the legacy count {LEGACY_BLOCKS}")
    if "qwen4exp.nextn_predict_layers" in kv:
        nextn = _metadata_int(path, kv["qwen4exp.nextn_predict_layers"], "qwen4exp.nextn_predict_layers")
        if nextn != 1:
            _error(path, f"qwen4exp.nextn_predict_layers is {nextn}, expected 1")

    # Make sure the architecture's own metadata rules can represent this exact 41-to-40 transition.
    try:
        new_kv = ARCH.trim_nextn_metadata(kv, LEGACY_BLOCKS, 1)
    except (ValueError, AttributeError) as e:
        _error(path, f"Qwen4 metadata cannot be normalized: {e}")
    for key in PER_LAYER_KEYS:
        if not isinstance(kv.get(key), list) or len(kv[key]) != LEGACY_BLOCKS:
            _error(path, f"{key} must contain one value for each of the {LEGACY_BLOCKS} declared blocks")
        if len(new_kv.get(key, [])) != MAIN_BLOCKS:
            _error(path, f"{key} did not normalize to {MAIN_BLOCKS} main-layer values")

    lines, rows, header = _read_dense_index(path, mf.read("dense.index"), mf.section("dense")[1])
    draft_rows = {name for name in rows if TRAILING_RE.match(name)}
    dense_layers = set()
    for name in rows:
        layer = _layer(name)
        if layer is not None:
            if layer > DRAFT_LAYER:
                _error(path, f"dense.index has a block beyond the supported trailing block: {name}")
            dense_layers.add(layer)
    if dense_layers - {DRAFT_LAYER} != set(range(MAIN_BLOCKS)):
        _error(path, f"dense.index main layer IDs are {sorted(dense_layers - {DRAFT_LAYER})}, expected 0 through {MAIN_BLOCKS - 1}")

    main_experts = _validate_layout(path, mf.read("experts.layout"), mf.section("experts")[1],
                                    set(range(MAIN_BLOCKS)), "main expert")
    if not main_experts:
        _error(path, "experts.layout has no main layers")
    if "qwen4exp.expert_count" in kv:
        expert_count = _metadata_int(path, kv["qwen4exp.expert_count"], "qwen4exp.expert_count")
        if expert_count != parse_layout(mf.read("experts.layout"))[1]:
            _error(path, "experts.layout expert count disagrees with qwen4exp.expert_count")

    tensors = meta.get("tensors")
    if not isinstance(tensors, dict):
        _error(path, "meta.tensors is not an object")
    draft_tensors = set()
    tensor_layers = set()
    for name, entry in tensors.items():
        if not isinstance(entry, dict):
            _error(path, f"meta.tensors[{name!r}] is not an object")
        section = entry.get("section", "gguf")
        if section not in mf.sections:
            _error(path, f"meta.tensors[{name!r}] names missing section {section!r}")
        try:
            raw_offset, raw_size, shape = entry["offset"], entry["bytes"], entry["shape"]
        except KeyError:
            _error(path, f"meta.tensors[{name!r}] has invalid dimensions or byte range")
        offset = _metadata_int(path, raw_offset, f"meta.tensors[{name!r}].offset")
        size = _metadata_int(path, raw_size, f"meta.tensors[{name!r}].bytes")
        if not isinstance(shape, list):
            _error(path, f"meta.tensors[{name!r}].shape must be an integer array")
        dims = [_metadata_int(path, dim, f"meta.tensors[{name!r}].shape[{i}]") for i, dim in enumerate(shape)]
        if offset < 0 or size <= 0 or offset + size > mf.section(section)[1] or not dims or any(d <= 0 for d in dims):
            _error(path, f"meta.tensors[{name!r}] has invalid shape {shape!r} or range {offset}+{size}")
        layer = _layer(name)
        if layer is not None:
            if layer > DRAFT_LAYER:
                _error(path, f"meta.tensors has a block beyond the supported trailing block: {name}")
            tensor_layers.add(layer)
            if layer == DRAFT_LAYER:
                draft_tensors.add(name)
    if tensor_layers - {DRAFT_LAYER} != set(range(MAIN_BLOCKS)) or not draft_tensors:
        _error(path, f"meta.tensors main layer IDs are {sorted(tensor_layers - {DRAFT_LAYER})}, "
                      f"expected 0 through {MAIN_BLOCKS - 1}, with trailing block-{DRAFT_LAYER} records")
    explicit_draft_tensors = {name for name in draft_tensors if NEXTN_RE.match(name)}
    if not explicit_draft_tensors:
        _error(path, "trailing block-40 tensor records have no explicit blk.40.nextn draft marker")
    for name in draft_tensors:
        section = tensors[name].get("section", "gguf")
        if section != "gguf":
            _error(path, f"trailing block-40 tensor {name} is in {section!r}, not the source gguf section")
    if not draft_rows <= draft_tensors:
        missing_draft_tensors = sorted(draft_rows - draft_tensors)
        _error(path, "trailing dense-index records lack meta.tensors entries: " + ", ".join(missing_draft_tensors[:4]))
    ambiguous_draft_rows = sorted(name for name in draft_rows if not NEXTN_RE.match(name))
    if ambiguous_draft_rows:
        _error(path, "trailing dense.index records lack an explicit blk.40.nextn draft marker: " +
                      ", ".join(ambiguous_draft_rows[:4]))

    conversions = meta.get("conversions")
    if isinstance(conversions, dict) and isinstance(conversions.get("tensors"), list):
        for row in conversions["tensors"]:
            name = row.get("name") if isinstance(row, dict) else None
            layer = _layer(name) if isinstance(name, str) else None
            if layer is not None and layer > DRAFT_LAYER:
                _error(path, f"meta.conversions has a block beyond the supported trailing block: {name}")
            if layer == DRAFT_LAYER and name not in draft_tensors:
                _error(path, f"meta.conversions block-40 record has no matching meta.tensors entry: {name}")

    _validate_mtp(path, mf, meta)
    return mf, meta, new_kv, lines, rows, header, draft_rows, draft_tensors


def _rewrite_index(lines: list[str], rows: dict, header: re.Match, removed: set[str]) -> bytes:
    align, pool_bytes, declared = map(int, header.groups())
    new_rows = [line for line in lines[2:] if line.strip() and line.split()[0] not in removed]
    output = [lines[0], f"# align {align} pool {pool_bytes} tensors {declared - len(removed)}"]
    output.extend(new_rows)
    return ("\n".join(output) + "\n").encode("utf-8")


def migrate(source: pathlib.Path, destination: pathlib.Path) -> None:
    source = source.expanduser().absolute()
    destination = destination.expanduser().absolute()
    if not source.is_file():
        _error(source, "input must be an existing regular file")
    if source.resolve() == destination.resolve():
        _error(destination, "output resolves to the input; choose a distinct path")
    if os.path.lexists(destination):
        _error(destination, "output already exists; it will not be overwritten")
    if not destination.parent.is_dir():
        _error(destination, "output directory does not exist")

    source_digest = _hash_file(source)
    mf, meta, new_kv, lines, rows, header, draft_rows, draft_tensors = inspect_legacy(source)
    removed = draft_rows
    source_tensor_count = len(meta["tensors"])
    meta["gguf_kv"] = new_kv
    meta["tensors"] = {name: info for name, info in meta["tensors"].items() if _layer(name) != DRAFT_LAYER}
    conversions = meta.get("conversions")
    if isinstance(conversions, dict) and isinstance(conversions.get("tensors"), list):
        conversions["tensors"] = [row for row in conversions["tensors"]
                                   if not (isinstance(row, dict) and _layer(row.get("name", "")) == DRAFT_LAYER)]
    new_index = _rewrite_index(lines, rows, header, removed)
    new_meta = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    partial = destination.with_name(f".{destination.name}.{uuid4().hex}.partial")
    writer = None
    try:
        writer = ModelWriter(str(partial), exclusive=True)
        for name in mf.names():
            if name == "meta":
                continue
            if name == "dense.index":
                writer.add_bytes(name, new_index)
            else:
                offset, size = mf.section(name)
                writer.add_file(name, str(source), offset, size)
        writer.add_bytes("meta", new_meta)
        writer.close()
        writer = None

        result = ModelFile(str(partial))
        if set(result.names()) != set(mf.names()):
            raise MigrationError(f"{destination}: output section names changed")
        for name in mf.names():
            if name not in ("meta", "dense.index") and result.sections[name][2] != mf.sections[name][2]:
                raise MigrationError(f"{destination}: output section {name} changed during streaming copy")
        checked, checked_meta, _, checked_rows = inspect_legacy_output(partial)
        if checked_meta["gguf_kv"].get("qwen4exp.block_count") != MAIN_BLOCKS:
            raise MigrationError(f"{destination}: output metadata did not normalize to {MAIN_BLOCKS} blocks")
        if any(_layer(name) == DRAFT_LAYER for name in checked_rows):
            raise MigrationError(f"{destination}: trailing draft entries remain in dense.index")
        if len(checked_meta.get("tensors", {})) != source_tensor_count - len(draft_tensors):
            raise MigrationError(f"{destination}: main metadata tensor directory did not shrink by the trailing records")
        if _hash_file(source) != source_digest:
            raise MigrationError(f"{source}: source bytes changed during migration; output was not published")
        _publish_exclusive(partial, destination)
        print(f"migrated {source.name} to {destination}: 40 main layers; separate MTP sections preserved and verified; "
              f"source SHA-256 unchanged ({source_digest})")
    except BaseException:
        if writer is not None:
            try:
                writer.f.close()
            except OSError:
                pass
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def inspect_legacy_output(path: pathlib.Path):
    """Validate the normalized result with the same structural and checksum rules."""
    mf = _container(path)
    try:
        meta = json.loads(mf.read("meta"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        _error(path, f"invalid output metadata JSON: {e}")
    kv = meta.get("gguf_kv", {})
    if kv.get("qwen4exp.block_count") != MAIN_BLOCKS or "qwen4exp.nextn_predict_layers" in kv:
        _error(path, "output Qwen4 metadata is not normalized")
    if any(key.startswith("qwen4exp.") and isinstance(value, list) and len(value) == LEGACY_BLOCKS
           for key, value in kv.items()):
        _error(path, "output metadata retains a 41-entry per-layer array")
    tensors = meta.get("tensors", {})
    if any(_layer(name) == DRAFT_LAYER for name in tensors):
        _error(path, "output metadata tensor table retains block 40")
    idx_lines, idx_rows, idx_header = _read_dense_index(path, mf.read("dense.index"), mf.section("dense")[1])
    if any(_layer(name) == DRAFT_LAYER for name in idx_rows):
        _error(path, "output dense.index retains a trailing draft record")
    _validate_layout(path, mf.read("experts.layout"), mf.section("experts")[1], set(range(MAIN_BLOCKS)), "main expert")
    _validate_mtp(path, mf, meta)
    return mf, meta, idx_lines, idx_rows


def _publish_exclusive(partial: pathlib.Path, destination: pathlib.Path):
    try:
        if os.name == "nt":
            os.rename(partial, destination)
        else:
            os.link(partial, destination)
    except FileExistsError:
        raise MigrationError(f"{destination}: output appeared during migration; it was not overwritten") from None
    finally:
        partial.unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=pathlib.Path, help="legacy Qwen4 .basalt source pack (read-only)")
    parser.add_argument("output", type=pathlib.Path, help="new, distinct .basalt copy; an existing file is refused")
    args = parser.parse_args(argv)
    try:
        migrate(args.input, args.output)
    except (MigrationError, OSError, ValueError, KeyError, TypeError) as e:
        print(f"migrate_qwen4_legacy: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
