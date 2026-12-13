"""Read and validate a serving profile for the Windows wizard; emit JSON to stdout."""
from __future__ import annotations

import argparse
import json
import sys

from serve.config import _config_from_data, build_parser, read_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, metavar="FILE")
    args = ap.parse_args(argv)
    try:
        raw = read_config(args.config)
        _config_from_data(raw, args.config, build_parser())
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    print(json.dumps(raw, ensure_ascii=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
