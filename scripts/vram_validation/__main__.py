# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Command line of the validation harness: `uv run python -m scripts.vram_validation llamacpp --hardware gpu MODEL...`."""

import argparse
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from scripts.vram_validation.harness import parse_working_sets, read_registry, rebuild_table, run


def shell(command: str) -> str:
    """Run a shell command and return its output."""
    result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=900, check=False)
    return (result.stdout + result.stderr).strip()


def infra(method: str, path: str, body: dict[str, object] | None) -> tuple[int, object]:
    """Call Infra's admin API; the admin key and the address come from the environment and are never printed."""
    request = urllib.request.Request(
        os.environ.get("DF_INFRA_URL", "http://localhost:8086") + path,
        data=None if body is None else json.dumps(body).encode(),
        method=method,
        headers={"Authorization": "Bearer " + os.environ["DF_INFRA_ADMIN_API_KEY"], "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            return response.status, json.loads(response.read() or b"null")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors="replace")[:300]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the memory estimate of llama.cpp models against what Infra's load really holds")
    parser.add_argument("engine", choices=["llamacpp"])
    parser.add_argument("models", nargs="*", help="catalogue ids, as in static/llamacpp-min.json (none with --table-only)")
    parser.add_argument("--hardware", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--catalogue", type=Path, default=Path("static/llamacpp-min.json"))
    parser.add_argument("--out", type=Path, default=Path("vram_validation_out"))
    parser.add_argument(
        "--table-only",
        action="store_true",
        help="install nothing: write the table again from the files in --out, with the working sets of --working-set",
    )
    parser.add_argument(
        "--working-set",
        action="append",
        default=[],
        metavar="MODEL=MIB",
        help="the working set the memory-limit ladder found for a model; the CPU figure is compared with it (with --table-only)",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    registry = read_registry(args.catalogue)
    if args.table_only:
        print(rebuild_table(args.out, registry, parse_working_sets(args.working_set)))  # noqa: T201
    elif args.working_set:
        parser.error("--working-set needs --table-only: the ladder runs on an installed model, after the load has been measured")
    elif not args.models:
        parser.error("name at least one catalogue model")
    else:
        print(run(args.models, args.hardware, registry, infra, shell, args.out))  # noqa: T201
