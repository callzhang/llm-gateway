#!/usr/bin/env python3
"""Let vLLM's compact structured output keep one space after "," and ":".

From 0.35, disable_any_whitespace forces separators (",", ":").  On the same
120 memory-extraction requests Qwen3.8-27B then left 27.5% of answers with an
entity that no edge mentions (15% on 0.29, 17% with the spaces back;
2026-12-05).  This adds an opt-in, GATEWAY_JSON_SPACED_SEPARATORS=1, to the
installed backend.  It is idempotent and does nothing to a vLLM that does not
force the compact form (0.29), so the launchers run it before every start and
an engine upgrade cannot silently drop it.

    patch_vllm_json_separators.py /path/to/env/bin/vllm
"""

import os
import sys
import tempfile
from pathlib import Path

MARKER = "GATEWAY_JSON_SPACED_SEPARATORS"
STOCK = '        separators = (",", ":") if self.disable_any_whitespace else None\n'
PATCHED = STOCK + (
    f'        if separators and __import__("os").environ.get("{MARKER}") == "1":\n'
    '            separators = (", ", ": ")  # llm-gateway\n'
)


def patch(source: str) -> str | None:
    """Return the patched source, or None when there is nothing to change."""
    if MARKER in source or source.count(STOCK) != 1:
        return None
    return source.replace(STOCK, PATCHED)


def backends(vllm_bin: str) -> list[Path]:
    env = Path(vllm_bin).parent.parent
    return sorted(env.glob("lib/python*/site-packages/vllm/v1/structured_output/backend_xgrammar.py"))


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    found = backends(argv[1])
    if not found:
        print(f"WARNING: no xgrammar backend found next to {argv[1]}", file=sys.stderr)
    for path in found:
        source = path.read_text(encoding="utf-8")
        patched = patch(source)
        if patched is None:
            if MARKER not in source and '(",", ":")' in source:
                print(f"WARNING: {path} forces compact JSON in a form this patch does not know", file=sys.stderr)
            continue
        # Atomic: another replica may be importing the file right now.
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
            tmp.write(patched)
        os.chmod(tmp.name, path.stat().st_mode & 0o777)
        os.replace(tmp.name, path)
        print(f"patched {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
