"""
liteparse_engine — Node.js LiteParse CLI subprocess wrapper.

Public surface
──────────────
  - ``LiteParseResult``                : Container returned by ``run_liteparse``.
  - ``LiteParsePage`` / ``LiteParseBlock`` / ``LiteParseTable``
  - ``LiteParseKind``                  : Canonical block-type strings.
  - ``is_available()``                 : True iff `lit` is on PATH.
  - ``binary_version()``               : Memoised `lit --version`.
  - ``run_liteparse(pdf, ...)``        : One subprocess call per PDF.
  - ``parse_page_file(path)``          : Load + normalise one page JSON.
  - ``parse_page_dict(d)``             : Normalise one page dict.
  - ``parse_result(result)``           : Walk a LiteParseResult.

See ``liteparse_engine/README.md`` for the full architecture, install
instructions, and integration notes.

Offline guard
─────────────
The package activates ``lib.offline_guard.activate_offline_mode()`` on
import so transitive deps (huggingface_hub, transformers, anything
LiteParse's optional OCR fallback might load) stay offline. Idempotent.
"""

from lib.offline_guard import activate_offline_mode
activate_offline_mode()

from liteparse_engine.models import (
    LiteParseBlock,
    LiteParseKind,
    LiteParsePage,
    LiteParseTable,
)
from liteparse_engine.runner import (
    LiteParseResult,
    binary_version,
    is_available,
    run_liteparse,
)
from liteparse_engine.parser import (
    parse_page_dict,
    parse_page_file,
    parse_result,
)

__all__ = [
    # Models
    "LiteParseBlock",
    "LiteParseKind",
    "LiteParsePage",
    "LiteParseTable",
    # Runner
    "LiteParseResult",
    "binary_version",
    "is_available",
    "run_liteparse",
    # Parser
    "parse_page_dict",
    "parse_page_file",
    "parse_result",
]
