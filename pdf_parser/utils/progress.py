"""
Thin tqdm wrapper so the rest of the codebase never imports tqdm directly.
Swap this file to change the progress-reporting backend.
"""

from __future__ import annotations

from tqdm import tqdm


def make_progress_bar(total: int, desc: str = "Parsing") -> tqdm:
    """Return a configured tqdm progress bar.

    Args:
        total: Total number of iterations (pages).
        desc:  Label shown to the left of the bar.

    Returns:
        A tqdm instance.  Caller is responsible for calling .update() and
        .close() (or using it as a context manager).
    """
    return tqdm(
        total=total,
        desc=desc,
        unit="page",
        ncols=90,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
    )
