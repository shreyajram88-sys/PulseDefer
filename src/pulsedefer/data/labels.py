"""Map PhysioNet beat symbols to PulseDefer classes."""

from collections import Counter
from collections.abc import Iterable, Mapping

CLASSES = ("N", "S", "V")

_AAMI = {
    **dict.fromkeys("NLRBejn", "N"),  # escape beats (e, j, n) count as N
    **dict.fromkeys("AaJS", "S"),
    **dict.fromkeys("VE", "V"),
    "F": "F",
    **dict.fromkeys("/fQ", "Q"),
}
_TARGET = {"N": "N", "S": "S", "V": "V", "F": "V"}


def aami_class(symbol: str) -> str | None:
    """AAMI class (N/S/V/F/Q), or None if the symbol is not a mapped beat."""
    return _AAMI.get(symbol)


def target_class(symbol: str) -> str | None:
    """Training class: F is merged into V; Q and non-beats return None."""
    return _TARGET.get(_AAMI.get(symbol, ""))


def count_targets(symbol_counts: Mapping[str, int] | Iterable[str]) -> Counter[str]:
    """Count training classes from raw symbols or from a symbol-to-count mapping."""
    out: Counter[str] = Counter(dict.fromkeys(CLASSES, 0))
    for symbol, n in Counter(symbol_counts).items():
        if (cls := target_class(symbol)) is not None:
            out[cls] += n
    return out
