# SPDX-FileCopyrightText: 2026 Patryk Orzechowski <patryk.orzechowski@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""Optional retrieval throttle for a small local pilot.

``PILOT_MAX_ITEMS`` caps per-category retrieval (PubMed, trials, patents, grounding).
Unset, every helper returns the historical default, so a normal run is unchanged.
The value is read from the environment at call time; ``load_dotenv`` runs at import
so a ``.env`` is visible before the retrieval modules bind their constants. Set the
variable before the Python process starts — the retrieval modules snapshot these
helpers when they are imported.

A capped run must also pass ``--force-refresh``. The evidence cache is keyed on the
retrieval version, not on this cap, and would otherwise replay an earlier full pull.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def piloting() -> bool:
    """True when ``PILOT_MAX_ITEMS`` is a positive integer."""
    raw = os.environ.get("PILOT_MAX_ITEMS", "")
    return raw.isdigit() and int(raw) > 0


def cap(default: int) -> int:
    """``default``, or ``min(default, PILOT_MAX_ITEMS)`` when that variable is set."""
    raw = os.environ.get("PILOT_MAX_ITEMS", "")
    if raw.isdigit() and int(raw) > 0:
        return min(default, int(raw))
    return default


def target_max() -> int:
    """Main PubMed query cap. Historical default 1000."""
    return cap(1000)


def target_min() -> int:
    """Widen the PubMed query when fewer than this many papers come back.

    Unset, this stays 20. While piloting it shrinks with the cap (at least 5) so a
    30-item pull is not immediately widened back to the full query.
    """
    if not piloting():
        return 20
    return min(20, max(5, target_max() // 2))


def role_max(default: int) -> int:
    """A target-level PubMed role query. Unset, ``default`` is kept.

    While piloting, each role query takes a quarter of the cap (at least 1). Dividing
    only while piloting keeps the historical 30–40 paper role queries.
    """
    if not piloting():
        return default
    return max(1, cap(default) // 4)


def trial_max() -> int:
    return cap(1000)


def trial_page_size() -> int:
    return min(200, trial_max())


def patent_max() -> int:
    return cap(100)


def grounding_sentence_max() -> int:
    """Sentences read per run. Unset, 500. While piloting, twice the item cap."""
    if not piloting():
        return 500
    return cap(500) * 2
