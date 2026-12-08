# SPDX-FileCopyrightText: 2026 Patryk Orzechowski <patryk.orzechowski@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""PILOT_MAX_ITEMS shrinks retrieval caps and leaves the historical defaults alone."""

from __future__ import annotations

import pytest

from core.pilot import (
    cap,
    grounding_sentence_max,
    patent_max,
    piloting,
    role_max,
    target_max,
    target_min,
    trial_max,
    trial_page_size,
)


def test_defaults_match_the_historical_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PILOT_MAX_ITEMS", raising=False)
    assert piloting() is False
    assert cap(1000) == 1000
    assert target_max() == 1000
    assert target_min() == 20
    assert role_max(40) == 40
    assert trial_max() == 1000
    assert trial_page_size() == 200
    assert patent_max() == 100
    assert grounding_sentence_max() == 500


def test_pilot_max_items_caps_each_category(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PILOT_MAX_ITEMS", "30")
    assert piloting() is True
    assert target_max() == 30
    assert target_min() == 15
    assert role_max(40) == 7  # 30 // 4
    assert trial_max() == 30
    assert trial_page_size() == 30
    assert patent_max() == 30
    assert grounding_sentence_max() == 60


def test_direction_restore_is_an_increase() -> None:
    from schemas.evidence import Direction
    from services.evidence.drug_precedent import requested_effect

    assert Direction.RESTORE.value == "restore"
    assert requested_effect("restore") == "increase"


def test_cli_does_not_default_direction_to_unspecified() -> None:
    from run_analysis import build_parser

    parser = build_parser({"report": "report"})
    args = parser.parse_args(["BRCA1", "breast cancer"])
    assert args.direction is None
    restore = parser.parse_args(
        ["BRCA1", "breast cancer", "--direction", "restore", "--modality", "gene_therapy"]
    )
    assert restore.direction == "restore"
    assert restore.modality == "gene_therapy"
    with pytest.raises(SystemExit):
        parser.parse_args(["BRCA1", "breast cancer", "--direction", "unspecified"])
