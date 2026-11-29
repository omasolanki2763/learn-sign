"""Tests for the Task 8 runner's class-order lookup."""

import json

import pytest

from learnsign.verify.run_spike import SIGN_INDEX_MAP_FILE, gloss_names_by_index


def test_gloss_names_follow_dataset_map_not_alphabet(tmp_path):
    """Class order must come from the dataset's own map, even when it is not alphabetical."""
    (tmp_path / SIGN_INDEX_MAP_FILE).write_text(
        json.dumps({"zebra": 0, "apple": 1, "mom": 2}), encoding="utf-8"
    )
    assert gloss_names_by_index(tmp_path) == ["zebra", "apple", "mom"]


def test_missing_map_raises_instead_of_guessing(tmp_path):
    """A guessed order would silently mislabel every prediction, so refuse to run."""
    with pytest.raises(FileNotFoundError, match=SIGN_INDEX_MAP_FILE):
        gloss_names_by_index(tmp_path)


def test_map_with_gaps_is_rejected(tmp_path):
    """Indices must be exactly 0..n-1; a gap means the map and checkpoint cannot line up."""
    (tmp_path / SIGN_INDEX_MAP_FILE).write_text(json.dumps({"a": 0, "b": 2}), encoding="utf-8")
    with pytest.raises(ValueError, match="0..n-1"):
        gloss_names_by_index(tmp_path)
