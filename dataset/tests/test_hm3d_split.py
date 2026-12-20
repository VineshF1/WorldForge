"""Integrity tests for the committed HM3D train/val split metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path

from dataset.record_hm3d import build_split_schedule, load_config

SPLIT_PATH = Path(__file__).resolve().parents[1] / "metadata" / "hm3d_split.json"
TOP_LEVEL_KEYS = {
    "version",
    "source",
    "generated_date",
    "licence",
    "attribution",
    "splits",
}
SPLIT_KEYS = {"train", "val"}
SECTION_KEYS = {"scenes", "episode_ids"}


def load_split() -> dict:
    return json.loads(SPLIT_PATH.read_text(encoding="utf-8"))


def test_split_file_has_valid_keys_and_source() -> None:
    data = load_split()
    assert set(data) == TOP_LEVEL_KEYS
    assert data["version"] == "1.0"
    assert data["source"] == {"env_id": "habitat/hm3d-minival"}
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", data["generated_date"])
    assert "academic" in data["licence"].lower()
    assert "non-commercial" in data["licence"].lower()
    assert "Habitat" in data["attribution"]
    assert "HM3D" in data["attribution"]
    assert set(data["splits"]) == SPLIT_KEYS
    for split in SPLIT_KEYS:
        assert set(data["splits"][split]) == SECTION_KEYS


def test_split_file_matches_config_schedule() -> None:
    config = load_config()
    schedule = build_split_schedule(config, split="all")
    data = load_split()
    for split, config_key in (
        ("train", "train_scenes"),
        ("val", "val_scenes"),
    ):
        section = data["splits"][split]
        expected_scenes = {
            scene: [
                plan["episode_id"]
                for plan in schedule
                if plan["split"] == split and plan["scene"] == scene
            ]
            for scene in config["train_val"][config_key]
        }
        assert section["scenes"] == expected_scenes
        assert list(section["scenes"]) == config["train_val"][config_key]
        assert section["episode_ids"] == [
            plan["episode_id"] for plan in schedule if plan["split"] == split
        ]


def test_no_episode_is_claimed_twice_across_splits() -> None:
    data = load_split()
    claimed: list[str] = []
    for split in SPLIT_KEYS:
        section = data["splits"][split]
        nested = [
            episode_id
            for scene_episodes in section["scenes"].values()
            for episode_id in scene_episodes
        ]
        assert nested == section["episode_ids"]
        assert all(len(episodes) == 3 for episodes in section["scenes"].values())
        claimed.extend(section["episode_ids"])
    train_ids = set(data["splits"]["train"]["episode_ids"])
    val_ids = set(data["splits"]["val"]["episode_ids"])
    assert len(train_ids) == 21
    assert len(val_ids) == 9
    assert train_ids.isdisjoint(val_ids)
    assert len(claimed) == len(set(claimed)) == 30
    assert set(claimed) == {
        f"ep_{index:04d}" for index in range(1001, 1031)
    }
    assert "ep_0001" not in claimed
    assert "ep_0002" not in claimed
