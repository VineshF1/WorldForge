"""Smoke-test the Week 1 simulator and save labelled frames.

AI2-THOR is the preferred dataset, but it ships no Windows Unity build. On the
Day 1 Windows host this script therefore runs the declared ViZDoom fallback
(``deadly_corridor``). It renders at 320x240, resizes each frame once to the
128x128 dataset contract, and saves a frame to ``dataset/raw/_smoke/``.

Run from the repository root:

    python scripts/check_ai2thor.py
"""

from __future__ import annotations

from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "dataset" / "configs" / "vizdoom.yaml"
SMOKE_DIR = ROOT / "dataset" / "raw" / "_smoke"

# Canonical actions exercised from the deterministic episode start.
SMOKE_ACTIONS = ["NOOP", "MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "PICK_OBJECT"]

POSE_VARIABLES = [
    ("POSITION_X", "POSITION_X"),
    ("POSITION_Y", "POSITION_Y"),
    ("POSITION_Z", "POSITION_Z"),
    ("ANGLE", "ANGLE"),
]


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def enum_name(enum_type, member) -> str:
    members = getattr(enum_type, "__members__", None)
    if members:
        for name, value in members.items():
            if value == member:
                return name
    return str(member).rsplit(".", 1)[-1].rstrip(">")


def button_vector(button_names: list[str], wanted: list[str]) -> list[int]:
    wanted_set = set(wanted)
    return [1 if name in wanted_set else 0 for name in button_names]


def describe_pose(vzd, game, state) -> dict:
    if state is None or state.game_variables is None:
        return {}
    available = list(game.get_available_game_variables())
    values = list(state.game_variables)
    pose = {}
    for label, attribute in POSE_VARIABLES:
        variable = getattr(vzd.GameVariable, attribute)
        if variable in available:
            pose[label] = float(values[available.index(variable)])
    return pose


def save_frame(frame, name: str, frame_size: list[int]) -> Path:
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    path = SMOKE_DIR / f"{name}.png"
    image = Image.fromarray(frame)
    width, height = frame_size
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.BILINEAR)
    image.save(path)
    return path


def main() -> int:
    config = load_config()
    print("AI2-THOR has no Windows Unity build; running ViZDoom fallback.")
    print(f"Scenario: {config['scenario']}")

    try:
        import vizdoom as vzd
    except (ImportError, OSError) as error:
        message = str(error)
        print(f"ViZDoom failed to load: {message}")
        if "Application Control policy" in message or "DLL load failed" in message:
            print(
                "This host enforces Smart App Control, which blocks the "
                "unsigned vizdoom native extension."
            )
            print(
                "Disable Smart App Control or run on Linux/macOS/WSL/Docker. "
                "No frames were written."
            )
        return 3

    cfg_path = Path(vzd.scenarios_path) / config["config"]
    game = vzd.DoomGame()
    try:
        game.load_config(str(cfg_path))
        game.set_window_visible(False)
        game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
        game.set_screen_format(vzd.ScreenFormat.RGB24)

        for _, attribute in POSE_VARIABLES:
            game.add_available_game_variable(getattr(vzd.GameVariable, attribute))
        if vzd.Button.USE not in game.get_available_buttons():
            game.add_available_button(vzd.Button.USE)

        game.init()
        game.new_episode()
        state = game.get_state()
        frame = state.screen_buffer
        print(f"Frame shape: {frame.shape} dtype={frame.dtype}")
        frame_path = save_frame(frame, f"vizdoom_{config['scenario']}", config["frame_size"])
        saved = Image.open(frame_path)
        print(f"Saved frame: {frame_path} size={saved.size}")
        print(f"Start pose: {describe_pose(vzd, game, state)}")

        button_names = [enum_name(vzd.Button, b) for b in game.get_available_buttons()]
        action_map = config["action_map"]
        for canonical in SMOKE_ACTIONS:
            vector = button_vector(button_names, action_map[canonical])
            reward = game.make_action(vector, 1)
            state = game.get_state()
            if state is None:
                print(f"{canonical}: episode finished before a frame was produced.")
                break
            frame = state.screen_buffer
            print(
                f"{canonical} -> {action_map[canonical]}: "
                f"frame={frame.shape} dtype={frame.dtype} "
                f"reward={reward:.2f} pose={describe_pose(vzd, game, state)}"
            )
        return 0
    except Exception as error:  # noqa: BLE001 - surface the engine error directly
        print(f"ViZDoom smoke test failed: {error!r}")
        return 4
    finally:
        try:
            game.close()
        except Exception as error:  # noqa: BLE001 - best-effort cleanup
            print(f"Failed to close ViZDoom: {error!r}")


if __name__ == "__main__":
    raise SystemExit(main())
