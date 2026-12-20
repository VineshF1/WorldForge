"""Process-wide pointer to the scene the WebRTC renderer should show.

The viewer sets it by fetching a built scene descriptor. Keeping it here, not
in a route module, lets ``signaling`` choose the renderer without importing the
HTTP layer. Ids pass the same pattern as the upload routes, so a stored id
cannot escape the uploads directory.
"""

import re
import threading

SCENE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_lock = threading.Lock()
_active_scene_id: str | None = None


def set_active_scene(scene_id: str | None) -> None:
    """Point the renderer at ``scene_id``; ``None`` clears it."""
    if scene_id is not None and not SCENE_ID_PATTERN.fullmatch(scene_id):
        raise ValueError("invalid scene id")
    global _active_scene_id
    with _lock:
        _active_scene_id = scene_id


def get_active_scene_id() -> str | None:
    with _lock:
        return _active_scene_id


def clear_active_scene() -> None:
    set_active_scene(None)
