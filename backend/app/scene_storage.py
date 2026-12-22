"""Safe lookup and deletion of uploaded scene directories.

Uploads live under the gitignored ``backend/uploads/<scene_id>/``. Any path
that touches them validates the id, resolves the target, and requires its
parent to be the uploads root, so cleanup can never remove a file outside it.
"""

import shutil
from pathlib import Path

from backend.app.active_scene import SCENE_ID_PATTERN


def scene_upload_dir(scene_id: str, uploads_dir: Path) -> Path | None:
    """Resolved ``uploads_dir/<scene_id>``, or ``None`` for an unsafe path."""
    if not isinstance(scene_id, str) or not SCENE_ID_PATTERN.fullmatch(scene_id):
        return None
    root = Path(uploads_dir).resolve()
    target = (root / scene_id).resolve()
    if target.parent != root:
        return None
    return target


def delete_scene_uploads(scene_id: str, uploads_dir: Path) -> bool:
    """Remove one uploaded scene directory; ``False`` when it was absent."""
    target = scene_upload_dir(scene_id, uploads_dir)
    if target is None or not target.is_dir():
        return False
    shutil.rmtree(target, ignore_errors=True)
    return not target.exists()
