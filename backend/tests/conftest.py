import pytest

from backend.app.active_scene import clear_active_scene


@pytest.fixture(autouse=True)
def _clear_active_scene():
    """The active scene is process-wide; keep tests independent."""
    clear_active_scene()
    yield
    clear_active_scene()
