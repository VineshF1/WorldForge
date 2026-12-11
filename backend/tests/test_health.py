from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_health_returns_contract_payload():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "worldforge-backend",
        "version": "0.1.0",
    }


def test_config_returns_public_values_only():
    response = client.get("/api/config")
    assert response.status_code == 200
    assert response.json() == {
        "signaling_url": "http://127.0.0.1:8000",
        "video_fps": 10,
        "frame_size": [640, 480],
    }


def test_cors_allows_frontend_origin():
    origin = "http://localhost:5173"
    response = client.get("/health", headers={"Origin": origin})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


def test_cors_blocks_unknown_origin():
    response = client.get(
        "/health", headers={"Origin": "http://not-allowed.example"}
    )
    assert "access-control-allow-origin" not in response.headers
