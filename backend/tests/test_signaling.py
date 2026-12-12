import json

from fastapi.testclient import TestClient

from backend.app import signaling
from backend.app.main import app
from backend.app.signaling import _pong_for

client = TestClient(app)


def test_offer_missing_sdp_returns_422():
    response = client.post("/offer", json={"type": "offer"})
    assert response.status_code == 422


def test_offer_wrong_type_returns_422():
    response = client.post("/offer", json={"sdp": "v=0\r\n", "type": "answer"})
    assert response.status_code == 422


def test_offer_malformed_sdp_returns_400():
    response = client.post("/offer", json={"sdp": "not-sdp", "type": "offer"})
    assert response.status_code == 400


def test_failed_negotiation_closes_peer_connection():
    response = client.post(
        "/offer",
        json={
            "sdp": "v=0\r\nm=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n",
            "type": "offer",
        },
    )
    assert response.status_code == 400
    assert signaling._peer_connections == set()


def test_pong_for_ping_echoes_t_and_adds_server_t():
    pong = json.loads(_pong_for('{"type":"ping","t":1234.5}'))
    assert pong["type"] == "pong"
    assert pong["t"] == 1234.5
    assert isinstance(pong["server_t"], int)


def test_pong_for_non_dict_json_returns_none():
    assert _pong_for("123") is None
    assert _pong_for("null") is None
    assert _pong_for('"ping"') is None
