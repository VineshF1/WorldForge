import json

import pytest

from backend.app.actions import PICK_LIMIT, ActionQueue
from backend.app.signaling import _action_ack


def test_camera_action_latest_wins():
    queue = ActionQueue()
    queue.submit("MOVE_FORWARD", 1)
    queue.submit("TURN_LEFT", 2)

    assert queue.next() == "TURN_LEFT"
    assert queue.next() is None


def test_stop_clears_pending_camera():
    queue = ActionQueue()
    queue.submit("MOVE_BACKWARD", 1)
    queue.submit("STOP", 2)

    assert queue.next() is None


def test_reset_clears_every_queue_and_returns_once():
    queue = ActionQueue()
    queue.submit("PICK_OBJECT", 1)
    queue.submit("MOVE_FORWARD", 2)
    queue.submit("RESET", 3)

    assert queue.next() == "RESET"
    assert queue.next() is None


def test_pick_runs_before_the_camera_move():
    queue = ActionQueue()
    queue.submit("MOVE_FORWARD", 1)
    queue.submit("PICK_OBJECT", 2)

    assert queue.next() == "PICK_OBJECT"
    assert queue.next() == "MOVE_FORWARD"


def test_duplicate_seq_is_ignored():
    queue = ActionQueue()
    queue.submit("MOVE_FORWARD", 7)

    with pytest.raises(ValueError, match="duplicate or out-of-order seq"):
        queue.submit("TURN_RIGHT", 7)

    assert queue.next() == "MOVE_FORWARD"


def test_out_of_order_seq_is_ignored():
    queue = ActionQueue()
    queue.submit("MOVE_FORWARD", 5)

    with pytest.raises(ValueError, match="duplicate or out-of-order seq"):
        queue.submit("TURN_RIGHT", 4)

    assert queue.next() == "MOVE_FORWARD"
    assert queue.last_seq == 5


def test_invalid_action_is_rejected_without_using_the_seq():
    queue = ActionQueue()

    with pytest.raises(ValueError, match="unknown action"):
        queue.submit("FLY", 1)
    assert queue.last_seq == 0

    queue.submit("MOVE_FORWARD", 1)
    assert queue.next() == "MOVE_FORWARD"


def test_pick_queue_is_bounded():
    queue = ActionQueue()
    for seq in range(1, PICK_LIMIT + 1):
        queue.submit("PICK_OBJECT", seq)
    assert queue.pending_picks == PICK_LIMIT

    with pytest.raises(ValueError, match="pick queue full"):
        queue.submit("PICK_OBJECT", PICK_LIMIT + 1)

    assert queue.pending_picks == PICK_LIMIT
    assert [queue.next() for _ in range(PICK_LIMIT)] == ["PICK_OBJECT"] * PICK_LIMIT
    assert queue.next() is None


def test_ack_accepts_a_valid_action():
    message = '{"type":"action","action":"MOVE_FORWARD","seq":12,"t":1234.5}'
    ack = json.loads(_action_ack(ActionQueue(), message))

    assert ack["type"] == "ack"
    assert ack["seq"] == 12
    assert ack["accepted"] is True
    assert isinstance(ack["server_t"], int)
    assert "error" not in ack


def test_ack_reports_an_unknown_action():
    ack = json.loads(
        _action_ack(ActionQueue(), '{"type":"action","action":"FLY","seq":3}')
    )

    assert ack["accepted"] is False
    assert ack["error"] == "unknown action"
    assert ack["seq"] == 3


def test_ack_reports_an_invalid_seq():
    ack = json.loads(_action_ack(ActionQueue(), '{"type":"action","action":"STOP"}'))

    assert ack["accepted"] is False
    assert ack["error"] == "invalid seq"


def test_ack_ignores_messages_that_are_not_actions():
    queue = ActionQueue()

    assert _action_ack(queue, '{"type":"ping","t":1.0}') is None
    assert _action_ack(queue, "not json") is None
    assert _action_ack(queue, "123") is None


def test_non_integer_seq_is_a_type_error():
    with pytest.raises(TypeError, match="invalid seq"):
        ActionQueue().submit("MOVE_FORWARD", "1")


def test_none_leaves_the_queue_alone():
    queue = ActionQueue()
    queue.submit("MOVE_FORWARD", 1)
    queue.submit("NONE", 2)

    assert queue.next() == "MOVE_FORWARD"
