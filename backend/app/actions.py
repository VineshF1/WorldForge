"""Per-peer action intake for the ``actions`` DataChannel.

Camera moves are replaceable state rather than events: the newest one wins.
``PICK_OBJECT`` is a short FIFO so a burst cannot build an unbounded backlog,
``STOP`` drops the pending camera move, and ``RESET`` outranks everything.
The world loop pulls at most one action per tick with :meth:`ActionQueue.next`.
"""

from collections import deque

CANONICAL_ACTIONS = frozenset(
    {
        "NONE",
        "MOVE_FORWARD",
        "MOVE_BACKWARD",
        "TURN_LEFT",
        "TURN_RIGHT",
        "PICK_OBJECT",
        "STOP",
        "RESET",
    }
)

CAMERA_ACTIONS = frozenset(
    {"MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT"}
)

PICK_LIMIT = 4


class ActionQueue:
    """Bounded action state for one peer connection.

    ``submit`` raises ``ValueError`` for a bad value and ``TypeError`` for a
    bad type; both carry the text that belongs in the ack's ``error`` field.
    The queue is unchanged when it raises.
    """

    def __init__(self) -> None:
        self._camera: str | None = None
        self._picks: deque[str] = deque()
        self._reset_pending = False
        self._last_seq = 0

    @property
    def last_seq(self) -> int:
        return self._last_seq

    @property
    def pending_picks(self) -> int:
        return len(self._picks)

    def submit(self, action: object, seq: object) -> None:
        if not isinstance(seq, int) or isinstance(seq, bool):
            raise TypeError("invalid seq")
        if not isinstance(action, str) or action not in CANONICAL_ACTIONS:
            raise ValueError("unknown action")
        if seq <= self._last_seq:
            raise ValueError("duplicate or out-of-order seq")

        if action in CAMERA_ACTIONS:
            self._camera = action
        elif action == "STOP":
            self._camera = None
        elif action == "PICK_OBJECT":
            if len(self._picks) >= PICK_LIMIT:
                raise ValueError("pick queue full")
            self._picks.append(action)
        elif action == "RESET":
            self._camera = None
            self._picks.clear()
            self._reset_pending = True

        self._last_seq = seq

    def next(self) -> str | None:
        """Pop the next action for the world loop, or ``None`` when idle.

        Order: a pending RESET, then queued picks in arrival order, then the
        latest camera move. A pick is consumed in one tick, so holding a
        movement key pauses for at most ``PICK_LIMIT`` ticks.
        """
        if self._reset_pending:
            self._reset_pending = False
            return "RESET"
        if self._picks:
            return self._picks.popleft()

        camera, self._camera = self._camera, None
        return camera
