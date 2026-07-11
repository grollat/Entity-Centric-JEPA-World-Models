"""
Breakout EXPECTED BFO MODEL — the declarative yardstick the probe engine scores against.
Every gt_* reads the sim's privileged state (eval-only; NEVER a training signal). The engine
contains no game constants; all Breakout knowledge is here. Port = write the analogous file
for another game and run the same engine.

state schema: ball{x,y,vx,vy}, paddle{x,vx}, bricks (6x8 array), events[str], launched, lives.
"""
from jepa.bfo_probe import Continuant, Quality, Occurrent, Role, ExpectedModel

PADDLE_Y = 220.0


def _brick_cell(state, events):
    for e in events:
        if e.startswith("brick_hit"):
            rc = e[e.index("(") + 1:e.index(")")].split(",")
            return (float(rc[0]), float(rc[1]))
    return None


SPEC = ExpectedModel(
    continuants=[
        Continuant("ball", "slot", 0, gt_exists=lambda s: s["launched"],
                   gt_pos=lambda s: (s["ball"]["x"], s["ball"]["y"])),
        Continuant("paddle", "slot", 1, gt_exists=lambda s: True,
                   gt_pos=lambda s: (s["paddle"]["x"], PADDLE_Y)),
        Continuant("brick", "field", "all", gt_exists=lambda s: s["bricks"]),
    ],
    qualities=[
        Quality("ball.position", "ball", "continuous", gt=lambda s: [s["ball"]["x"], s["ball"]["y"]]),
        Quality("paddle.position", "paddle", "continuous", gt=lambda s: [s["paddle"]["x"], PADDLE_Y]),
        Quality("ball.velocity", "ball", "continuous", gt=lambda s: [s["ball"]["vx"], s["ball"]["vy"]], temporal=True),
        Quality("paddle.velocity", "paddle", "continuous", gt=lambda s: [s["paddle"]["vx"]], temporal=True),
        Quality("paddle.shape", "paddle", "continuous", gt=lambda s: [1.0], degenerate=True),
        Quality("brick.position", "brick", "continuous", gt=lambda s: [0.0], degenerate=True),
    ],
    occurrents=[
        Occurrent("paddle_bounce", gt_active=lambda s, e: "paddle_bounce" in e, participants=["ball", "paddle"]),
        Occurrent("wall_bounce", gt_active=lambda s, e: "wall_bounce" in e, participants=["ball"]),
        Occurrent("brick_destroy", gt_active=lambda s, e: any(x.startswith("brick_hit") for x in e),
                  participants=["ball", "brick"], gt_participant=_brick_cell),
        Occurrent("life_lost", gt_active=lambda s, e: "life_lost" in e, participants=["ball"]),
    ],
    roles=[
        Role("effector", realizer="action", gt_bearer=lambda s: "paddle"),
    ],
)
