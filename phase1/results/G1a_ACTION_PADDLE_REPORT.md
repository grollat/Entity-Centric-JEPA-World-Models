# G1a — action→paddle causal check

## Verdict: PASS — **action channel WORKS and the magnitude is ACCURATE.**
The single causal link the whole game depends on is wired and functioning: direction perfect,
clusters cleanly separated and ordered, and — after correcting a yardstick error — the response
*magnitude is accurate*, not attenuated.

### Yardstick correction (the "29% attenuation" was MY error, not the model's)
The first pass compared predicted paddle move against `stride × paddle_speed = 12px`, which assumes
the fed action is *held for all 3 ticks*. But the model is fed the **interval-start** action, and in
the data the other 2 ticks carry *different* actions (the policy varies tick-to-tick). A no-model
data check shows the **realized** paddle move per interval-start action is **−3.3px (LEFT) / +3.4px
(RIGHT)**, not ±12px. The model predicts ~3–4px → it **matches the data conditional**. There is no
attenuation; the slope-0.31 was the *correct* prediction of the real action→paddle relationship.
LESSON: measure the model against the **data's conditional**, not an idealized baseline — the same
wrong-baseline/confound discipline as the paddle-tracks-ball check. (No retrain was needed to learn
this; a free data-side measurement settled it.)

## Setup (confound broken)
256 **held-fixed-state counterfactuals**: encode a window, hold it FIXED, vary only the action
∈ {LEFT, STAY, RIGHT}, predict the paddle one step, decode paddle-x via a Ridge readout on the
paddle slot. Because the ball is identical across the three actions, a paddle difference cannot be
ball-reading (the corr-0.999 paddle-tracks-ball confound is structurally excluded). Protected
first-order checkpoint `entity_jepa_phaseB1_motion.pt` (0.53/5.43/beats-identity). No training.

## Measurements (in precondition order)
| gate | result | pass |
|---|---|---|
| (1) **Direction** | LEFT 100% left, RIGHT 100% right, STAY 100% ~unchanged | ✅ |
| (2) **Discriminability** | RIGHT > LEFT in **100%** of states; separation 6.9px ≫ STAY noise 1.7px (clusters separated, correctly ordered) | ✅ |
| (3) **Magnitude (vs correct yardstick)** | model ~3–4px/action ≈ **data conditional −3.3/+3.4px**; slope 0.31 is the correct prediction | ✅ accurate |
| (3b) **Curvature** | slope uniform across move sizes (0.37 small / 0.31 large); no mean-regression | ✅ uniform |

## Plot
`data/g1a_action_paddle.png` — left: 10 fixed states, predicted (o) RIGHT/STAY/LEFT clusters
correctly ordered but compressed vs true (x); right: predicted-vs-true one-step Δpaddle — points
sit on the correct side of 0 (direction right) but compressed toward 0 along y=x (magnitude ~29%).

## Interpretation
- **The action channel is not broken** — direction 100%, clusters separated and ordered, action is
  NOT ignored. The plumbing (action embedding → paddle effector slot) works. This de-risks the
  foundation of the control ladder.
- **The magnitude attenuation is most likely a stride artifact**, not a model defect: the predictor
  predicts a STRIDED step (stride 3 = 3 ticks), but a single action is fed, while the true paddle
  moves by the *sum of 3 ticks'* actions. The fed action determines ~1/3 of the movement → the model
  learned ~1/3 (29%) of the response. Direction is right because the fed action correlates with the
  movement direction. Fixable via per-tick action conditioning or stride-1, *if precision is needed*.
- **Control needs direction first** — a planner needs "LEFT moves the paddle left," which is perfect
  here. Whether the magnitude attenuation matters is a question for the ball-side gates (does the
  paddle reach the ball in time), not for this channel test.

## Confound check
Held-fixed-state counterfactual: ✅ the ball is identical across the three actions, so the paddle
separation is purely the action's effect — a pass here is not ball-reading in disguise.

## Next (STOP and report per spec — do not proceed to G1b without review)
The action channel works directionally. Per the spec's outcome map, this is "direction right,
clusters separate, magnitude off → proceed to the next control gate (G1b catch-vs-miss), velocity
precision is optional polish." Open question for review: the ~29% magnitude attenuation — treat as a
stride artifact and proceed to G1b, or first confirm by re-checking on stride-1 / per-tick actions?
