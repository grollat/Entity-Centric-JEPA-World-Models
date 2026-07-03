# FA.2.5 STEP 1 — perceived-seed detection quality (proposer vs eval-only groundtruth)

Can the PROPOSER's detections (no oracle) localize each game's role entities? Hungarian-matched to the
eval-only groundtruth within 8px. recall = true entities found; prec = detections that are real.

| game | recall | precision | median match err (px) | mean #det / #true |
|---|---|---|---|---|
| pong | 0.99 | 0.97 | 1.8 | 3.1 / 3.0 |
| breakout | 0.98 | 0.40 | 2.4 | 5.0 / 2.0 |
| combat | 0.88 | 0.64 | 2.2 | 4.0 / 2.9 |
| space_invaders | 0.46 | 0.43 | 4.0 | 7.0 / 6.6 |

Interpretation: recall≥0.8 + median-err≤~4px ⇒ the perceived seed can drive binding (proceed to
role→slot assignment + no-oracle binding). Low recall/precision ⇒ the wall is at perception, not the WM.
