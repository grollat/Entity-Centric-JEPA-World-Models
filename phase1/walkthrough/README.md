# Architecture walkthrough

`entity_jepa_walkthrough.py` — the **whole live architecture in one readable file**, heavily
commented, that **runs**. The real code is spread across `jepa/{models,transporter,transporter_seed,
residual_field,gen2_geometric_read}.py`; this inlines the *inference path* of all of it as faithful
copies (matching parameter names), so the actual trained checkpoints load into it.

## Read it top-to-bottom
The header has the full pipeline diagram + scaffold status. Then, in order:

| § | stage | what it is |
|---|---|---|
| [1] | `CNNEncoder` | pixels → conv feature maps (conv1 fine/local, conv3 deep) |
| [2] | `Transporter` + `TransporterSeed` | **pixels-only** entity seed (rung-1): where the ball/paddle are, no privileged state |
| [3] | `ConditionalInit` + `EntityJEPA.bind_cond` | the binder — each slot reads features *at its position* → entity-centric latent `z (1,5,32)` |
| [4] | `RelationalPredictor` | the dynamics — self-attention over slots predicts the next state (frozen) |
| [5] | `residual_field` + `GeomCoupling` | GEN2 field-as-residual + the 3×3 bounce coupling (bounce works; write/routing open) |
| [7] | `main()` | loads the real checkpoints + a real frame and prints the flow |

## Run it
```
python -m walkthrough.entity_jepa_walkthrough
```
Prints the shape + a decoded position at every stage, e.g. `ball decoded FROM slot0 ≈ (89,192)` — proof
the latent is entity-centric, running on the actual trained weights.

It is a **reading aid**, not the training code: losses, the slot-attention binder, and the decoder
(all training-only) are omitted and loaded with `strict=False`.
