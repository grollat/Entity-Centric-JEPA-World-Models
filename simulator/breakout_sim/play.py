"""
Playable Breakout on the breakout_sim core, with a START button that RECORDS every
session as an EpisodeRecord (source="human") into data/records_human/ — directly
usable by the data pipeline (and offset-rich for the english build, since a human
aiming strikes the ball across the whole paddle).

Run locally (needs a display):
    python -m breakout_sim.play

Controls: LEFT / RIGHT arrows move the paddle, SPACE launches the ball.
Click START to begin+record; the session auto-saves on win/loss; click again to replay.
"""
from __future__ import annotations

import glob
import os
import random
import sys

import numpy as np
import pygame

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from breakout_sim.core import (FIRE, LEFT, NOOP, RIGHT, BreakoutConfig,  # noqa: E402
                               BreakoutCore)
from breakout_sim.record import EpisodeRecord  # noqa: E402

REC_DIR = "data/records_human"
FPS = 40                                   # game ticks/sec (1 recorded action per tick)
ROW_COLORS = [(200, 72, 72), (198, 108, 58), (180, 122, 48), (162, 162, 42),
              (72, 160, 72), (66, 158, 130)]


def _draw_game(screen, core, sx, sy, oy):
    c = core.cfg
    screen.fill((0, 0, 0), (0, oy, int(c.width * sx), int(c.height * sy)))
    bw = core.brick_w; bh = core.brick_h
    for r in range(c.brick_rows):
        for col in range(c.brick_cols):
            if core.bricks[r, col]:
                x0 = (core.brick_left + col * bw) * sx; y0 = oy + (c.brick_top + r * bh) * sy
                pygame.draw.rect(screen, ROW_COLORS[r % len(ROW_COLORS)],
                                 (x0 + 1, y0 + 1, bw * sx - 2, bh * sy - 2))
    half = c.paddle_width / 2.0
    pygame.draw.rect(screen, (210, 210, 210),
                     ((core.paddle_x - half) * sx, oy + c.paddle_y * sy, c.paddle_width * sx, c.paddle_height * sy))
    rr = c.ball_radius
    pygame.draw.rect(screen, (255, 255, 255),
                     ((core.ball_x - rr) * sx, oy + (core.ball_y - rr) * sy, 2 * rr * sx, 2 * rr * sy))


def _button(screen, font, rect, label, hot):
    pygame.draw.rect(screen, (60, 140, 90) if hot else (40, 90, 60), rect, border_radius=8)
    pygame.draw.rect(screen, (200, 230, 200), rect, width=2, border_radius=8)
    t = font.render(label, True, (235, 245, 235))
    screen.blit(t, (rect.centerx - t.get_width() // 2, rect.centery - t.get_height() // 2))


def save_session(seed, cfg, actions, rewards, core):
    os.makedirs(REC_DIR, exist_ok=True)
    n = len(glob.glob(os.path.join(REC_DIR, "*.npz")))
    outcome = "loss" if core.lives <= 0 else ("win" if int(core.bricks.sum()) == 0 else "truncated")
    rec = EpisodeRecord(game_id=f"human_{n:04d}", seed=int(seed), config=cfg.to_dict(),
                        source="human", actions=list(actions), rewards=list(rewards),
                        outcome=outcome, total_return=float(sum(rewards)), length=len(actions))
    path = os.path.join(REC_DIR, f"session_{n:04d}.npz")
    rec.save(path)
    return path, outcome


def main():
    cfg = BreakoutConfig(max_steps=8000)   # doubled from the 4000 default: winning needs ~6500 ticks
    scale = 3
    sx = sy = scale
    W, Hbar = int(cfg.width * sx), 64
    Hgame = int(cfg.height * sy)
    pygame.init()
    screen = pygame.display.set_mode((W, Hbar + Hgame))
    pygame.display.set_caption("Breakout — human play + record")
    font = pygame.font.SysFont("menlo", 20); big = pygame.font.SysFont("menlo", 28, bold=True)
    clock = pygame.time.Clock()
    btn = pygame.Rect(W // 2 - 110, 14, 220, 36)

    state = "MENU"; core = None; seed = 0; actions = []; rewards = []; last_msg = "Click START to play + record"
    running = True
    while running:
        mouse = pygame.mouse.get_pos(); hot = btn.collidepoint(mouse)
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.MOUSEBUTTONDOWN and hot and state in ("MENU", "GAMEOVER"):
                seed = random.randint(0, 10 ** 9)
                core = BreakoutCore(cfg); core.reset(seed); actions = []; rewards = []
                state = "PLAYING"; last_msg = f"RECORDING session (seed {seed})"
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                running = False

        if state == "PLAYING":
            keys = pygame.key.get_pressed()
            if not core.info()["launched"]:
                a = FIRE if keys[pygame.K_SPACE] else (LEFT if keys[pygame.K_LEFT] else RIGHT if keys[pygame.K_RIGHT] else NOOP)
            else:
                a = LEFT if keys[pygame.K_LEFT] else RIGHT if keys[pygame.K_RIGHT] else NOOP
            info, r, term, trunc = core.step(a)
            actions.append(int(a)); rewards.append(float(r))
            if term or trunc or core.lives <= 0:
                path, outcome = save_session(seed, cfg, actions, rewards, core)
                last_msg = f"{outcome.upper()} — saved {os.path.basename(path)} ({len(actions)} ticks)"
                state = "GAMEOVER"

        # ---- render ----
        screen.fill((18, 18, 22))
        _button(screen, font, btn, "START + RECORD" if state != "PLAYING" else "RECORDING…", hot and state != "PLAYING")
        msg = big.render(last_msg, True, (230, 230, 120)) if state == "GAMEOVER" else font.render(last_msg, True, (180, 200, 220))
        screen.blit(font.render(last_msg, True, (180, 200, 220)), (12, Hbar - 22))
        if core is not None:
            _draw_game(screen, core, sx, sy, Hbar)
            sc = font.render(f"score {core.score}   lives {max(core.lives,0)}", True, (210, 210, 210))
            screen.blit(sc, (W - sc.get_width() - 12, 18))
        pygame.display.flip()
        clock.tick(FPS)
    pygame.quit()
    print(f"sessions saved in {REC_DIR}/")


if __name__ == "__main__":
    main()
