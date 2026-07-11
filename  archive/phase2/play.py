"""
Unified front screen for the multi-game engine. Lists every game in the registry, you pick one, it plays
that game through the SAME GameCore + shared Renderer — no per-game UI fork.

    python play.py                 # interactive game-select menu (needs pygame + a display)
    python play.py --game pong     # skip the menu
    python play.py --game pong --smoke   # headless self-test (no display): step a few frames, exit

Controls: arrows move the effector (LEFT/RIGHT for Breakout, UP/DOWN for Pong), SPACE = FIRE.
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import GAMES, Renderer, NOOP, FIRE, UP, DOWN, LEFT, RIGHT


def select_game(preset=None):
    if preset:
        return preset
    names = list(GAMES)
    print("\n=== SELECT GAME ===")
    for i, n in enumerate(names):
        print(f"  [{i}] {n}")
    while True:
        s = input("choose> ").strip()
        if s.isdigit() and int(s) < len(names):
            return names[int(s)]
        if s in GAMES:
            return s


def smoke(game):
    """Headless verification: the menu dispatch + a short rollout, no display needed."""
    g = GAMES[game](); g.reset(0); r = Renderer(g, 84, 84, grayscale=True)
    rng = np.random.default_rng(0)
    for _ in range(120):
        info, _, done = g.step(int(rng.choice([NOOP, FIRE, UP, DOWN])))
        if done:
            g.reset(1)
    print(f"[smoke] {game}: dispatch OK, {len(info['entities'])} entities, frame {r.render().shape}")


DESC = {"pong": "vertical paddle · tracking opponent",
        "breakout": "horizontal paddle · brick field",
        "combat": "maze tank duel · turn, drive, fire",
        "space_invaders": "ship · ←/→ move, SPACE fire · clear the formation, dodge bombs"}


def select_screen():
    """Graphical FIRST SCREEN: pick a game (click or press its number). Returns the game name, or None to quit."""
    import pygame
    names = list(GAMES)
    W, H = 470, 120 + 66 * len(names)
    screen = pygame.display.set_mode((W, H)); pygame.display.set_caption("unified engine — select game")
    clock = pygame.time.Clock()
    f_title = pygame.font.SysFont("Arial", 30, bold=True)
    f_opt = pygame.font.SysFont("Arial", 22, bold=True); f_small = pygame.font.SysFont("Arial", 14)
    while True:
        screen.fill((14, 17, 22))
        t = f_title.render("SELECT GAME", True, (235, 240, 245)); screen.blit(t, (W // 2 - t.get_width() // 2, 26))
        mx, my = pygame.mouse.get_pos(); rects = []
        for i, n in enumerate(names):
            rect = pygame.Rect(46, 84 + i * 66, W - 92, 54); hover = rect.collidepoint(mx, my)
            pygame.draw.rect(screen, (52, 84, 126) if hover else (34, 40, 50), rect, border_radius=10)
            screen.blit(f_opt.render(f"{i + 1}.  {n}", True, (228, 234, 244)), (rect.x + 16, rect.y + 7))
            screen.blit(f_small.render(DESC.get(n, ""), True, (150, 160, 175)), (rect.x + 16, rect.y + 32))
            rects.append((rect, n))
        screen.blit(f_small.render(f"click or press 1-{len(names)}   ·   Esc to quit", True, (125, 135, 150)), (46, H - 30))
        pygame.display.flip()
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                return None
            if ev.type == pygame.KEYDOWN and pygame.K_1 <= ev.key < pygame.K_1 + len(names):
                return names[ev.key - pygame.K_1]
            if ev.type == pygame.MOUSEBUTTONDOWN:
                for rect, n in rects:
                    if rect.collidepoint(ev.pos):
                        return n
        clock.tick(30)


def play_interactive(game, record=None):
    """Play one game. Returns 'menu' (Esc) to go back to the selector, or 'quit' (window closed).
    record=PATH (combat only): log model-res frames + actions + events + true state per frame → .npz, so a HUMAN-
    played session (e.g. you getting hit by the opponent) becomes a labeled dataset for the rollout tests."""
    import pygame
    g = GAMES[game](); rn = 0; g.reset(rn)
    scale = 3; W, H = int(g.width * scale), int(g.height * scale)
    rend = Renderer(g, H, W, grayscale=False)
    rec = record and game == "combat"
    rec_rend = Renderer(g, 84, 84, grayscale=True) if rec else None
    frames, acts, rounds, events, player, opp, shells = [], [], [], [], [], [], []

    def _flush():
        if not rec or not frames:
            return
        np.savez(record, frames=np.array(frames, np.uint8), acts=np.array(acts, np.int64),
                 rounds=np.array(rounds, np.int64), events=np.array(events, object),
                 player=np.array(player, np.float32), opp=np.array(opp, np.float32),
                 shells=np.array(shells, object))
        nh = sum("opp_hit" in e for e in events); mh = sum("my_hit" in e for e in events)
        print(f"[record] saved {record}: {len(frames)} frames, {rn+1} rounds, you-got-hit×{nh}, you-hit×{mh}", flush=True)

    screen = pygame.display.set_mode((W, H)); pygame.display.set_caption(f"unified engine — {game}   (Esc: menu)")
    clock = pygame.time.Clock()
    while True:
        action = NOOP
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                _flush(); return "quit"
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                _flush(); return "menu"
        keys = pygame.key.get_pressed()
        # natural arrow mapping (2D for Combat; Pong uses UP/DOWN; Breakout's paddle is on DOWN/UP slots)
        if keys[pygame.K_UP]:    action = UP
        if keys[pygame.K_DOWN]:  action = DOWN
        if keys[pygame.K_LEFT]:  action = LEFT
        if keys[pygame.K_RIGHT]: action = RIGHT
        if keys[pygame.K_SPACE]: action = FIRE
        if rec:                                   # capture the frame the MODEL would see + true state, BEFORE stepping
            frames.append(rec_rend.render().copy()); acts.append(int(action)); rounds.append(rn)
            player.append([g.px, g.py, g.pth]); opp.append([g.ex, g.ey, g.eth])
            shells.append([(s["x"], s["y"], s["vx"], s["vy"], s["owner"]) for s in g.shells])
        info, _, done = g.step(action)
        if rec:
            events.append(list(info["events"]))
        if done:
            rn += 1; g.reset(rn)                  # a hit/round-end starts a fresh round
        surf = pygame.surfarray.make_surface(np.transpose(rend.render(), (1, 0, 2)))
        screen.blit(surf, (0, 0)); pygame.display.flip(); clock.tick(40)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", choices=list(GAMES), default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--record", default=None, help="combat only: save played session (frames+actions+events+true state) to this .npz")
    a = ap.parse_args()
    if a.smoke:
        smoke(a.game or list(GAMES)[0])
    else:
        import pygame
        pygame.init()
        try:
            if a.game:
                play_interactive(a.game, record=a.record)      # skip the menu
            else:
                while True:                                    # menu ↔ game loop
                    game = select_screen()
                    if game is None or play_interactive(game, record=a.record) == "quit":
                        break
        finally:
            pygame.quit()
