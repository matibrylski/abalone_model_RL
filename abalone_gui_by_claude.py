"""
Abalone - play against your neural network in a proper game window.

    pip install pygame
    python abalone_gui.py

How to play:
  1. Click 1, 2 or 3 of your marbles (in a straight line).
  2. Green dots show where they can go. Orange rings mean "push".
  3. Click a dot to move. Click a selected marble again to unselect it.
"""
import math
import pathlib
import random

import numpy as np
import pygame
import pygame.gfxdraw
import torch as t

import game_code as gm
import main_neural_net as mnn

FOLDERPATH = "./models"
MODELINUSE = "SmallModel"  #if you want to play a different model please change this const.

# ------------------------------------------------------------------
# Look
# ------------------------------------------------------------------
WIDTH, HEIGHT = 1120, 800
BOARD_CENTRE = (420, 400)
SPACING = 74                          
MARBLE_R = int(SPACING * 0.42)
HOLE_R = int(SPACING * 0.40)

BG_TOP = (34, 40, 49)
BG_BOTTOM = (20, 24, 30)
FRAME_OUTER = (92, 58, 33)
FRAME_INNER = (133, 88, 52)
BOARD_WOOD = (196, 152, 102)
HOLE = (120, 86, 55)
HOLE_SHADOW = (92, 64, 40)
PANEL = (44, 51, 62)
PANEL_LINE = (66, 75, 89)
TEXT = (236, 238, 242)
TEXT_DIM = (160, 168, 180)
ACCENT = (98, 201, 132)               # green: possible move
PUSH = (245, 166, 35)                 # orange: push
SELECT = (88, 166, 255)               # blue: selected marble
LAST_MOVE = (255, 214, 102)           # yellow: the move just played

ANIM_MS = 380
BOT_DELAY_MS = 450

SQRT3 = math.sqrt(3)

def load_network(type):
    if type == "DenseModel":
        net = mnn.myDenseNetwork(mnn.DIM_IN)
        filename = "abalone_network.pt"
        path = pathlib.Path(FOLDERPATH) / filename
        try:
            net.load_state_dict(t.load(path, map_location="cpu"))
            print(f"Loaded {path}")
        except FileNotFoundError:
            print(f"{path} not found - the computer plays with an untrained network")
        net.to(mnn.device)
        net.eval()
        return net
    if type == "SmallModel":
        net = mnn.SmallDenseNetwork(mnn.DIM_IN)
        filename = "abalone_network_small.pt"
        path = pathlib.Path(FOLDERPATH) / filename
        try:
            net.load_state_dict(t.load(path, map_location="cpu"))
            print(f"Loaded {path}")
        except FileNotFoundError:
            print(f"{path} not found - the computer plays with an untrained network")
        net.to(mnn.device)
        net.eval()
        return net
    return None

# ------------------------------------------------------------------
# Coordinates: array cell [i, j]  <->  axial (q, r)  <->  pixels
# ------------------------------------------------------------------
def cell_to_pixel(i, j):
    q, r = j - 4, i - 4
    s = SPACING / SQRT3               # hexagon radius
    return (BOARD_CENTRE[0] + SQRT3 * s * (q + r / 2),
            BOARD_CENTRE[1] + 1.5 * s * r)


def pixel_to_cell(x, y):
    s = SPACING / SQRT3
    r = (y - BOARD_CENTRE[1]) / (1.5 * s)
    q = (x - BOARD_CENTRE[0]) / (SQRT3 * s) - r / 2
    z = -q - r
    rq, rr, rz = round(q), round(r), round(z)
    dq, dr, dz = abs(rq - q), abs(rr - r), abs(rz - z)
    if dq > dr and dq > dz:
        rq = -rr - rz
    elif dr > dz:
        rr = -rq - rz
    return int(rr) + 4, int(rq) + 4


def all_cells():
    return [(i, j) for i in range(9) for j in range(9) if gm.on_board(i, j)]


# ------------------------------------------------------------------
# Game logic (uses your game_code)
# ------------------------------------------------------------------
def legal_moves(board, player):
    normal, broadside = gm.find_all_moves(board, player)
    moves = []
    for m in normal + broadside:
        if len(m) in (3, 5):          # drop the player number if it is included
            m = m[1:]
        moves.append(m)
    return moves                      # (pos, dir) or (pos, dir, length, line_dir)


def apply_move(board, m):
    b = board.copy()
    if len(m) == 2:
        return gm.move(b, m[0], m[1])
    return gm.move_broadside(b, m[0], m[1], m[2], m[3])


def pos_to_cell(pos):
    q, r = pos
    return r + 4, q + 4


def own_marbles_moved(board, m, player):
    """The player's marbles that move, and the cells they move to."""
    i, j = pos_to_cell(m[0])
    cells = []
    if len(m) == 2:
        while gm.on_board(i, j) and board[i, j] == player and len(cells) < 3:
            cells.append((i, j))
            i, j = gm.step(i, j, m[1])
    else:
        for _ in range(m[2]):
            cells.append((i, j))
            i, j = gm.step(i, j, m[3])
    return cells, [gm.step(ci, cj, m[1]) for ci, cj in cells]


def all_marbles_moved(board, m):
    """Every marble that moves (own and pushed): list of (from_cell, to_cell, colour)."""
    i, j = pos_to_cell(m[0])
    out = []
    if len(m) == 2:                   # in-line: the whole row of marbles in front shifts
        while gm.on_board(i, j) and board[i, j] != 0:
            out.append(((i, j), gm.step(i, j, m[1]), int(board[i, j])))
            i, j = gm.step(i, j, m[1])
    else:
        for _ in range(m[2]):
            out.append(((i, j), gm.step(i, j, m[1]), int(board[i, j])))
            i, j = gm.step(i, j, m[3])
    return out


def lost(board, player):
    return int(gm.count_score(board)[player - 1])


# ------------------------------------------------------------------
# The computer player
# ------------------------------------------------------------------



def bot_choose(net, board, player):
    if not legal_moves(board, player):
        return None
    moves, afters, states, q_values = mnn.evaluate_moves(net, board, player)
    k = int(np.argmax(q_values))
    m = moves[k]
    if len(m) in (3, 5):
        m = m[1:]
    return m


# ------------------------------------------------------------------
# Drawing helpers
# ------------------------------------------------------------------
def make_marble(colour_dark, colour_light, radius, scale=4):
    """A shaded sphere, drawn big and scaled down for smooth edges."""
    R = radius * scale
    surf = pygame.Surface((2 * R + 2 * scale, 2 * R + 2 * scale), pygame.SRCALPHA)
    c = R + scale
    hx, hy = c - 0.35 * R, c - 0.38 * R          # where the light hits
    for k in range(R, 0, -1):
        f = k / R
        col = [int(colour_light[n] * (1 - f) ** 0.8 + colour_dark[n] * (1 - (1 - f) ** 0.8)) for n in range(3)]
        cx = c + (hx - c) * (1 - f)
        cy = c + (hy - c) * (1 - f)
        pygame.draw.circle(surf, col, (cx, cy), k)
    pygame.draw.circle(surf, (255, 255, 255, 150), (hx, hy), int(R * 0.16))   # shine
    size = (surf.get_width() // scale, surf.get_height() // scale)
    return pygame.transform.smoothscale(surf, size)


def make_shadow(radius, scale=4):
    R = radius * scale
    surf = pygame.Surface((2 * R + 8 * scale, 2 * R + 8 * scale), pygame.SRCALPHA)
    c = surf.get_width() // 2
    for k in range(R + 3 * scale, 0, -scale):
        a = int(70 * (1 - k / (R + 3 * scale)) ** 0.6)
        pygame.draw.circle(surf, (0, 0, 0, a), (c, c), k)
    size = (surf.get_width() // scale, surf.get_height() // scale)
    return pygame.transform.smoothscale(surf, size)


def aa_circle(surface, colour, centre, radius, width=0):
    x, y = int(round(centre[0])), int(round(centre[1]))
    if width == 0:
        pygame.gfxdraw.filled_circle(surface, x, y, radius, colour)
        pygame.gfxdraw.aacircle(surface, x, y, radius, colour)
    else:
        for w in range(width):
            pygame.gfxdraw.aacircle(surface, x, y, radius - w, colour)


def aa_polygon(surface, colour, points):
    pts = [(int(round(x)), int(round(y))) for x, y in points]
    pygame.gfxdraw.filled_polygon(surface, pts, colour)
    pygame.gfxdraw.aapolygon(surface, pts, colour)


def board_outline(margin):
    """The 6 corners of the board, pushed `margin` pixels outwards."""
    corners = [(0, 4), (0, 8), (4, 8), (8, 4), (8, 0), (4, 0)]
    pts = []
    for i, j in corners:
        x, y = cell_to_pixel(i, j)
        dx, dy = x - BOARD_CENTRE[0], y - BOARD_CENTRE[1]
        d = math.hypot(dx, dy)
        pts.append((x + dx / d * margin, y + dy / d * margin))
    return pts


def ease(u):
    return u * u * (3 - 2 * u)


class Button:
    def __init__(self, rect, label):
        self.rect = pygame.Rect(rect)
        self.label = label

    def draw(self, screen, font, hover):
        colour = (78, 140, 220) if hover else (64, 116, 190)
        pygame.draw.rect(screen, colour, self.rect, border_radius=10)
        txt = font.render(self.label, True, (255, 255, 255))
        screen.blit(txt, txt.get_rect(center=self.rect.center))


# ------------------------------------------------------------------
# The app
# ------------------------------------------------------------------
class AbaloneApp:
    def __init__(self, net):
        pygame.init()
        pygame.display.set_caption("Abalone - you vs. the computer")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.net = net

        fonts = "helveticaneue,helvetica,arial,dejavusans"
        self.f_title = pygame.font.SysFont(fonts, 44, bold=True)
        self.f_big = pygame.font.SysFont(fonts, 26, bold=True)
        self.f = pygame.font.SysFont(fonts, 20)
        self.f_small = pygame.font.SysFont(fonts, 16)

        self.marble_img = {1: make_marble((10, 10, 14), (120, 124, 135), MARBLE_R),
                           2: make_marble((176, 170, 158), (255, 255, 252), MARBLE_R)}
        self.mini_img = {1: make_marble((10, 10, 14), (120, 124, 135), 11),
                         2: make_marble((176, 170, 158), (255, 255, 252), 11)}
        self.shadow = make_shadow(MARBLE_R)
        self.background = self.make_background()

        self.btn_new = Button((780, 640, 300, 50), "New game")
        self.btn_side = Button((780, 702, 300, 50), "Swap colours")
        self.human = 1
        self.new_game()

    # ---------- setup ----------
    def make_background(self):
        bg = pygame.Surface((WIDTH, HEIGHT))
        for y in range(HEIGHT):
            f = y / HEIGHT
            col = [int(BG_TOP[n] * (1 - f) + BG_BOTTOM[n] * f) for n in range(3)]
            pygame.draw.line(bg, col, (0, y), (WIDTH, y))
        # board frame
        aa_polygon(bg, (12, 14, 18), [(x + 6, y + 10) for x, y in board_outline(70)])  # drop shadow
        aa_polygon(bg, FRAME_OUTER, board_outline(70))
        aa_polygon(bg, FRAME_INNER, board_outline(58))
        aa_polygon(bg, BOARD_WOOD, board_outline(48))
        for i, j in all_cells():
            x, y = cell_to_pixel(i, j)
            aa_circle(bg, HOLE_SHADOW, (x, y - 2), HOLE_R)
            aa_circle(bg, HOLE, (x, y + 1), HOLE_R - 2)
        # side panel
        pygame.draw.rect(bg, PANEL, (760, 30, 340, 740), border_radius=18)
        return bg

    def new_game(self):
        self.bot = 3 - self.human
        self.board = gm.starting_pos()
        self.selected = []
        self.targets = {}             # target cell -> list of moves
        self.last_move_cells = []
        self.anim = None
        self.winner = 0
        self.bot_due = None
        self.status = "Click one of your marbles"
        if self.bot == 1:             # the computer plays black and starts
            self.status = "The computer is thinking..."
            self.bot_due = pygame.time.get_ticks() + BOT_DELAY_MS

    # ---------- selection ----------
    def update_targets(self):
        self.targets = {}
        if not self.selected:
            return
        for m in legal_moves(self.board, self.human):
            cells, dests = own_marbles_moved(self.board, m, self.human)
            if set(cells) != set(self.selected):
                continue
            for d in dests:
                if d not in self.selected and gm.on_board(*d):
                    self.targets.setdefault(d, []).append(m)

    def choose_among(self, moves, click):
        """Broadside moves can share a target cell: take the one pointing towards the click."""
        if len(moves) == 1:
            return moves[0]
        cx = np.mean([cell_to_pixel(*c)[0] for c in self.selected])
        cy = np.mean([cell_to_pixel(*c)[1] for c in self.selected])

        def score(m):
            x0, y0 = cell_to_pixel(4, 4)
            x1, y1 = cell_to_pixel(*gm.step(4, 4, m[1]))
            return (click[0] - cx) * (x1 - x0) + (click[1] - cy) * (y1 - y0)
        return max(moves, key=score)

    # ---------- moves + animation ----------
    def start_move(self, m, player):
        movers = all_marbles_moved(self.board, m)
        after = apply_move(self.board, m)
        self.anim = {"start": pygame.time.get_ticks(), "movers": movers,
                     "after": after, "player": player}
        self.selected, self.targets = [], {}

    def finish_animation(self):
        self.board = self.anim["after"]
        player = self.anim["player"]
        self.last_move_cells = [to for frm, to, col in self.anim["movers"]
                                if col == player and gm.on_board(*to)]
        self.anim = None
        if lost(self.board, 1) >= 6:
            self.winner = 2
        elif lost(self.board, 2) >= 6:
            self.winner = 1
        if self.winner:
            self.status = "You win!" if self.winner == self.human else "The computer wins!"
            return
        if player == self.human:
            self.status = "The computer is thinking..."
            self.bot_due = pygame.time.get_ticks() + BOT_DELAY_MS
        else:
            self.status = "Your turn: pick your marbles"
            if not legal_moves(self.board, self.human):
                self.status = "No legal moves: it's a draw"
                self.winner = -1

    def bot_turn(self):
        self.bot_due = None
        m = bot_choose(self.net, self.board, self.bot)
        if m is None:
            self.status = "No legal moves: it's a draw"
            self.winner = -1
            return
        self.start_move(m, self.bot)

    # ---------- input ----------
    def busy(self):
        return self.anim is not None or self.bot_due is not None

    def on_click(self, pos, button):
        if self.btn_new.rect.collidepoint(pos):
            self.new_game()
            return
        if self.btn_side.rect.collidepoint(pos):
            self.human = 3 - self.human
            self.new_game()
            return
        if self.busy() or self.winner:
            return
        if button == 3:               # right click: clear selection
            self.selected, self.targets = [], {}
            self.status = "Click one of your marbles"
            return

        cell = pixel_to_cell(*pos)
        if not gm.on_board(*cell):
            return
        x, y = cell_to_pixel(*cell)
        if math.hypot(pos[0] - x, pos[1] - y) > SPACING * 0.55:
            return                    # clicked the frame, not a cell

        if cell in self.targets:      # a move!
            self.start_move(self.choose_among(self.targets[cell], pos), self.human)
            self.status = ""
            return
        if cell in self.selected:     # unselect
            self.selected.remove(cell)
        elif self.board[cell] == self.human:
            if len(self.selected) >= 3:
                self.selected = []
            self.selected.append(cell)
        else:
            self.selected = []
        self.update_targets()
        if not self.selected:
            self.status = "Click one of your marbles"
        elif self.targets:
            self.status = "Click a green dot to move"
        else:
            self.status = "Those can't move together"

    # ---------- drawing ----------
    def draw_marble(self, colour, x, y, alpha=255):
        img = self.marble_img[colour]
        sh = self.shadow
        if alpha < 255:
            img = img.copy()
            img.set_alpha(alpha)
            sh = sh.copy()
            sh.set_alpha(alpha)
        self.screen.blit(sh, sh.get_rect(center=(x + 3, y + 5)))
        self.screen.blit(img, img.get_rect(center=(x, y)))

    def draw_board(self):
        moving_from = set()
        if self.anim:
            moving_from = {frm for frm, to, col in self.anim["movers"]}

        for c in self.last_move_cells:
            x, y = cell_to_pixel(*c)
            aa_circle(self.screen, LAST_MOVE, (x, y), MARBLE_R + 5, width=3)

        for i, j in all_cells():
            if self.board[i, j] and (i, j) not in moving_from:
                x, y = cell_to_pixel(i, j)
                self.draw_marble(int(self.board[i, j]), x, y)

        for c in self.selected:
            x, y = cell_to_pixel(*c)
            aa_circle(self.screen, SELECT, (x, y), MARBLE_R + 4, width=4)

        for c in self.targets:
            x, y = cell_to_pixel(*c)
            if self.board[c] == 0:
                aa_circle(self.screen, ACCENT, (x, y), 11)
            else:
                aa_circle(self.screen, PUSH, (x, y), MARBLE_R + 4, width=4)

        if self.anim:
            u = ease(min(1.0, (pygame.time.get_ticks() - self.anim["start"]) / ANIM_MS))
            for frm, to, col in self.anim["movers"]:
                x0, y0 = cell_to_pixel(*frm)
                x1, y1 = cell_to_pixel(*to)
                alpha = 255 if gm.on_board(*to) else int(255 * (1 - u))   # falls off: fade out
                self.draw_marble(col, x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, alpha)

    def draw_text(self, text, font, colour, pos, center=False):
        img = font.render(text, True, colour)
        rect = img.get_rect(center=pos) if center else img.get_rect(topleft=pos)
        self.screen.blit(img, rect)

    def draw_panel(self, mouse):
        x0 = 790
        self.draw_text("ABALONE", self.f_title, TEXT, (x0, 52))
        self.draw_text("Push 6 of your opponent's", self.f_small, TEXT_DIM, (x0, 108))
        self.draw_text("marbles off the board to win.", self.f_small, TEXT_DIM, (x0, 128))

        # the two players and how many marbles each has pushed off
        rows = [(self.human, "You"), (self.bot, "Computer")]
        y = 178
        for colour, name in rows:
            pushed = lost(self.board, 3 - colour)
            turn = (not self.winner and not self.anim and
                    ((colour == self.human and not self.bot_due) or (colour == self.bot and self.bot_due)))
            box = pygame.Rect(x0 - 12, y - 10, 316, 96)
            pygame.draw.rect(self.screen, (58, 66, 80) if turn else PANEL, box, border_radius=12)
            if turn:
                pygame.draw.rect(self.screen, ACCENT, box, width=2, border_radius=12)
            img = self.mini_img[colour]
            self.screen.blit(img, img.get_rect(center=(x0 + 12, y + 16)))
            self.draw_text(name, self.f_big, TEXT, (x0 + 34, y + 2))
            self.draw_text(f"{min(pushed, 6)} / 6", self.f_big, TEXT, (x0 + 255, y + 16), center=True)
            # trophy row: the opponent marbles this player pushed off
            for k in range(6):
                cx, cy = x0 + 14 + k * 30, y + 58
                if k < pushed:
                    img = self.mini_img[3 - colour]
                    self.screen.blit(img, img.get_rect(center=(cx, cy)))
                else:
                    aa_circle(self.screen, PANEL_LINE, (cx, cy), 10, width=2)
            y += 114

        # status message
        pygame.draw.line(self.screen, PANEL_LINE, (x0, 420), (x0 + 270, 420), 2)
        colour = ACCENT if self.winner == self.human else TEXT
        self.draw_text(self.status, self.f, colour, (x0, 438))

        # little legend
        y = 500
        aa_circle(self.screen, ACCENT, (x0 + 10, y + 11), 8)
        self.draw_text("a place you can move to", self.f_small, TEXT_DIM, (x0 + 30, y + 2))
        aa_circle(self.screen, PUSH, (x0 + 10, y + 41), 10, width=3)
        self.draw_text("push an opponent marble", self.f_small, TEXT_DIM, (x0 + 30, y + 32))
        aa_circle(self.screen, LAST_MOVE, (x0 + 10, y + 71), 10, width=3)
        self.draw_text("the last move", self.f_small, TEXT_DIM, (x0 + 30, y + 62))
        self.draw_text("Right-click to unselect", self.f_small, TEXT_DIM, (x0, y + 96))

        self.btn_new.draw(self.screen, self.f, self.btn_new.rect.collidepoint(mouse))
        self.btn_side.draw(self.screen, self.f, self.btn_side.rect.collidepoint(mouse))

    def draw_winner_banner(self):
        if self.winner <= 0 or self.anim:
            return
        text = "You win!" if self.winner == self.human else "The computer wins!"
        banner = pygame.Surface((560, 130), pygame.SRCALPHA)
        pygame.draw.rect(banner, (20, 24, 30, 225), banner.get_rect(), border_radius=20)
        self.screen.blit(banner, banner.get_rect(center=BOARD_CENTRE))
        self.draw_text(text, self.f_title, ACCENT if self.winner == self.human else PUSH,
                       (BOARD_CENTRE[0], BOARD_CENTRE[1] - 14), center=True)
        self.draw_text("Click 'New game' to play again", self.f, TEXT_DIM,
                       (BOARD_CENTRE[0], BOARD_CENTRE[1] + 36), center=True)

    def draw(self):
        mouse = pygame.mouse.get_pos()
        self.screen.blit(self.background, (0, 0))
        self.draw_board()
        self.draw_panel(mouse)
        self.draw_winner_banner()
        pygame.display.flip()

    # ---------- main loop ----------
    def update(self):
        now = pygame.time.get_ticks()
        if self.anim and now - self.anim["start"] >= ANIM_MS:
            self.finish_animation()
        if self.bot_due is not None and not self.anim and now >= self.bot_due:
            self.bot_turn()

    def run(self):
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
                if event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
                    self.on_click(event.pos, event.button)
            self.update()
            self.draw()
            self.clock.tick(60)


if __name__ == "__main__":
    AbaloneApp(load_network(MODELINUSE)).run()
