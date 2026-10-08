"""
game.py
-------
Pygame ile yazılmış, hem insanın hem de yapay zekanın oynayabileceği
Yılan oyunu. Görsel olarak "büyük" ve hoş görünsün diye gradyan arka
plan, ızgara çizgileri, yuvarlatılmış yılan gövdesi, gözlü yılan başı,
elma şeklinde yem ve üstte bir bilgi (HUD) çubuğu var.

Bu dosya iki modda çalışır:
  - human=True  -> insan, ok tuşlarıyla oynar.
  - human=False -> play_step(action) ile dışarıdan (agent.py'den) yönetilir.
    action = [1,0,0] düz git, [0,1,0] sağa dön, [0,0,1] sola dön
    (yönler yılanın BAKTIĞI yöne göre görelidir; klasik RL-snake yaklaşımı)
"""

from __future__ import annotations
import pygame
import random
from enum import Enum
from collections import namedtuple

pygame.init()
FONT_BIG = pygame.font.SysFont("segoeui", 34, bold=True)
FONT = pygame.font.SysFont("segoeui", 22, bold=True)
FONT_SMALL = pygame.font.SysFont("segoeui", 16)


class Direction(Enum):
    RIGHT = 0
    DOWN = 1
    LEFT = 2
    UP = 3


# Saat yönünde sıralı yön listesi -> sağa/sola dönüşü kolayca hesaplamak için
CLOCKWISE = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]

Point = namedtuple("Point", "x, y")

BLOCK_SIZE = 20
HUD_HEIGHT = 64

# --- Renk paleti (koyu tema) --------------------------------------------
BG_TOP = (18, 22, 30)
BG_BOTTOM = (10, 12, 18)
GRID_LINE = (28, 33, 43)
HUD_BG = (14, 16, 22)
HUD_BORDER = (46, 204, 113)
TEXT_MAIN = (235, 235, 240)
TEXT_DIM = (140, 148, 160)
SNAKE_HEAD = (76, 209, 145)
SNAKE_BODY_A = (46, 170, 122)
SNAKE_BODY_B = (35, 140, 100)
SNAKE_OUTLINE = (12, 40, 30)
FOOD_COLOR = (231, 76, 60)
FOOD_LEAF = (67, 176, 96)
EYE_WHITE = (255, 255, 255)
EYE_PUPIL = (20, 20, 20)


class SnakeGame:
    def __init__(self, w=640, h=480, render=True, human=False, speed=40):
        self.w = w
        self.h = h
        self.render_enabled = render
        self.human = human
        self.speed = speed

        self.display = None
        self.clock = None
        if self.render_enabled or self.human:
            self.display = pygame.display.set_mode((self.w, self.h + HUD_HEIGHT))
            pygame.display.set_caption("Yılan - Pekiştirmeli Öğrenme")
            self.clock = pygame.time.Clock()
            self._bg_cache = self._build_gradient_bg()

        # HUD'da gösterilecek dış bilgiler (trainer tarafından set edilir)
        self.hud_info = {}

        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        self.direction = Direction.RIGHT
        self.head = Point(self.w / 2, self.h / 2)
        self.snake = [
            self.head,
            Point(self.head.x - BLOCK_SIZE, self.head.y),
            Point(self.head.x - 2 * BLOCK_SIZE, self.head.y),
        ]
        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0

    def _place_food(self):
        x = random.randint(0, (self.w - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        y = random.randint(0, (self.h - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        self.food = Point(x, y)
        if self.food in self.snake:
            self._place_food()

    # ------------------------------------------------------------------
    def play_step(self, action=None):
        """
        Bir oyun adımı ilerlet.
        human=True ise klavyeden okunur, action parametresi yok sayılır.
        human=False ise action = [düz, sağ, sol] one-hot listesi beklenir.
        Dönüş: (reward, game_over, score)
        """
        self.frame_iteration += 1

        if self.display is not None:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    raise SystemExit

        if self.human:
            self._handle_human_input()
        else:
            self._move_ai(action)
        self.snake.insert(0, self.head)

        reward = 0
        game_over = False

        # Uzunluğa göre ölçeklenen zaman aşımı: yılan amaçsızca dönüp
        # durmasın diye, belli bir süre yem yemezse oyun biter.
        timeout = 100 * len(self.snake)
        if self._is_collision() or self.frame_iteration > timeout:
            game_over = True
            reward = -10
            if not self.human:
                self._render()
            return reward, game_over, self.score

        if self.head == self.food:
            self.score += 1
            reward = 10
            self._place_food()
        else:
            self.snake.pop()

        self._render()
        return reward, game_over, self.score

    # ------------------------------------------------------------------
    def _handle_human_input(self):
        keys = pygame.key.get_pressed()
        new_dir = self.direction
        if keys[pygame.K_LEFT] and self.direction != Direction.RIGHT:
            new_dir = Direction.LEFT
        elif keys[pygame.K_RIGHT] and self.direction != Direction.LEFT:
            new_dir = Direction.RIGHT
        elif keys[pygame.K_UP] and self.direction != Direction.DOWN:
            new_dir = Direction.UP
        elif keys[pygame.K_DOWN] and self.direction != Direction.UP:
            new_dir = Direction.DOWN
        self.direction = new_dir
        self._advance_head(self.direction)

    def _move_ai(self, action):
        """action: [1,0,0]=düz, [0,1,0]=sağa dön, [0,0,1]=sola dön"""
        idx = CLOCKWISE.index(self.direction)

        if action is None or list(action) == [1, 0, 0]:
            new_dir = CLOCKWISE[idx]
        elif list(action) == [0, 1, 0]:
            new_dir = CLOCKWISE[(idx + 1) % 4]        # sağa dön
        else:
            new_dir = CLOCKWISE[(idx - 1) % 4]        # sola dön

        self.direction = new_dir
        self._advance_head(self.direction)

    def _advance_head(self, direction: Direction):
        x, y = self.head.x, self.head.y
        if direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif direction == Direction.UP:
            y -= BLOCK_SIZE
        self.head = Point(x, y)

    # ------------------------------------------------------------------
    def is_collision(self, pt=None):
        """Dışarıdan (agent) da çağrılabilen genel çarpışma kontrolü."""
        return self._is_collision(pt)

    def _is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        if pt.x >= self.w or pt.x < 0 or pt.y >= self.h or pt.y < 0:
            return True
        if pt in self.snake[1:]:
            return True
        return False

    # ------------------------------------------------------------------
    # GÖRSEL ÇİZİM
    # ------------------------------------------------------------------
    def _build_gradient_bg(self):
        """Oyun alanı için dikey gradyan arka planı önceden hesapla (performans)."""
        surf = pygame.Surface((self.w, self.h))
        for y in range(self.h):
            t = y / max(1, self.h - 1)
            r = int(BG_TOP[0] + (BG_BOTTOM[0] - BG_TOP[0]) * t)
            g = int(BG_TOP[1] + (BG_BOTTOM[1] - BG_TOP[1]) * t)
            b = int(BG_TOP[2] + (BG_BOTTOM[2] - BG_TOP[2]) * t)
            pygame.draw.line(surf, (r, g, b), (0, y), (self.w, y))
        for gx in range(0, self.w, BLOCK_SIZE):
            pygame.draw.line(surf, GRID_LINE, (gx, 0), (gx, self.h))
        for gy in range(0, self.h, BLOCK_SIZE):
            pygame.draw.line(surf, GRID_LINE, (0, gy), (self.w, gy))
        return surf

    def _render(self):
        if not self.render_enabled and not self.human:
            return
        if self.display is None:
            return

        self.display.blit(self._bg_cache, (0, HUD_HEIGHT))

        # --- Yem: küçük bir yaprakla elmaya benzer yuvarlak -------------
        fx, fy = self.food.x, self.food.y + HUD_HEIGHT
        cx, cy = fx + BLOCK_SIZE // 2, fy + BLOCK_SIZE // 2
        pygame.draw.circle(self.display, FOOD_COLOR, (cx, cy), BLOCK_SIZE // 2 - 1)
        pygame.draw.circle(self.display, (255, 255, 255, 60), (cx - 3, cy - 3), 2)
        pygame.draw.ellipse(self.display, FOOD_LEAF, (cx - 2, fy - 3, 6, 8))

        # --- Yılan --------------------------------------------------------
        n = len(self.snake)
        for i, pt in enumerate(reversed(self.snake)):
            idx = n - 1 - i  # 0 = kafa
            rect = pygame.Rect(pt.x + 2, pt.y + 2 + HUD_HEIGHT, BLOCK_SIZE - 4, BLOCK_SIZE - 4)
            if idx == 0:
                color = SNAKE_HEAD
            else:
                color = SNAKE_BODY_A if idx % 2 == 0 else SNAKE_BODY_B
            pygame.draw.rect(self.display, color, rect, border_radius=7)
            pygame.draw.rect(self.display, SNAKE_OUTLINE, rect, width=1, border_radius=7)

        # kafaya göz ekle
        self._draw_eyes()

        self._draw_hud()
        pygame.display.flip()
        if self.render_enabled or self.human:
            self.clock.tick(self.speed)

    def _draw_eyes(self):
        hx, hy = self.head.x, self.head.y + HUD_HEIGHT
        offsets = {
            Direction.RIGHT: [(14, 5), (14, 13)],
            Direction.LEFT: [(4, 5), (4, 13)],
            Direction.UP: [(5, 4), (13, 4)],
            Direction.DOWN: [(5, 14), (13, 14)],
        }[self.direction]
        for ox, oy in offsets:
            ex, ey = hx + ox, hy + oy
            pygame.draw.circle(self.display, EYE_WHITE, (ex, ey), 3)
            pygame.draw.circle(self.display, EYE_PUPIL, (ex, ey), 1)

    def _draw_hud(self):
        pygame.draw.rect(self.display, HUD_BG, (0, 0, self.w, HUD_HEIGHT))
        pygame.draw.line(self.display, HUD_BORDER, (0, HUD_HEIGHT - 2), (self.w, HUD_HEIGHT - 2), 2)

        score_surf = FONT_BIG.render(str(self.score), True, TEXT_MAIN)
        self.display.blit(score_surf, (16, 12))
        label = FONT_SMALL.render("SKOR", True, TEXT_DIM)
        self.display.blit(label, (16, 44))

        # sağdaki ek bilgiler (trainer.py tarafından güncellenir)
        x = 110
        for key, value in self.hud_info.items():
            val_surf = FONT.render(str(value), True, TEXT_MAIN)
            lbl_surf = FONT_SMALL.render(key, True, TEXT_DIM)
            self.display.blit(val_surf, (x, 12))
            self.display.blit(lbl_surf, (x, 44))
            x += max(val_surf.get_width(), lbl_surf.get_width()) + 34
