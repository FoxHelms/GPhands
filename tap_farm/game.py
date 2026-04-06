"""Clicker game — state machine, rendering, and main loop."""

import numpy as np
import pygame
from db import load_tap_count, save_tap_count, delete_save
from input_handler import ClickerInput, FingerTapClicker

# --- palette ---
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (140, 140, 155)
ACCENT = (80, 200, 120)
ACCENT_DIM = (50, 130, 80)
DARK_BG = (24, 24, 32)
BUTTON_BG = (44, 44, 60)
BUTTON_HOVER = (64, 64, 88)

SCREEN_W, SCREEN_H = 480, 640
CAM_PREVIEW_W, CAM_PREVIEW_H = 192, 108
FPS = 60
AUTOSAVE_MS = 5000


# ---------------------------------------------------------------------------
# reusable UI button
# ---------------------------------------------------------------------------
class Button:
    def __init__(self, rect, text, font, *, enabled=True):
        self.rect = pygame.Rect(rect)
        self.text = text
        self.font = font
        self.enabled = enabled

    def draw(self, surface):
        if not self.enabled:
            pygame.draw.rect(surface, (40, 40, 48), self.rect, border_radius=10)
            label = self.font.render(self.text, True, (80, 80, 90))
            surface.blit(label, label.get_rect(center=self.rect.center))
            return
        hover = self.rect.collidepoint(pygame.mouse.get_pos())
        bg = BUTTON_HOVER if hover else BUTTON_BG
        pygame.draw.rect(surface, bg, self.rect, border_radius=10)
        pygame.draw.rect(surface, ACCENT, self.rect, width=2, border_radius=10)
        label = self.font.render(self.text, True, WHITE)
        surface.blit(label, label.get_rect(center=self.rect.center))

    def clicked(self, events) -> bool:
        if not self.enabled:
            return False
        for e in events:
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if self.rect.collidepoint(e.pos):
                    return True
        return False


# ---------------------------------------------------------------------------
# tap ripple effect
# ---------------------------------------------------------------------------
class Ripple:
    def __init__(self, pos):
        self.pos = pos
        self.radius = 10
        self.alpha = 200
        self.speed = 4

    def update(self):
        self.radius += self.speed
        self.alpha -= 8
        return self.alpha > 0

    def draw(self, surface):
        s = pygame.Surface((self.radius * 2, self.radius * 2), pygame.SRCALPHA)
        pygame.draw.circle(s, (*ACCENT, max(self.alpha, 0)), (self.radius, self.radius), self.radius, width=3)
        surface.blit(s, (self.pos[0] - self.radius, self.pos[1] - self.radius))


# ---------------------------------------------------------------------------
# main game class
# ---------------------------------------------------------------------------
class Game:
    def __init__(self, clicker: ClickerInput | None = None):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        pygame.display.set_caption("Clicker")
        self.clock = pygame.time.Clock()
        self.clicker = clicker or FingerTapClicker()
        self.running = True

        self.font_lg = pygame.font.SysFont("Arial", 52, bold=True)
        self.font_md = pygame.font.SysFont("Arial", 28)
        self.font_sm = pygame.font.SysFont("Arial", 18)

        self.state = "menu"
        self.tap_count = 0
        self.ripples: list[Ripple] = []
        self.last_save_tick = pygame.time.get_ticks()
        self.tap_scale = 1.0

        self._build_menu()

    # ---- menu setup ----
    def _build_menu(self):
        cx = SCREEN_W // 2
        saved = load_tap_count()
        self.has_save = saved is not None
        self.saved_count = saved or 0
        self.btn_continue = Button(
            (cx - 110, 280, 220, 50), "Continue", self.font_md, enabled=self.has_save
        )
        self.btn_new = Button((cx - 110, 360, 220, 50), "New Game", self.font_md)

    # ---- menu state ----
    def _enter_play(self, tap_count):
        self.tap_count = tap_count
        self.state = "play"
        self.clicker.start()

    def _exit_play(self):
        save_tap_count(self.tap_count)
        self.clicker.stop()
        self._build_menu()
        self.state = "menu"

    def _update_menu(self, events):
        if self.btn_continue.clicked(events):
            self._enter_play(self.saved_count)
        if self.btn_new.clicked(events):
            delete_save()
            self._enter_play(0)

    def _draw_menu(self):
        self.screen.fill(DARK_BG)
        title = self.font_lg.render("Clicker", True, ACCENT)
        self.screen.blit(title, title.get_rect(center=(SCREEN_W // 2, 130)))
        sub = self.font_sm.render("tap to score", True, GRAY)
        self.screen.blit(sub, sub.get_rect(center=(SCREEN_W // 2, 185)))

        self.btn_continue.draw(self.screen)
        if self.has_save:
            info = self.font_sm.render(f"saved: {self.saved_count} taps", True, GRAY)
            self.screen.blit(info, info.get_rect(center=(SCREEN_W // 2, 340)))
        self.btn_new.draw(self.screen)

    # ---- play state ----
    def _update_play(self, events):
        taps = self.clicker.poll(events)
        if taps:
            self.tap_count += taps
            self.tap_scale = 1.35
            center = (SCREEN_W // 2, SCREEN_H // 2)
            self.ripples.append(Ripple(center))

        self.tap_scale += (1.0 - self.tap_scale) * 0.15

        self.ripples = [r for r in self.ripples if r.update()]

        now = pygame.time.get_ticks()
        if now - self.last_save_tick >= AUTOSAVE_MS:
            save_tap_count(self.tap_count)
            self.last_save_tick = now

        for e in events:
            if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                self._exit_play()

    def _draw_cam_preview(self):
        frame = self.clicker.get_latest_frame()
        if frame is None:
            return
        # OpenCV BGR → RGB, transpose for pygame (H,W,C → W,H,C)
        rgb = frame[:, :, ::-1]
        surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        surf = pygame.transform.smoothscale(surf, (CAM_PREVIEW_W, CAM_PREVIEW_H))
        preview_rect = surf.get_rect(topright=(SCREEN_W - 10, 10))
        pygame.draw.rect(self.screen, ACCENT, preview_rect.inflate(4, 4), width=2, border_radius=4)
        self.screen.blit(surf, preview_rect)

    def _draw_play(self):
        self.screen.fill(DARK_BG)

        self._draw_cam_preview()

        for r in self.ripples:
            r.draw(self.screen)

        count_text = str(self.tap_count)
        base_surf = self.font_lg.render(count_text, True, WHITE)
        scaled_w = int(base_surf.get_width() * self.tap_scale)
        scaled_h = int(base_surf.get_height() * self.tap_scale)
        scaled_surf = pygame.transform.smoothscale(base_surf, (scaled_w, scaled_h))
        self.screen.blit(
            scaled_surf,
            scaled_surf.get_rect(center=(SCREEN_W // 2, SCREEN_H // 2 - 30)),
        )

        tap_label = self.font_md.render("TAP!", True, ACCENT_DIM)
        self.screen.blit(
            tap_label, tap_label.get_rect(center=(SCREEN_W // 2, SCREEN_H // 2 + 40))
        )

        hint = self.font_sm.render("space / click to tap  ·  esc → menu", True, GRAY)
        self.screen.blit(hint, hint.get_rect(center=(SCREEN_W // 2, SCREEN_H - 30)))

    # ---- main loop ----
    def run(self):
        while self.running:
            events = pygame.event.get()
            for e in events:
                if e.type == pygame.QUIT:
                    if self.state == "play":
                        save_tap_count(self.tap_count)
                        self.clicker.stop()
                    self.running = False

            if self.state == "menu":
                self._update_menu(events)
                self._draw_menu()
            elif self.state == "play":
                self._update_play(events)
                self._draw_play()

            pygame.display.flip()
            self.clock.tick(FPS)

        pygame.quit()
