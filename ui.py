import math

import pygame

pygame.font.init()

FONT = None
FONT_SMALL = None
FONT_BIG = None


def init_fonts():
    global FONT, FONT_SMALL, FONT_BIG
    name = pygame.font.get_default_font()
    FONT = pygame.font.Font(name, 16)
    FONT_SMALL = pygame.font.Font(name, 14)
    FONT_BIG = pygame.font.Font(name, 22)


def ensure_fonts():
    if FONT is None:
        init_fonts()


def draw_text(surface, text, pos, color=(230, 230, 230), font=None, center=False):
    ensure_fonts()
    font = font or FONT
    img = font.render(str(text), True, color)
    rect = img.get_rect()
    if center:
        rect.center = pos
    else:
        rect.topleft = pos
    surface.blit(img, rect)
    return rect


class Button:
    def __init__(self, rect, text, action=None, bg=(55, 60, 75), fg=(240, 240, 240)):
        self.rect = pygame.Rect(rect)
        self.text = text
        self.action = action
        self.bg = bg
        self.fg = fg
        self.hover = False

    def handle(self, event):
        if event.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(event.pos)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.rect.collidepoint(event.pos):
            if self.action:
                self.action()
            return True
        return False

    def draw(self, surface):
        color = tuple(min(255, c + 25) for c in self.bg) if self.hover else self.bg
        pygame.draw.rect(surface, color, self.rect, border_radius=6)
        pygame.draw.rect(surface, (110, 120, 140), self.rect, 1, border_radius=6)
        draw_text(surface, self.text, self.rect.center, self.fg, center=True)


class TextInput:
    def __init__(self, rect, value="", numeric=False):
        self.rect = pygame.Rect(rect)
        self.value = str(value)
        self.numeric = numeric
        self.active = False

    def handle(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.active = self.rect.collidepoint(event.pos)
            return self.active
        if self.active and event.type == pygame.KEYDOWN:
            if event.key == pygame.K_BACKSPACE:
                self.value = self.value[:-1]
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_TAB):
                self.active = False
            else:
                ch = event.unicode
                if ch and (not self.numeric or ch in "-.0123456789eE"):
                    self.value += ch
            return True
        return False

    def draw(self, surface):
        bg = (35, 40, 52) if self.active else (28, 32, 42)
        border = (120, 180, 255) if self.active else (90, 95, 110)
        pygame.draw.rect(surface, bg, self.rect, border_radius=4)
        pygame.draw.rect(surface, border, self.rect, 1, border_radius=4)
        draw_text(surface, self.value, (self.rect.x + 6, self.rect.y + 5), (240, 240, 240), FONT_SMALL)


class FieldSpec:
    def __init__(self, name, label, kind="number", value=0.0, choices=None, minimum=None, maximum=None):
        self.name = name
        self.label = label
        self.kind = kind
        self.value = value
        self.choices = list(choices) if choices else []
        self.minimum = minimum
        self.maximum = maximum


class FormOverlay:
    def __init__(self, title, fields, on_submit, on_cancel=None):
        self.title = title
        self.fields = fields
        self.on_submit = on_submit
        self.on_cancel = on_cancel
        self.inputs = []
        self.choice_indices = []
        self.scroll = 0
        self.error = ""
        self.ok_button = None
        self.cancel_button = None
        self._layout(pygame.Rect(100, 80, 700, 500))

    def _layout(self, rect):
        # Re-layouts happen while scrolling and when the window is resized.
        # Preserve the live editor state; rebuilding inputs from FieldSpec.value
        # here would silently discard anything the user had typed or selected.
        previous_inputs = getattr(self, "inputs", [])
        previous_choices = getattr(self, "choice_indices", [])

        self.rect = rect
        self.inputs = []
        self.choice_indices = []
        self.content_bottom = rect.y + 60 + len(self.fields) * 36
        visible_bottom = rect.bottom - 60
        self.max_scroll = max(0, self.content_bottom - visible_bottom)
        self.scroll = max(0, min(self.scroll, self.max_scroll))
        y = rect.y + 60 - self.scroll
        for index, field in enumerate(self.fields):
            if field.kind == "choice":
                choices = field.choices
                if index < len(previous_choices) and previous_choices[index] is not None:
                    idx = previous_choices[index] % len(choices)
                else:
                    idx = choices.index(field.value) if field.value in choices else 0
                self.choice_indices.append(idx)
                self.inputs.append(None)
            else:
                self.choice_indices.append(None)
                previous = previous_inputs[index] if index < len(previous_inputs) else None
                value = previous.value if previous is not None else field.value
                input_box = TextInput((rect.x + rect.w - 260, y - 2, 220, 28), value, numeric=True)
                if previous is not None:
                    input_box.active = previous.active
                self.inputs.append(input_box)
            y += 36
        self.ok_button = Button((rect.right - 190, rect.bottom - 50, 80, 34), "OK", self.submit)
        self.cancel_button = Button((rect.right - 100, rect.bottom - 50, 80, 34), "Cancel", self.cancel, bg=(80, 50, 50))

    def layout(self, surface_rect):
        w = max(520, min(860, surface_rect.w - 80))
        h = max(360, min(620, surface_rect.h - 80))
        rect = pygame.Rect(0, 0, w, h)
        rect.center = surface_rect.center
        self._layout(rect)

    def handle(self, event):
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self.cancel()
            return True
        if event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.submit()
            return True
        if event.type == pygame.KEYDOWN and event.key == pygame.K_TAB:
            editable = [inp for inp in self.inputs if inp is not None]
            if editable:
                current = next((i for i, inp in enumerate(editable) if inp.active), -1)
                for inp in editable:
                    inp.active = False
                editable[(current + 1) % len(editable)].active = True
            return True
        if event.type == pygame.MOUSEWHEEL:
            self.scroll = max(0, min(self.max_scroll, self.scroll - event.y * 30))
            self._layout(self.rect)
            return True
        if self.ok_button.handle(event) or self.cancel_button.handle(event):
            return True
        # choice fields
        y = self.rect.y + 60 - self.scroll
        for i, field in enumerate(self.fields):
            if field.kind == "choice":
                left = pygame.Rect(self.rect.x + self.rect.w - 260, y - 2, 34, 28)
                right = pygame.Rect(self.rect.x + self.rect.w - 70, y - 2, 34, 28)
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if left.collidepoint(event.pos):
                        self.choice_indices[i] = (self.choice_indices[i] - 1) % len(field.choices)
                        return True
                    if right.collidepoint(event.pos):
                        self.choice_indices[i] = (self.choice_indices[i] + 1) % len(field.choices)
                        return True
            else:
                inp = self.inputs[i]
                if inp:
                    inp.rect.topleft = (self.rect.x + self.rect.w - 260, y - 2)
                    if inp.handle(event):
                        return True
            y += 36
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.rect.collidepoint(event.pos):
            return True
        return self.rect.collidepoint(getattr(event, 'pos', self.rect.center))

    def submit(self):
        values = {}
        for i, field in enumerate(self.fields):
            if field.kind == "choice":
                values[field.name] = field.choices[self.choice_indices[i]]
            else:
                raw = self.inputs[i].value.strip()
                try:
                    val = float(raw)
                except ValueError:
                    self.error = f"Invalid number for {field.label}"
                    return
                if not math.isfinite(val):
                    self.error = f"{field.label} must be a finite number"
                    return
                if field.minimum is not None and val < field.minimum:
                    self.error = f"{field.label} must be >= {field.minimum}"
                    return
                if field.maximum is not None and val > field.maximum:
                    self.error = f"{field.label} must be <= {field.maximum}"
                    return
                values[field.name] = val
        self.error = ""
        self.on_submit(values)

    def cancel(self):
        if self.on_cancel:
            self.on_cancel()

    def draw(self, surface):
        overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 120))
        surface.blit(overlay, (0, 0))
        pygame.draw.rect(surface, (30, 34, 44), self.rect, border_radius=10)
        pygame.draw.rect(surface, (100, 120, 160), self.rect, 2, border_radius=10)
        draw_text(surface, self.title, (self.rect.x + 16, self.rect.y + 16), (255, 220, 120), FONT_BIG)
        y = self.rect.y + 60 - self.scroll
        clip = surface.get_clip()
        content_rect = pygame.Rect(self.rect.x + 10, self.rect.y + 50, self.rect.w - 20, self.rect.h - 110)
        surface.set_clip(content_rect)
        for i, field in enumerate(self.fields):
            if y > self.rect.bottom - 70:
                break
            if y + 28 >= content_rect.top:
                draw_text(surface, field.label, (self.rect.x + 16, y + 2), (225, 225, 225), FONT_SMALL)
                if field.kind == "choice":
                    left = pygame.Rect(self.rect.x + self.rect.w - 260, y - 2, 34, 28)
                    right = pygame.Rect(self.rect.x + self.rect.w - 70, y - 2, 34, 28)
                    box = pygame.Rect(self.rect.x + self.rect.w - 220, y - 2, 144, 28)
                    for r, t in ((left, "<"), (right, ">")):
                        pygame.draw.rect(surface, (55, 60, 75), r, border_radius=4)
                        draw_text(surface, t, r.center, center=True)
                    pygame.draw.rect(surface, (40, 45, 58), box, border_radius=4)
                    pygame.draw.rect(surface, (90, 95, 110), box, 1, border_radius=4)
                    val = str(field.choices[self.choice_indices[i]])
                    draw_text(surface, val, box.center, center=True, font=FONT_SMALL)
                else:
                    inp = self.inputs[i]
                    inp.rect.topleft = (self.rect.x + self.rect.w - 260, y - 2)
                    inp.draw(surface)
            y += 36
        surface.set_clip(clip)
        if self.error:
            draw_text(surface, self.error, (self.rect.x + 16, self.rect.bottom - 78), (255, 120, 120), FONT_SMALL)
        self.ok_button.draw(surface)
        self.cancel_button.draw(surface)
