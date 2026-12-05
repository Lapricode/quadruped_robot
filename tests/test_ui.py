import pytest

pygame = pytest.importorskip("pygame")
pygame.display.init()
pygame.font.init()

from ui import FieldSpec, FormOverlay


def test_form_rejects_nan_and_infinity():
    pygame.display.set_mode((800, 600))
    submitted = []
    overlay = FormOverlay(
        "Numeric validation",
        [FieldSpec("value", "Value", "number", 1.0)],
        submitted.append,
    )
    overlay.inputs[0].value = "nan"
    overlay.submit()
    assert not submitted
    assert "finite" in overlay.error
    overlay.inputs[0].value = "inf"
    overlay.submit()
    assert not submitted
    assert "finite" in overlay.error
    pygame.display.quit()


def test_form_scroll_is_clamped():
    pygame.display.set_mode((800, 600))
    fields = [FieldSpec(f"v{i}", f"Value {i}", "number", i) for i in range(40)]
    overlay = FormOverlay("Many fields", fields, lambda values: None)
    overlay.layout(pygame.display.get_surface().get_rect())
    assert overlay.max_scroll > 0
    overlay.scroll = overlay.max_scroll + 10000
    overlay._layout(overlay.rect)
    assert overlay.scroll == overlay.max_scroll
    pygame.display.quit()


def test_form_relayout_preserves_typed_values_and_choices():
    pygame.display.set_mode((800, 600))
    fields = [
        FieldSpec("mode", "Mode", "choice", "walk", ["walk", "trot"]),
        FieldSpec("value", "Value", "number", 1.0),
    ] + [FieldSpec(f"v{i}", f"Value {i}", "number", i) for i in range(30)]
    overlay = FormOverlay("Preserve form state", fields, lambda values: None)
    overlay.inputs[1].value = "12.75"
    overlay.choice_indices[0] = 1
    overlay.inputs[1].active = True

    overlay.handle(pygame.event.Event(pygame.MOUSEWHEEL, y=-1))
    overlay.layout(pygame.Rect(0, 0, 1000, 800))

    assert overlay.inputs[1].value == "12.75"
    assert overlay.choice_indices[0] == 1
    assert overlay.inputs[1].active
    pygame.display.quit()
