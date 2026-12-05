from types import MethodType, SimpleNamespace

from testing import quadruped_robot_api


class DummyButton:
    def __init__(self):
        self.text = None

    def configure(self, *, text):
        self.text = text


def test_legacy_apply_move_type_to_all_cycles_visits_each_cycle_once():
    visited = []
    instance = SimpleNamespace(
        current_total_time=12.0,
        current_cycles_period=1.0,
        chosen_cycle_tens=0,
        chosen_cycle_units=4,
        change_chosen_cycle_tens_button=DummyButton(),
        change_chosen_cycle_units_button=DummyButton(),
    )

    def record_selected_cycle(self):
        visited.append(10 * self.chosen_cycle_tens + self.chosen_cycle_units - 1)

    instance.apply_move_type_to_cycle = MethodType(record_selected_cycle, instance)

    quadruped_robot_api.apply_move_type_to_all_cycles(instance)

    assert visited == list(range(12))
    # The user's previous valid selection is restored after the bulk action.
    assert (instance.chosen_cycle_tens, instance.chosen_cycle_units) == (0, 4)
    assert instance.change_chosen_cycle_tens_button.text == 0
    assert instance.change_chosen_cycle_units_button.text == 4
