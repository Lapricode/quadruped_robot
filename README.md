# Quadruped Robot

A Python/Pygame interface for visualizing a quadruped robot and configuring
single-rigid-body trajectory optimization. The active application is the
resizable Pygame GUI launched by `main.py`.

## Features

- Interactive 3D-style workspace view with rotate, pan, zoom, reset, and
  visibility toggles.
- Editable robot mass, gravity, inertia tensor, geometry, initial/final body
  states, and simulation settings.
- Per-foot contact schedule editor with predefined gait patterns.
- Euler, semi-implicit Euler, and Runge-Kutta 4 integration.
- Optional friction, tilt, swing-clearance, leg-length, leg-bound, endpoint,
  and waypoint constraints.
- Analytic dynamics derivatives and a sparse analytic trajectory-constraint
  Jacobian.
- Background optimization so the GUI remains responsive while IPOPT solves.

## Installation

```bash
python -m pip install -r requirements.txt
```

The optimizer requires `cyipopt` and a compatible native IPOPT installation.
Install it using a package manager or a build suitable for your operating
system; availability is platform-dependent. The rest of the application and
the mathematical unit tests do not require `cyipopt`.

## Run

```bash
python main.py
```

The application opens one Pygame window. Resize it as needed; the UI enforces a
minimum size so the control panel and gait editor remain usable.

## Tests

Install pytest, then run:

```bash
python -m pip install pytest
python -m pytest -q
```

The tests cover rotation/quaternion conversions, dynamics/integration
Jacobians, optimization gradients and sparse constraint Jacobians, and
validation edge cases. Pygame-specific GUI tests are skipped automatically
when Pygame is not installed. Run them with a working SDL video driver (or
configure SDL's dummy video driver for headless environments).

## Project structure

- `main.py` — primary application entry point.
- `gui.py` — Pygame application, controls, gait editor, and optimization
  dispatch/result handling.
- `ui.py` — Pygame buttons, numeric inputs, and scrollable modal forms.
- `config.py` — default model parameters, gait patterns, and GUI options.
- `math_utils.py` — quaternion, Euler-angle, rotation, and derivative helpers.
- `dynamics.py` — rigid-body dynamics and integration methods with analytic
  Jacobians.
- `optimization.py` — trajectory optimization formulation, bounds, sparse
  Jacobian, and optional `cyipopt` integration.
- `tests/` — automated numerical and regression tests.
- `testing.py`, `dialogs.py`, `widgets.py` — legacy Tkinter implementation
  retained for reference and backward compatibility; `testing.py` is not the
  active entry point and requires optional `cyipopt` only when solving.
- `report.md` — implementation and validation notes.
