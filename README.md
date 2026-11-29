# Quadruped_robot
Python tkinter API to control the movement of a quadruped robot

![image](https://github.com/Lapricode/Quadruped_robot/assets/91993549/bf5ab3f8-efc1-4f76-9d25-bdbc8bdbf658)

## Project structure

- `main.py` - entry point; creates one or more Tkinter windows and starts `QuadrupedRobotApi`.
- `config.py` - model defaults, GUI option lists, parameter bounds and leg-bound helper.
- `math_utils.py` - quaternion/rotation helpers and their analytic derivatives.
- `dynamics.py` - quadruped dynamics plus Euler, semi-implicit Euler and Runge-Kutta 4 integration with analytic Jacobians.
- `optimization.py` - trajectory optimization constraints, sparse Jacobian and lazy `cyipopt` solver setup.
- `gui.py` - GUI construction, callbacks, drawing and optimization dispatch.
- `widgets.py` - reusable Tkinter canvas widget classes.
- `tests/` - finite-difference checks for integrator and constraint Jacobians.

## Features

- Choose the integrator in the simulation menu: `Euler`, `Semi-implicit Euler` or `Runge-Kutta 4`.
- Choose a leg-length constraint mode: `off`, `fixed` or `equal`.
  - `fixed` keeps every leg at the configured length.
  - `equal` keeps all four leg lengths equal without prescribing the length.
- Configure friction coefficient `mu`, maximum body tilt and swing-foot clearance from the GUI.
- All added constraints use analytic Jacobians and are checked against finite differences in `tests/`.
- `cyipopt` is imported only when solving, so importing or testing the rest of the project does not require it.

## Running

```bash
python3 main.py
```

The program asks how many program instances/windows to create. Solving an optimization requires `numpy` and `cyipopt`:

```bash
python3 -m pip install numpy cyipopt
```

## Tests

```bash
python3 -m pytest -q
```
