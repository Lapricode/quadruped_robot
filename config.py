import numpy as np

DEFAULT_MASS = 30.4213964625
DEFAULT_GRAVITY = 9.81
DEFAULT_INERTIA = np.array([
    [0.88201174, -0.00137526, -0.00062895],
    [-0.00137526, 1.85452968, -0.00018922],
    [-0.00062895, -0.00018922, 1.97309185],
])
DEFAULT_FEET_POS = np.array([
    [0.34, 0.19, -0.42],
    [-0.34, 0.19, -0.42],
    [0.34, -0.19, -0.42],
    [-0.34, -0.19, -0.42],
])

DEFAULT_FEET_HEIGHT = 4 / 5 * abs(DEFAULT_FEET_POS[0, 2])
DEFAULT_FEET_X_DIST = abs(DEFAULT_FEET_POS[0, 0] - DEFAULT_FEET_POS[1, 0])
DEFAULT_FEET_Y_DIST = abs(DEFAULT_FEET_POS[0, 1] - DEFAULT_FEET_POS[2, 1])
DEFAULT_BODY_LENGTH_X = DEFAULT_FEET_X_DIST * 3 / 2
DEFAULT_BODY_LENGTH_Y = DEFAULT_FEET_Y_DIST * 3 / 2
DEFAULT_BODY_LENGTH_Z = DEFAULT_FEET_HEIGHT / 2
DEFAULT_CENTER_OF_MASS = np.array([
    DEFAULT_FEET_POS[0, 0] - DEFAULT_FEET_X_DIST / 2,
    DEFAULT_FEET_POS[0, 1] - DEFAULT_FEET_Y_DIST / 2,
    DEFAULT_FEET_POS[0, 2] + DEFAULT_FEET_HEIGHT + DEFAULT_BODY_LENGTH_Z / 2,
])

MASS_BOUNDS = (0.1, 1000.0)
GRAVITY_BOUNDS = (0.1, 100.0)
INERTIA_COMPONENT_BOUNDS = (-np.inf, np.inf)
FEET_POSITION_BOUNDS = (-100.0, 100.0)
FEET_HEIGHT_BOUNDS = (0.05, 2.0)
FEET_DISTANCE_BOUNDS = (0.0, 2.0)
FRICTION_COEFFICIENT_BOUNDS = (0.0, 5.0)
BODY_TILT_BOUNDS = (0.0, 90.0)
SWING_CLEARANCE_BOUNDS = (0.0, 1.0)

AXIS_RANGES = [0, 1, 2, 3, 4, 5, 10, 20, 50, 100]
SENSITIVITY_VALUES = [0.1, 0.5, 1.0]
SENSITIVITY_DEGREES = ["high", "normal", "low"]
SIMULATION_SPEED_VALUES = [0.1, 0.5, 1.0, 2.0, 5.0]
SIMULATION_SPEED_DEGREES = ["very slow", "slow", "normal", "fast", "very fast"]
TOTAL_TIMES = [0.5, 1, 2, 3, 4, 5, 10, 15, 20]
CYCLE_PERIODS = [0.5, 1, 2, 3, 4, 5, 10]
GAIT_PERIODS = [0.1, 0.2, 0.5, 1, 2, 3, 4, 5]
TIME_STEPS = [0.01, 0.02, 0.05, 0.1]

MOVE_TYPES = ["walk", "trot", "pace", "run", "jump", "bound", "gallop", "all C", "all S"]
MOVE_CONTACT_PHASES = [
    [[[0.0, 0.2], [0.3, 0.7], [0.8, 1.0]], [[0.0, 0.1], [0.2, 0.6], [0.7, 1.0]], [[0.1, 0.5], [0.6, 1.0]], [[0.0, 0.4], [0.5, 0.9]]],
    [[[0.0, 0.1], [0.4, 1.0]], [[0.0, 0.6], [0.9, 1.0]], [[0.0, 0.6], [0.9, 1.0]], [[0.0, 0.1], [0.4, 1.0]]],
    [[[0.0, 0.6], [0.9, 1.0]], [[0.0, 0.6], [0.9, 1.0]], [[0.0, 0.1], [0.4, 1.0]], [[0.0, 0.1], [0.4, 1.0]]],
    [[[0.5, 0.9]], [[0.0, 0.4]], [[0.5, 0.9]], [[0.0, 0.4]]],
    [[[0.0, 0.4], [0.8, 1.0]], [[0.0, 0.4], [0.8, 1.0]], [[0.0, 0.4], [0.8, 1.0]], [[0.0, 0.4], [0.8, 1.0]]],
    [[[0.0, 0.2], [0.7, 1.0]], [[0.2, 0.7]], [[0.0, 0.2], [0.7, 1.0]], [[0.2, 0.7]]],
    [[[0.0, 0.2], [0.8, 1.0]], [[0.1, 0.6]], [[0.2, 0.7]], [[0.3, 0.8]]],
    [[[0.0, 1.0]], [[0.0, 1.0]], [[0.0, 1.0]], [[0.0, 1.0]]],
    [[[0.0, 0.0]], [[0.0, 0.0]], [[0.0, 0.0]], [[0.0, 0.0]]],
]


def default_leg_bounds(feet_pos, center_of_mass, body_length_x, body_length_y, feet_height, body_length_z):
    bounds = np.zeros((len(feet_pos), 3, 2), dtype=float)
    for foot, position in enumerate(feet_pos):
        bounds[foot, 0] = [position[0] - center_of_mass[0] - body_length_x / 2, position[0] - center_of_mass[0] + body_length_x / 2]
        bounds[foot, 1] = [position[1] - center_of_mass[1] - body_length_y / 2, position[1] - center_of_mass[1] + body_length_y / 2]
        bounds[foot, 2] = [-1.3 * (feet_height + body_length_z / 2), -0.7 * (feet_height + body_length_z / 2)]
    return bounds
