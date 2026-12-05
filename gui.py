import queue
import threading
from dataclasses import replace

import numpy as np
import pygame
import ui as ui_module

from config import (
    AXIS_RANGES,
    CYCLE_PERIODS,
    DEFAULT_BODY_LENGTH_X,
    DEFAULT_BODY_LENGTH_Y,
    DEFAULT_BODY_LENGTH_Z,
    DEFAULT_CENTER_OF_MASS,
    DEFAULT_FEET_HEIGHT,
    DEFAULT_FEET_POS,
    DEFAULT_FEET_X_DIST,
    DEFAULT_FEET_Y_DIST,
    DEFAULT_GRAVITY,
    DEFAULT_INERTIA,
    DEFAULT_MASS,
    FEET_DISTANCE_BOUNDS,
    FEET_HEIGHT_BOUNDS,
    FEET_POSITION_BOUNDS,
    GAIT_PERIODS,
    GRAVITY_BOUNDS,
    MASS_BOUNDS,
    MOVE_CONTACT_PHASES,
    MOVE_TYPES,
    SENSITIVITY_DEGREES,
    SENSITIVITY_VALUES,
    SIMULATION_SPEED_DEGREES,
    SIMULATION_SPEED_VALUES,
    TIME_STEPS,
    TOTAL_TIMES,
    default_leg_bounds,
)
from dynamics import INTEGRATION_METHODS, QuadrupedDynamics
from math_utils import R_to_ZYX, R_to_q, ZYX_to_R, q_to_R
from optimization import ConstraintSettings, LEG_LENGTH_MODES, ObjectiveSettings, TrajectoryOptimization, Waypoint
from ui import Button, FieldSpec, FormOverlay, draw_text, ensure_fonts


class QuadrupedRobotApi:
    def __init__(self, instance=0):
        self.instance = instance
        self.grid_color_theme = 0
        self.grid_color_themes_list = ["blue/green", "red/yellow"]
        self.x_axis_range = 5
        self.y_axis_range = 5
        self.z_axis_range = 5
        self.axis_range_values = AXIS_RANGES
        self.magnify_workspace_constant = 60
        self.sensitivity_values = SENSITIVITY_VALUES
        self.sensitivity_degrees = SENSITIVITY_DEGREES
        self.workspace_sensitivity = self.sensitivity_values[self.sensitivity_degrees.index("normal")]
        self.axis_terrain_enable = True
        self.quadruped_robot_enable = True
        self.quadruped_points_enable = True
        self.pointing_to_point = "(0.00, 0.00, 0.00)"
        self.axis_terrain_points_num = 8
        self.feet_number = 4
        self.quadruped_robot_points_num = 2 * self.feet_number + 8 + 1
        self.total_points_num = self.axis_terrain_points_num + self.quadruped_robot_points_num
        self.axis_terrain_points = np.zeros((self.axis_terrain_points_num, 3), dtype=float)
        self.quadruped_robot_points = np.zeros((self.quadruped_robot_points_num, 3), dtype=float)
        self.transformed_quadruped_robot_points = np.copy(self.quadruped_robot_points)
        self.x_transfer_quadruped_com = 0
        self.y_transfer_quadruped_com = 0
        self.z_transfer_quadruped_com = 0
        self.rotate_quadruped_matrix = np.eye(3)
        self.simulation_speed_values = SIMULATION_SPEED_VALUES
        self.simulation_speed_degrees = SIMULATION_SPEED_DEGREES
        self.simulation_speed = self.simulation_speed_values[self.simulation_speed_degrees.index("normal")]

        self.default_mass = DEFAULT_MASS
        self.default_g = DEFAULT_GRAVITY
        self.default_I = np.copy(DEFAULT_INERTIA)
        self.default_feet_pos = np.copy(DEFAULT_FEET_POS)
        self.default_feet_height = DEFAULT_FEET_HEIGHT
        self.default_feet_x_dist = DEFAULT_FEET_X_DIST
        self.default_feet_y_dist = DEFAULT_FEET_Y_DIST
        self.default_body_length_x = DEFAULT_BODY_LENGTH_X
        self.default_body_length_y = DEFAULT_BODY_LENGTH_Y
        self.default_body_length_z = DEFAULT_BODY_LENGTH_Z
        self.mass = self.default_mass
        self.mass_bounds = MASS_BOUNDS
        self.g = self.default_g
        self.gravity_bounds = GRAVITY_BOUNDS
        self.I = np.copy(self.default_I)
        self.inv_I = np.linalg.inv(self.I)
        self.feet_pos = np.copy(self.default_feet_pos)
        self.feet_pos_bounds = FEET_POSITION_BOUNDS
        self.feet_height = self.default_feet_height
        self.feet_height_bounds = FEET_HEIGHT_BOUNDS
        self.feet_x_dist = self.default_feet_x_dist
        self.feet_x_dist_bounds = FEET_DISTANCE_BOUNDS
        self.feet_y_dist = self.default_feet_y_dist
        self.feet_y_dist_bounds = FEET_DISTANCE_BOUNDS
        self.body_length_x = self.default_body_length_x
        self.body_length_y = self.default_body_length_y
        self.body_length_z = self.default_body_length_z
        self.center_of_mass = np.copy(DEFAULT_CENTER_OF_MASS)
        self.legs_bounds = default_leg_bounds(self.feet_pos, self.center_of_mass, self.body_length_x, self.body_length_y, self.feet_height, self.body_length_z)

        self.dt = 0.1
        self.dt_values = TIME_STEPS
        self.total_time = 2
        self.total_time_values = TOTAL_TIMES
        self.cycles_period = 1
        self.cycles_period_values = CYCLE_PERIODS
        self.cycles_number = int(self.total_time / self.cycles_period)
        self.gaits_period = 0.1
        self.gaits_period_values = GAIT_PERIODS
        self.gaits_number = int(self.total_time / self.gaits_period)
        self.initial_com_position = np.array([1.0, 1.0, self.feet_height + self.body_length_z / 2])
        self.initial_body_orientation = np.array([0.0, 0.0, 0.0])
        self.final_com_position = np.array([2.5, 2.0, self.feet_height + self.body_length_z / 2])
        self.final_body_orientation = np.array([45.0, 0.0, 0.0])
        self.simulation_is_running = False

        self.integration_methods = list(INTEGRATION_METHODS)
        self.integration_method = self.integration_methods[0]
        self.leg_length_modes = list(LEG_LENGTH_MODES)
        self.leg_length_mode = self.leg_length_modes[0]
        self.friction_coefficient = 1.0
        self.max_body_tilt = None
        self.swing_clearance = 0.0
        self.objective_control_effort = 1e-4
        self.objective_control_rate = 1e-3
        self.objective_body_motion = 1e-2
        self.objective_nominal_height = 1e-1
        self.objective_foot_clearance = 5.0
        self.objective_upright = 1e-2
        self.objective_waypoint = 1.0
        self.fix_final_position = True
        self.fix_final_orientation = True
        self.fix_final_linear_velocity = True
        self.fix_final_angular_velocity = False
        self.fix_final_feet = True
        self.waypoints = []

        self.gaits_sequence = []
        self.current_total_time = self.total_time
        self.current_cycles_period = self.cycles_period
        self.current_gaits_period = self.gaits_period
        self.chosen_cycle = 0
        self.chosen_move_type = "walk"
        self.move_types_list = MOVE_TYPES
        self.move_types_contact_phases = MOVE_CONTACT_PHASES

        self.body_state_dim = 13
        self.body_com_dim = 6
        self.body_position_dim = 3
        self.feet_state_dim = 3 * self.feet_number
        self.N = self.body_state_dim + self.feet_state_dim
        self.M = 3 * self.feet_number
        self.K = 0
        self.trajectory_states_list = []
        self.trajectory_control_inputs_list = []
        self.quadruped_traj_com_locations = []
        self.quadruped_traj_body_orientations = []
        self.quadruped_traj_feet_positions = []
        self.trajectory_steps_counter = 0

        self.scale_parameter = 1.0
        self.y_cor_workspace_center = 0.0
        self.z_cor_workspace_center = 0.0
        self.rot_y_workspace = -20.0
        self.rot_z_workspace = 35.0
        self.dragging_rotate = False
        self.dragging_pan = False
        self.last_mouse = (0, 0)
        self.status = "Ready."
        self.overlay = None
        self.running = True
        self.screen = None
        self.clock = None
        self.viewport = pygame.Rect(20, 60, 700, 700)
        self.panel = pygame.Rect(740, 60, 520, 700)
        self.buttons = []
        self.scroll_panel = 0
        self.gait_rects = []
        self.gait_scroll = 0
        self.last_sim_ms = 0
        self.optimization_pending = False
        self.optimization_queue = queue.Queue()
        self.optimization_thread = None

        self.create_workspace_points_links()
        self.reset_workspace()
        self.calculate_draw_new_quadruped_model()
        self.make_gaits_sequence_grid()
        self.apply_workspace_transformation()

    # ---------- model / workspace ----------
    def create_workspace_points_links(self, event=None):
        self.axis_terrain_points = np.zeros((self.axis_terrain_points_num, 3), dtype=float)
        self.quadruped_robot_points = np.zeros((self.quadruped_robot_points_num, 3), dtype=float)
        self.axis_terrain_points[0] = [0, 0, 0]
        self.axis_terrain_points[1] = [self.x_axis_range, 0, 0]
        self.axis_terrain_points[2] = [0, self.y_axis_range, 0]
        self.axis_terrain_points[3] = [0, 0, self.z_axis_range]
        self.axis_terrain_points[4] = [0, 0, 0]
        self.axis_terrain_points[5] = [self.x_axis_range, 0, 0]
        self.axis_terrain_points[6] = [self.x_axis_range, self.y_axis_range, 0]
        self.axis_terrain_points[7] = [0, self.y_axis_range, 0]
        for i in range(2 * self.feet_number):
            self.quadruped_robot_points[i] = self.feet_pos[i % self.feet_number] + np.array([0, 0, (i // self.feet_number) * self.feet_height])
        body_surplus_x = self.body_length_x - self.feet_x_dist
        body_surplus_y = self.body_length_y - self.feet_y_dist
        for j in range(self.quadruped_robot_points_num - 2 * self.feet_number - 1):
            self.quadruped_robot_points[2 * self.feet_number + j] = self.feet_pos[j % 4] + np.array([
                (-1) ** j * body_surplus_x / 2,
                (-1) ** (j // 2) * body_surplus_y / 2,
                self.feet_height + (j // 4) * self.body_length_z,
            ])
        self.quadruped_robot_points[-1] = self.center_of_mass
        self.points_links = self.total_points_num * [None]
        self.points_links[0] = [1, 2, 3]
        for i in range(self.feet_number):
            self.points_links[self.axis_terrain_points_num + i] = [self.axis_terrain_points_num + i + self.feet_number]
        links_counter = self.axis_terrain_points_num + 2 * self.feet_number
        for j in range(4):
            if j == 0 or j == 3:
                self.points_links[links_counter + j] = [links_counter + j + 4, links_counter + j + (-1) ** j, links_counter + j + 2 * (-1) ** j]
                self.points_links[links_counter + j + 4] = [links_counter + j + 4 + (-1) ** j, links_counter + j + 4 + 2 * (-1) ** j]
            else:
                self.points_links[links_counter + j] = [links_counter + j + 4]

    def apply_quadruped_robot_transformation(self):
        transfer = np.eye(4)
        transfer[:3, 3] = [self.x_transfer_quadruped_com, self.y_transfer_quadruped_com, self.z_transfer_quadruped_com]
        rotate = np.eye(4)
        rotate[:3, :3] = self.rotate_quadruped_matrix
        reset_inv = np.eye(4)
        reset_inv[:3, 3] = self.center_of_mass
        reset = np.eye(4)
        reset[:3, 3] = -self.center_of_mass
        points_h = np.concatenate((self.quadruped_robot_points, np.ones((self.quadruped_robot_points_num, 1))), axis=1)
        self.transformed_quadruped_robot_points = (transfer @ reset_inv @ rotate @ reset @ points_h.T).T[:, :3]
        if self.simulation_is_running and self.trajectory_steps_counter < self.K:
            for foot in range(self.feet_number):
                self.transformed_quadruped_robot_points[foot] = self.quadruped_traj_feet_positions[self.trajectory_steps_counter][3 * foot : 3 * foot + 3]

    def apply_workspace_transformation(self):
        self.apply_quadruped_robot_transformation()
        world = np.concatenate((self.axis_terrain_points, self.transformed_quadruped_robot_points), axis=0)
        ry = np.deg2rad(self.rot_y_workspace)
        rz = np.deg2rad(self.rot_z_workspace)
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        R = Ry @ Rz
        rotated = (R @ world.T).T
        scale = self.magnify_workspace_constant * self.scale_parameter
        cx = self.viewport.x + self.viewport.w / 2 + self.y_cor_workspace_center
        cy = self.viewport.y + self.viewport.h / 2 - self.z_cor_workspace_center
        pts = []
        for p in rotated:
            # map world x->depth, y->screen x, z->screen -y
            sx = cx + p[1] * scale
            sy = cy - p[2] * scale
            depth = p[0]
            pts.append((sx, sy, depth))
        self.canvas_points = pts
        self.workspace_points_world = world

    def reset_workspace(self, event=None):
        self.scale_parameter = 1
        self.y_cor_workspace_center = 0
        self.z_cor_workspace_center = 0
        self.rot_y_workspace = -20.0
        self.rot_z_workspace = 35.0
        self.x_transfer_quadruped_com = 0
        self.y_transfer_quadruped_com = 0
        self.z_transfer_quadruped_com = 0
        self.rotate_quadruped_matrix = np.eye(3)
        self.apply_workspace_transformation()

    def calculate_draw_new_quadruped_model(self, event=None, previous_nominal_height=None):
        new_nominal_height = self.feet_height + self.body_length_z / 2
        if previous_nominal_height is None:
            previous_nominal_height = new_nominal_height
        height_shift = new_nominal_height - float(previous_nominal_height)
        for foot in range(self.feet_number):
            self.feet_pos[foot][0] = self.feet_pos[0][0] - (foot % 2) * self.feet_x_dist
            self.feet_pos[foot][1] = self.feet_pos[0][1] - (foot // 2) * self.feet_y_dist
            self.feet_pos[foot][2] = self.feet_pos[0][2]
        self.center_of_mass = np.array([
            self.feet_pos[0][0] - self.feet_x_dist / 2,
            self.feet_pos[0][1] - self.feet_y_dist / 2,
            self.feet_pos[0][2] + self.feet_height + self.body_length_z / 2,
        ])
        # Move the reference body height with geometry changes while retaining
        # each endpoint's user-selected offset from the nominal standing height.
        self.initial_com_position[2] += height_shift
        self.final_com_position[2] += height_shift
        self.legs_bounds = default_leg_bounds(self.feet_pos, self.center_of_mass, self.body_length_x, self.body_length_y, self.feet_height, self.body_length_z)
        self.create_workspace_points_links()
        self.apply_workspace_transformation()

    def show_current_quadruped_robot_model(self):
        self.status = f"m={self.mass:.2f} g={self.g:.2f} integrator={self.integration_method} leg={self.leg_length_mode} mu={self.friction_coefficient:.2f} tilt={self.max_body_tilt} clear={self.swing_clearance:.2f} wp={len(self.waypoints)}"
        self._show_info("Model", self.status)

    def get_default_quadruped_robot_model(self):
        previous_nominal_height = self.feet_height + self.body_length_z / 2
        self.mass = self.default_mass
        self.g = self.default_g
        self.I = np.copy(self.default_I)
        self.inv_I = np.linalg.inv(self.I)
        self.feet_pos = np.copy(self.default_feet_pos)
        self.feet_height = self.default_feet_height
        self.feet_x_dist = self.default_feet_x_dist
        self.feet_y_dist = self.default_feet_y_dist
        self.body_length_x = self.default_body_length_x
        self.body_length_y = self.default_body_length_y
        self.body_length_z = self.default_body_length_z
        self.calculate_draw_new_quadruped_model(previous_nominal_height=previous_nominal_height)
        self.status = "Default model restored."

    # ---------- UI helpers ----------
    def _show_info(self, title, message):
        self.overlay = FormOverlay(title, [FieldSpec("info", message, "choice", "ok", ["ok"])], lambda v: setattr(self, "overlay", None), lambda: setattr(self, "overlay", None))
        # simpler: use status + no modal complexity
        self.overlay = None
        self.status = f"{title}: {message}"

    def _open_form(self, title, fields, apply_fn):
        self.dragging_rotate = False
        self.dragging_pan = False

        def submit(values):
            submitted_overlay = self.overlay
            try:
                result = apply_fn(values)
            except (ValueError, TypeError, np.linalg.LinAlgError, OverflowError) as exc:
                if self.overlay is submitted_overlay:
                    self.overlay.error = str(exc)
                self.status = f"Invalid settings: {exc}"
                return
            # Some dialogs navigate to a second form (for example, the
            # waypoint selector opening an editor).  Do not close that new
            # form when the first form's submit callback returns.
            if self.overlay is not submitted_overlay:
                return
            if result is False:
                self.overlay.error = self.status or "The supplied values are not valid."
                return
            self.overlay = None
        self.overlay = FormOverlay(title, fields, submit, lambda: setattr(self, "overlay", None))
        self.overlay.layout(self.screen.get_rect())

    def _cycle_choice(self, values, key, idx, wrap=None):
        vals = list(values)
        i = vals.index(getattr(self, idx)) if getattr(self, idx) in vals else 0
        i = (i + 1) % len(vals)
        setattr(self, idx, vals[i])
        self.status = f"{key} = {vals[i]}"

    def _toggle(self, attr, label=None):
        setattr(self, attr, not getattr(self, attr))
        self.status = f"{label or attr} = {getattr(self, attr)}"

    def _bool_label(self, value):
        return "on" if value else "off"

    # ---------- dialogs/forms ----------
    def edit_simulation(self):
        fields = [
            FieldSpec("total_time", "Total time (s)", "choice", self.total_time, self.total_time_values),
            FieldSpec("cycles_period", "Cycle period (s)", "choice", self.cycles_period, self.cycles_period_values),
            FieldSpec("gaits_period", "Gait period (s)", "choice", self.gaits_period, self.gaits_period_values),
            FieldSpec("dt", "dt (s)", "choice", self.dt, self.dt_values),
            FieldSpec("integration_method", "Integrator", "choice", self.integration_method, self.integration_methods),
            FieldSpec("simulation_speed", "Simulation speed", "choice", self.simulation_speed, self.simulation_speed_values),
        ]
        def apply(v):
            total_time = float(v["total_time"])
            cycles_period = float(v["cycles_period"])
            gaits_period = float(v["gaits_period"])
            dt = float(v["dt"])
            if not np.isclose(total_time / cycles_period, round(total_time / cycles_period)):
                self.status = "Total time must be a multiple of the cycle period."
                return False
            if not np.isclose(cycles_period / gaits_period, round(cycles_period / gaits_period)):
                self.status = "Cycle period must be a multiple of gait period."
                return False
            if not np.isclose(gaits_period / dt, round(gaits_period / dt)):
                self.status = "Gait period must be a multiple of dt."
                return False

            old_sequence = [row.copy() for row in self.gaits_sequence]
            old_gaits_period = self.gaits_period
            old_total_time = self.total_time
            old_dt = self.dt
            new_knot_count = int(round(total_time / dt)) + 1
            remapped_waypoints = []
            for waypoint in self.waypoints:
                new_knot = int(round(waypoint.knot * old_dt / dt))
                if new_knot >= new_knot_count:
                    self.status = (
                        f"Cannot shorten the simulation: waypoint at "
                        f"{waypoint.knot * old_dt:.3g}s would be outside the new duration."
                    )
                    return False
                remapped_waypoints.append(replace(waypoint, knot=new_knot))

            self.total_time, self.cycles_period, self.gaits_period, self.dt = total_time, cycles_period, gaits_period, dt
            self.integration_method = v["integration_method"]
            self.simulation_speed = float(v["simulation_speed"])
            self.waypoints = remapped_waypoints
            self.current_total_time = self.total_time
            self.current_cycles_period = self.cycles_period
            self.current_gaits_period = self.gaits_period
            self.cycles_number = int(round(self.total_time / self.cycles_period))
            self.gaits_number = int(round(self.total_time / self.gaits_period))
            self.make_gaits_sequence_grid(
                preserve=True,
                previous_sequence=old_sequence,
                previous_gaits_period=old_gaits_period,
                previous_total_time=old_total_time,
            )
            self.status = "Simulation settings updated."
            return True
        self._open_form("Simulation settings", fields, apply)

    def edit_model(self):
        fields = [
            FieldSpec("mass", "Mass (kg)", "number", self.mass, minimum=0.1),
            FieldSpec("g", "Gravity (m/s^2)", "number", self.g, minimum=0.1),
            FieldSpec("body_length_x", "Body length x (m)", "number", self.body_length_x, minimum=0.01),
            FieldSpec("body_length_y", "Body length y (m)", "number", self.body_length_y, minimum=0.01),
            FieldSpec("body_length_z", "Body length z (m)", "number", self.body_length_z, minimum=0.01),
            FieldSpec("lf_x", "Left fore foot x", "number", self.feet_pos[0][0]),
            FieldSpec("lf_y", "Left fore foot y", "number", self.feet_pos[0][1]),
            FieldSpec("lf_z", "Left fore foot z", "number", self.feet_pos[0][2]),
            FieldSpec("feet_height", "Feet height (m)", "number", self.feet_height, minimum=0.05),
            FieldSpec("feet_x_dist", "Feet dist x (m)", "number", self.feet_x_dist, minimum=0.0),
            FieldSpec("feet_y_dist", "Feet dist y (m)", "number", self.feet_y_dist, minimum=0.0),
        ]
        def apply(v):
            previous_nominal_height = self.feet_height + self.body_length_z / 2
            self.mass = float(v["mass"]); self.g = float(v["g"])
            self.body_length_x = float(v["body_length_x"]); self.body_length_y = float(v["body_length_y"]); self.body_length_z = float(v["body_length_z"])
            self.feet_pos[0] = [float(v["lf_x"]), float(v["lf_y"]), float(v["lf_z"])]
            self.feet_height = float(v["feet_height"]); self.feet_x_dist = float(v["feet_x_dist"]); self.feet_y_dist = float(v["feet_y_dist"])
            self.body_length_x = max(self.body_length_x, self.feet_x_dist)
            self.body_length_y = max(self.body_length_y, self.feet_y_dist)
            self.calculate_draw_new_quadruped_model(previous_nominal_height=previous_nominal_height)
            self.status = "Model updated."
        self._open_form("Model settings", fields, apply)

    def edit_inertia(self):
        fields = [
            FieldSpec("ixx", "Ixx", "number", self.I[0,0]), FieldSpec("ixy", "Ixy", "number", self.I[0,1]), FieldSpec("ixz", "Ixz", "number", self.I[0,2]),
            FieldSpec("iyy", "Iyy", "number", self.I[1,1]), FieldSpec("iyz", "Iyz", "number", self.I[1,2]), FieldSpec("izz", "Izz", "number", self.I[2,2]),
        ]
        def apply(v):
            candidate = np.array(
                [[v["ixx"], v["ixy"], v["ixz"]],
                 [v["ixy"], v["iyy"], v["iyz"]],
                 [v["ixz"], v["iyz"], v["izz"]]],
                dtype=float,
            )
            try:
                np.linalg.cholesky(candidate)
                candidate_inverse = np.linalg.inv(candidate)
            except np.linalg.LinAlgError:
                self.status = "Inertia tensor must be positive definite."
                return False
            self.I = candidate
            self.inv_I = candidate_inverse
            self.status = "Inertia updated."
            return True
        self._open_form("Inertia tensor", fields, apply)

    def edit_initial_state(self):
        fields = [
            FieldSpec("x", "Initial COM x", "number", self.initial_com_position[0]),
            FieldSpec("y", "Initial COM y", "number", self.initial_com_position[1]),
            FieldSpec("z", "Initial COM z", "number", self.initial_com_position[2]),
            FieldSpec("yaw", "Initial yaw z (deg)", "number", self.initial_body_orientation[0]),
            FieldSpec("pitch", "Initial pitch y (deg)", "number", self.initial_body_orientation[1]),
            FieldSpec("roll", "Initial roll x (deg)", "number", self.initial_body_orientation[2]),
        ]
        def apply(v):
            self.initial_com_position = np.array([v["x"], v["y"], v["z"]], dtype=float)
            self.initial_body_orientation = np.array([v["yaw"], v["pitch"], v["roll"]], dtype=float)
            self.status = "Initial state updated."
        self._open_form("Initial state", fields, apply)

    def edit_final_state(self):
        fields = [
            FieldSpec("x", "Final COM x", "number", self.final_com_position[0]),
            FieldSpec("y", "Final COM y", "number", self.final_com_position[1]),
            FieldSpec("z", "Final COM z", "number", self.final_com_position[2]),
            FieldSpec("yaw", "Final yaw z (deg)", "number", self.final_body_orientation[0]),
            FieldSpec("pitch", "Final pitch y (deg)", "number", self.final_body_orientation[1]),
            FieldSpec("roll", "Final roll x (deg)", "number", self.final_body_orientation[2]),
            FieldSpec("fix_position", "Fix final position", "choice", "yes" if self.fix_final_position else "no", ["yes", "no"]),
            FieldSpec("fix_orientation", "Fix final orientation", "choice", "yes" if self.fix_final_orientation else "no", ["yes", "no"]),
            FieldSpec("fix_linear_velocity", "Fix final linear velocity", "choice", "yes" if self.fix_final_linear_velocity else "no", ["yes", "no"]),
            FieldSpec("fix_angular_velocity", "Fix final angular velocity", "choice", "yes" if self.fix_final_angular_velocity else "no", ["yes", "no"]),
            FieldSpec("fix_feet", "Fix final feet", "choice", "yes" if self.fix_final_feet else "no", ["yes", "no"]),
        ]
        def apply(v):
            self.final_com_position = np.array([v["x"], v["y"], v["z"]], dtype=float)
            self.final_body_orientation = np.array([v["yaw"], v["pitch"], v["roll"]], dtype=float)
            self.fix_final_position = v["fix_position"] == "yes"
            self.fix_final_orientation = v["fix_orientation"] == "yes"
            self.fix_final_linear_velocity = v["fix_linear_velocity"] == "yes"
            self.fix_final_angular_velocity = v["fix_angular_velocity"] == "yes"
            self.fix_final_feet = v["fix_feet"] == "yes"
            self.status = "Final state updated."
        self._open_form("Final state", fields, apply)

    def edit_constraints_objective(self):
        tilt = 90.0 if self.max_body_tilt is None else float(self.max_body_tilt)
        fields = [
            FieldSpec("friction", "Friction coefficient mu", "number", self.friction_coefficient, minimum=0.0),
            FieldSpec("max_tilt", "Max body tilt deg (90=off)", "number", tilt, minimum=0.0, maximum=90.0),
            FieldSpec("swing_clearance", "Swing clearance (m)", "number", self.swing_clearance, minimum=0.0),
            FieldSpec("leg_length_mode", "Leg length mode", "choice", self.leg_length_mode, self.leg_length_modes),
            FieldSpec("control_effort", "Objective: control effort", "number", self.objective_control_effort, minimum=0.0),
            FieldSpec("control_rate", "Objective: control rate", "number", self.objective_control_rate, minimum=0.0),
            FieldSpec("body_motion", "Objective: body motion smoothness", "number", self.objective_body_motion, minimum=0.0),
            FieldSpec("nominal_height", "Objective: nominal height", "number", self.objective_nominal_height, minimum=0.0),
            FieldSpec("foot_clearance", "Objective: foot clearance soft", "number", self.objective_foot_clearance, minimum=0.0),
            FieldSpec("upright", "Objective: upright", "number", self.objective_upright, minimum=0.0),
            FieldSpec("waypoint", "Objective: waypoint scale", "number", self.objective_waypoint, minimum=0.0),
        ]
        def apply(v):
            self.friction_coefficient = float(v["friction"])
            self.max_body_tilt = None if float(v["max_tilt"]) >= 90.0 else float(v["max_tilt"])
            self.swing_clearance = float(v["swing_clearance"])
            self.leg_length_mode = v["leg_length_mode"]
            self.objective_control_effort = float(v["control_effort"])
            self.objective_control_rate = float(v["control_rate"])
            self.objective_body_motion = float(v["body_motion"])
            self.objective_nominal_height = float(v["nominal_height"])
            self.objective_foot_clearance = float(v["foot_clearance"])
            self.objective_upright = float(v["upright"])
            self.objective_waypoint = float(v["waypoint"])
            self.status = "Constraints/objective updated."
        self._open_form("Constraints and objective", fields, apply)

    def edit_view(self):
        fields = [
            FieldSpec("x_axis", "X axis range", "choice", self.x_axis_range, self.axis_range_values),
            FieldSpec("y_axis", "Y axis range", "choice", self.y_axis_range, self.axis_range_values),
            FieldSpec("z_axis", "Z axis range", "choice", self.z_axis_range, self.axis_range_values),
            FieldSpec("sensitivity", "Control sensitivity", "choice", self.sensitivity_degrees[self.sensitivity_values.index(self.workspace_sensitivity)], self.sensitivity_degrees),
        ]
        def apply(v):
            self.x_axis_range = int(v["x_axis"]); self.y_axis_range = int(v["y_axis"]); self.z_axis_range = int(v["z_axis"])
            self.workspace_sensitivity = self.sensitivity_values[self.sensitivity_degrees.index(v["sensitivity"])]
            self.create_workspace_points_links(); self.apply_workspace_transformation()
            self.status = "View updated."
        self._open_form("View settings", fields, apply)

    # ---------- waypoints ----------
    def manage_waypoints(self):
        if not self.waypoints:
            self.add_waypoint(); return
        # show list then action
        names = [f"{i}: t={wp.knot*self.dt:.2f}s {wp.mode}" for i, wp in enumerate(self.waypoints)] + ["add new", "clear all"]
        fields = [FieldSpec("selection", "Waypoints", "choice", names[0], names)]
        def apply(v):
            sel = v["selection"]
            if sel == "add new":
                self.add_waypoint()
            elif sel == "clear all":
                self.waypoints = []; self.status = "Waypoints cleared."
            else:
                idx = int(sel.split(":", 1)[0])
                self.edit_waypoint(idx)
        self._open_form("Waypoints", fields, apply)

    def add_waypoint(self):
        self.edit_waypoint(None)

    def edit_waypoint(self, index):
        wp = self.waypoints[index] if index is not None else None
        max_time = self.current_total_time
        fields = [
            FieldSpec("time", "Time (s)", "number", 0.0 if wp is None else wp.knot * self.dt, minimum=0.0, maximum=max_time),
            FieldSpec("mode", "Mode", "choice", "hard" if wp is None else wp.mode, ["hard", "soft"]),
            FieldSpec("weight", "Soft weight", "number", 100.0 if wp is None else wp.weight, minimum=0.0),
            FieldSpec("use_position", "Constrain position", "choice", "yes" if (wp and wp.position is not None) or wp is None else "no", ["yes", "no"]),
            FieldSpec("pos_x", "Pos x", "number", (self.initial_com_position[0] if wp is None or wp.position is None else wp.position[0])),
            FieldSpec("pos_y", "Pos y", "number", (self.initial_com_position[1] if wp is None or wp.position is None else wp.position[1])),
            FieldSpec("pos_z", "Pos z", "number", (self.initial_com_position[2] if wp is None or wp.position is None else wp.position[2])),
            FieldSpec("use_orientation", "Constrain orientation", "choice", "yes" if (wp and wp.orientation is not None) or wp is None else "no", ["yes", "no"]),
            FieldSpec("yaw", "Yaw z (deg)", "number", 0.0 if wp is None or wp.orientation is None else R_to_ZYX(q_to_R(wp.orientation))[0]),
            FieldSpec("pitch", "Pitch y (deg)", "number", 0.0 if wp is None or wp.orientation is None else R_to_ZYX(q_to_R(wp.orientation))[1]),
            FieldSpec("roll", "Roll x (deg)", "number", 0.0 if wp is None or wp.orientation is None else R_to_ZYX(q_to_R(wp.orientation))[2]),
            FieldSpec("use_linear_velocity", "Constrain linear velocity", "choice", "no" if wp is None or wp.linear_velocity is None else "yes", ["yes", "no"]),
            FieldSpec("vx", "Vel x", "number", 0.0 if wp is None or wp.linear_velocity is None else wp.linear_velocity[0]),
            FieldSpec("vy", "Vel y", "number", 0.0 if wp is None or wp.linear_velocity is None else wp.linear_velocity[1]),
            FieldSpec("vz", "Vel z", "number", 0.0 if wp is None or wp.linear_velocity is None else wp.linear_velocity[2]),
            FieldSpec("use_angular_velocity", "Constrain angular velocity", "choice", "no" if wp is None or wp.angular_velocity is None else "yes", ["yes", "no"]),
            FieldSpec("wx", "Omega x", "number", 0.0 if wp is None or wp.angular_velocity is None else wp.angular_velocity[0]),
            FieldSpec("wy", "Omega y", "number", 0.0 if wp is None or wp.angular_velocity is None else wp.angular_velocity[1]),
            FieldSpec("wz", "Omega z", "number", 0.0 if wp is None or wp.angular_velocity is None else wp.angular_velocity[2]),
        ]
        if index is not None:
            fields.append(FieldSpec("delete", "Delete this waypoint", "choice", "no", ["no", "yes"]))
        def apply(v):
            if index is not None and v.get("delete") == "yes":
                self.waypoints.pop(index); self.status = "Waypoint deleted."; return
            knot = int(round(float(v["time"]) / self.dt))
            knot = max(0, min(int(round(self.current_total_time / self.dt)), knot))
            new_wp = Waypoint(knot=knot, mode=v["mode"], weight=float(v["weight"]))
            if v["use_position"] == "yes":
                new_wp.position = np.array([v["pos_x"], v["pos_y"], v["pos_z"]], dtype=float)
            if v["use_orientation"] == "yes":
                new_wp.orientation = R_to_q(ZYX_to_R(v["yaw"], v["pitch"], v["roll"]))
            if v["use_linear_velocity"] == "yes":
                new_wp.linear_velocity = np.array([v["vx"], v["vy"], v["vz"]], dtype=float)
            if v["use_angular_velocity"] == "yes":
                new_wp.angular_velocity = np.array([v["wx"], v["wy"], v["wz"]], dtype=float)
            if index is None:
                self.waypoints.append(new_wp)
            else:
                self.waypoints[index] = new_wp
            self.waypoints.sort(key=lambda w: w.knot)
            self.status = f"Waypoint saved ({len(self.waypoints)} total)."
        self._open_form("Waypoint" if index is None else f"Edit waypoint {index}", fields, apply)

    # ---------- gait grid ----------
    def make_gaits_sequence_grid(
        self, preserve=False, previous_sequence=None, previous_gaits_period=None, previous_total_time=None
    ):
        self.current_total_time = self.total_time
        self.current_cycles_period = self.cycles_period
        self.current_gaits_period = self.gaits_period
        current_gaits_number = max(1, int(round(self.current_total_time / self.current_gaits_period)))
        self.gaits_number = current_gaits_number
        self.cycles_number = max(1, int(round(self.current_total_time / self.current_cycles_period)))

        old_sequence = previous_sequence if previous_sequence is not None else self.gaits_sequence
        old_period = previous_gaits_period if previous_gaits_period is not None else self.current_gaits_period
        old_total = previous_total_time if previous_total_time is not None else self.current_total_time
        new_sequence = [[False for _ in range(current_gaits_number)] for _ in range(self.feet_number)]
        if preserve and old_sequence and old_period > 0.0:
            for foot in range(min(self.feet_number, len(old_sequence))):
                for gait in range(current_gaits_number):
                    sample_time = (gait + 0.5) * self.current_gaits_period
                    if sample_time >= old_total:
                        continue
                    old_index = int(sample_time / old_period)
                    if old_index < len(old_sequence[foot]):
                        new_sequence[foot][gait] = bool(old_sequence[foot][old_index])
        self.gaits_sequence = new_sequence
        self.chosen_cycle = min(max(0, self.chosen_cycle), self.cycles_number - 1)
        self.gait_rects = []
        if not preserve:
            self.gait_scroll = 0
            # Seed a usable contact schedule instead of starting with every
            # foot in swing (which makes a stationary optimization infeasible).
            self.apply_move_type_to_all_cycles()
            self.status = f"New gait grid created with the {self.chosen_move_type} pattern."

    def toggle_gait(self, foot, gait):
        self.gaits_sequence[foot][gait] = not self.gaits_sequence[foot][gait]

    def set_gait(self, foot, gait, value):
        self.gaits_sequence[foot][gait] = bool(value)

    def apply_move_type_to_cycle(self):
        cycles_number = max(1, int(round(self.current_total_time / self.current_cycles_period)))
        gaits_number_per_cycle = max(1, int(round(self.current_total_time / self.current_gaits_period / cycles_number)))
        move_type_index = self.move_types_list.index(self.chosen_move_type)
        cycle = max(0, min(cycles_number - 1, int(self.chosen_cycle)))
        for foot in range(self.feet_number):
            contact_gaits = []
            for interval in self.move_types_contact_phases[move_type_index][foot]:
                contact_gaits += list(range(int(interval[0] * gaits_number_per_cycle), int(interval[1] * gaits_number_per_cycle)))
            for gait in range(gaits_number_per_cycle):
                idx = cycle * gaits_number_per_cycle + gait
                if idx < len(self.gaits_sequence[foot]):
                    self.gaits_sequence[foot][idx] = gait in contact_gaits
        self.status = f"Applied {self.chosen_move_type} to cycle {cycle + 1}."

    def apply_move_type_to_all_cycles(self):
        cycles_number = max(1, int(round(self.current_total_time / self.current_cycles_period)))
        previous_cycle = self.chosen_cycle
        for cycle in range(cycles_number):
            self.chosen_cycle = cycle
            self.apply_move_type_to_cycle()
        self.chosen_cycle = min(previous_cycle, cycles_number - 1)
        self.status = f"Applied {self.chosen_move_type} to all cycles."

    def clear_gaits(self):
        for foot in range(self.feet_number):
            for gait in range(len(self.gaits_sequence[foot])):
                self.gaits_sequence[foot][gait] = False
        self.status = "Gait grid cleared."

    # ---------- optimization ----------
    def _world_foot_positions(self, com_position, body_orientation):
        R = ZYX_to_R(body_orientation[0], body_orientation[1], body_orientation[2])
        foot_offsets = self.feet_pos - self.center_of_mass
        positions = com_position.reshape(3) + (R @ foot_offsets.T).T
        # All nominal endpoint feet are placed on the ground plane. Leaving the
        # rotated z-components here can conflict with the ground-contact bounds
        # when the requested endpoint body orientation has pitch or roll.
        positions[:, 2] = 0.0
        return positions

    def run_optimization_simulation(self):
        if self.optimization_pending:
            self.status = "An optimization is already running."
            return
        if self.K > 0 and self.simulation_is_running:
            self.simulation_is_running = False

        try:
            self.inv_I = np.linalg.inv(self.I)
            initial_q_body = R_to_q(
                ZYX_to_R(*self.initial_body_orientation)
            )
            final_q_body = R_to_q(
                ZYX_to_R(*self.final_body_orientation)
            )
            initial_feet = self._world_foot_positions(
                self.initial_com_position, self.initial_body_orientation
            )
            final_feet = self._world_foot_positions(
                self.final_com_position, self.final_body_orientation
            )
            x0 = np.concatenate((
                self.initial_com_position, np.zeros(3), initial_q_body,
                np.zeros(3), initial_feet.ravel(),
            ))
            x_target = np.concatenate((
                self.final_com_position, np.zeros(3), final_q_body,
                np.zeros(3), final_feet.ravel(),
            ))

            knot_count = int(round(self.current_total_time / self.dt)) + 1
            phases = np.zeros((self.feet_number, knot_count), dtype=bool)
            current_gaits_number = int(round(self.current_total_time / self.current_gaits_period))
            time_steps_per_gait = int(round(self.current_gaits_period / self.dt))
            for foot in range(self.feet_number):
                for gait in range(current_gaits_number):
                    value = self.gaits_sequence[foot][gait] if gait < len(self.gaits_sequence[foot]) else False
                    start_index = gait * time_steps_per_gait
                    stop_index = min(knot_count, start_index + time_steps_per_gait)
                    phases[foot, start_index:stop_index] = value
            if knot_count > 1:
                phases[:, -1] = phases[:, -2]

            settings = ConstraintSettings(
                mu=self.friction_coefficient,
                leg_length_mode=self.leg_length_mode,
                leg_top_points_reference=self.feet_pos + np.array([0.0, 0.0, self.feet_height]) - self.center_of_mass,
                leg_length=self.feet_height,
                max_body_tilt=self.max_body_tilt,
                swing_clearance=self.swing_clearance,
                leg_bounds=np.array(self.legs_bounds),
                max_force=10 * self.mass * self.g,
                fix_final_position=self.fix_final_position,
                fix_final_orientation=self.fix_final_orientation,
                fix_final_linear_velocity=self.fix_final_linear_velocity,
                fix_final_angular_velocity=self.fix_final_angular_velocity,
                fix_final_feet=self.fix_final_feet,
            )
            objective = ObjectiveSettings(
                control_effort=self.objective_control_effort,
                control_rate=self.objective_control_rate,
                body_motion=self.objective_body_motion,
                nominal_height=self.objective_nominal_height,
                foot_clearance=self.objective_foot_clearance,
                upright=self.objective_upright,
                waypoint=self.objective_waypoint,
            )
            model = QuadrupedDynamics(self.mass, self.g, self.I, self.feet_number)
            problem = TrajectoryOptimization(
                model, x0, x_target, knot_count, self.dt, phases, settings,
                integration_method=self.integration_method,
                objective_settings=objective,
                waypoints=self.waypoints,
            )
        except Exception as exc:
            self.status = f"Could not prepare optimization: {type(exc).__name__}: {exc}"
            return

        self.K = knot_count
        self.feet_phases = phases
        self.visualize_quadruped_initial_state()
        self.optimization_pending = True
        self.status = "Solving optimization in background..."

        def solve_in_background(optimization_problem):
            try:
                result, info = optimization_problem.solve()
                result = np.asarray(result, dtype=float)
            except Exception as exc:
                self.optimization_queue.put(("error", type(exc).__name__, str(exc)))
            else:
                self.optimization_queue.put((
                    "success", result, info,
                    optimization_problem.K, optimization_problem.N, optimization_problem.M,
                ))

        self.optimization_thread = threading.Thread(
            target=solve_in_background,
            args=(problem,),
            name="quadruped-optimizer",
            daemon=True,
        )
        self.optimization_thread.start()
        self._build_buttons()

    def _poll_optimization_results(self):
        try:
            result = self.optimization_queue.get_nowait()
        except queue.Empty:
            return

        self.optimization_pending = False
        self.optimization_thread = None
        if result[0] == "error":
            _, error_type, message = result
            self.status = f"Optimization error: {error_type}: {message}"
            self._build_buttons()
            return

        _, xopt, info, knot_count, state_dim, control_dim = result
        expected_size = knot_count * state_dim + (knot_count - 1) * control_dim
        if xopt.ndim != 1 or xopt.size != expected_size or not np.all(np.isfinite(xopt)):
            self.status = "Optimization error: solver returned an invalid trajectory."
            self._build_buttons()
            return

        # IPOPT may return a finite iterate even when it detected infeasibility,
        # exhausted its iteration budget, or otherwise failed. Do not silently
        # present such an iterate as a successful simulated trajectory.
        status = info.get("status", -1) if isinstance(info, dict) else -1
        status_message = info.get("status_msg", "") if isinstance(info, dict) else ""
        if status not in (0, 1, 6):
            detail = f" {status_message}" if status_message else ""
            self.status = f"Optimization did not produce an accepted solution (status={status}).{detail}"
            self._build_buttons()
            return

        self.K = knot_count
        self.N = state_dim
        self.M = control_dim
        self.trajectory_states_list = [
            xopt[k * state_dim:(k + 1) * state_dim].copy()
            for k in range(knot_count)
        ]
        control_offset = knot_count * state_dim
        self.trajectory_control_inputs_list = [
            xopt[control_offset + k * control_dim:control_offset + (k + 1) * control_dim].copy()
            for k in range(knot_count - 1)
        ]
        self.quadruped_traj_com_locations = [
            state[:self.body_position_dim].copy() for state in self.trajectory_states_list
        ]
        self.quadruped_traj_body_orientations = [
            state[self.body_com_dim:self.body_com_dim + 4].copy()
            for state in self.trajectory_states_list
        ]
        self.quadruped_traj_feet_positions = [
            state[self.body_state_dim:state_dim].copy()
            for state in self.trajectory_states_list
        ]
        self.trajectory_steps_counter = 0
        self.status = f"Optimization status={status} {status_message}".strip()
        self.simulation_is_running = True
        self.last_sim_ms = pygame.time.get_ticks()
        self._build_buttons()

    def visualize_quadruped_initial_state(self):
        self.simulation_is_running = False
        self.x_transfer_quadruped_com = self.initial_com_position[0] - self.center_of_mass[0]
        self.y_transfer_quadruped_com = self.initial_com_position[1] - self.center_of_mass[1]
        self.z_transfer_quadruped_com = self.initial_com_position[2] - self.center_of_mass[2]
        self.rotate_quadruped_matrix = ZYX_to_R(self.initial_body_orientation[0], self.initial_body_orientation[1], self.initial_body_orientation[2])
        self.apply_workspace_transformation()
        self.status = "Showing initial state."

    def visualize_quadruped_final_state(self):
        self.simulation_is_running = False
        self.x_transfer_quadruped_com = self.final_com_position[0] - self.center_of_mass[0]
        self.y_transfer_quadruped_com = self.final_com_position[1] - self.center_of_mass[1]
        self.z_transfer_quadruped_com = self.final_com_position[2] - self.center_of_mass[2]
        self.rotate_quadruped_matrix = ZYX_to_R(self.final_body_orientation[0], self.final_body_orientation[1], self.final_body_orientation[2])
        self.apply_workspace_transformation()
        self.status = "Showing final state."

    def replay_trajectory(self):
        if self.optimization_pending:
            self.status = "Optimization is still running."
            return
        if not self.trajectory_states_list or self.K <= 0:
            self.status = "No optimized trajectory to replay."
            return
        self.trajectory_steps_counter = 0
        self.simulation_is_running = True
        self.last_sim_ms = pygame.time.get_ticks()
        self.status = "Replaying optimized trajectory."

    # ---------- rendering / main loop ----------
    def layout(self):
        w, h = self.screen.get_size()
        panel_w = max(420, min(560, int(w * 0.36)))
        # Reserve a dedicated status strip below the gait editor. Without this,
        # the grid background was painted over the status message every frame.
        content_height = max(260, h - 260)
        self.viewport = pygame.Rect(16, 56, max(320, w - panel_w - 48), content_height)
        self.panel = pygame.Rect(self.viewport.right + 16, 56, panel_w, content_height)
        self.gait_area = pygame.Rect(16, self.viewport.bottom + 16, max(1, w - 32), max(1, h - self.viewport.bottom - 64))
        self.status_bar = pygame.Rect(0, max(0, h - 36), w, min(36, h))
        self.scroll_panel = max(0, min(self.scroll_panel, self._panel_max_scroll()))
        self._build_buttons()

    def _panel_button_clip(self):
        return pygame.Rect(
            self.panel.x + 4,
            self.panel.y + 42,
            max(1, self.panel.w - 8),
            max(1, self.panel.h - 42 - 92),
        )

    def _panel_max_scroll(self):
        content_height = getattr(self, "panel_content_h", 0)
        available_height = max(1, self.panel.h - 42 - 92)
        return max(0, content_height - available_height)

    def _build_buttons(self):
        x = self.panel.x + 10
        y = self.panel.y + 42 - self.scroll_panel
        w = (self.panel.w - 30) // 2
        h = 28
        gap = 8
        self.buttons = []
        self.panel_sections = []

        if not hasattr(self, "menu_section"):
            self.menu_section = "Trajectory"

        tabs = ["Setup", "Motion", "Trajectory", "View"]
        tab_w = (self.panel.w - 20 - (len(tabs) - 1) * 6) // len(tabs)
        for i, tab in enumerate(tabs):
            rect = pygame.Rect(self.panel.x + 10 + i * (tab_w + 6), self.panel.y + 10, tab_w, 24)
            active = tab == self.menu_section
            self.buttons.append(Button(
                rect, tab, lambda t=tab: self._set_menu_section(t),
                bg=(70, 90, 130) if active else (50, 56, 70),
                fg=(255, 255, 255),
            ))

        sections = {
            "Setup": [
                ("Simulation", [
                    ("Simulation", self.edit_simulation),
                    ("Model", self.edit_model),
                    ("Inertia", self.edit_inertia),
                    ("Default model", self.get_default_quadruped_robot_model),
                    ("Model info", self.show_current_quadruped_robot_model),
                ]),
                ("State / constraints", [
                    ("Initial state", self.edit_initial_state),
                    ("Final state", self.edit_final_state),
                    ("Constraints/Objective", self.edit_constraints_objective),
                    ("Waypoints", self.manage_waypoints),
                ]),
            ],
            "Motion": [
                ("Gait editing", [
                    (f"Move: {self.chosen_move_type}", self.cycle_move_type),
                    ("Apply to cycle", self.apply_move_type_to_cycle),
                    ("Apply to all", self.apply_move_type_to_all_cycles),
                    ("Prev cycle", lambda: self._change_cycle(-1)),
                    ("Next cycle", lambda: self._change_cycle(1)),
                    ("Clear gaits", self.clear_gaits),
                    ("New gait grid", self.make_gaits_sequence_grid),
                ]),
            ],
            "Trajectory": [
                ("Optimization / playback", [
                    ("Run optimization", self.run_optimization_simulation),
                    ("Replay trajectory", self.replay_trajectory),
                    ("Show initial", self.visualize_quadruped_initial_state),
                    ("Show final", self.visualize_quadruped_final_state),
                ]),
            ],
            "View": [
                ("Viewport", [
                    ("View settings", self.edit_view),
                    ("Reset view", self.reset_workspace),
                    ("Toggle terrain", lambda: self._toggle("axis_terrain_enable", "terrain")),
                    ("Toggle robot", lambda: self._toggle("quadruped_robot_enable", "robot")),
                    ("Toggle points", lambda: self._toggle("quadruped_points_enable", "points")),
                ]),
            ],
        }

        for title, defs in sections.get(self.menu_section, []):
            self.panel_sections.append((title, x, y))
            y += 22
            for i, (text, action) in enumerate(defs):
                col = i % 2
                row = i // 2
                rect = pygame.Rect(x + col * (w + gap), y + row * (h + gap), w, h)
                self.buttons.append(Button(rect, text, action))
            rows = (len(defs) + 1) // 2
            y += rows * (h + gap) + 10

        self.panel_content_h = (y + self.scroll_panel) - (self.panel.y + 42) + 20
        self.scroll_panel = max(0, min(self.scroll_panel, self._panel_max_scroll()))

    def cycle_move_type(self):
        i = self.move_types_list.index(self.chosen_move_type)
        self.chosen_move_type = self.move_types_list[(i + 1) % len(self.move_types_list)]
        self.status = f"Move type: {self.chosen_move_type}"
        self._build_buttons()

    def _set_menu_section(self, section):
        self.menu_section = section
        self.scroll_panel = 0
        self._build_buttons()

    def _change_cycle(self, delta):
        cycles_number = max(1, int(round(self.current_total_time / self.current_cycles_period)))
        self.chosen_cycle = (self.chosen_cycle + delta) % cycles_number
        self.status = f"Selected cycle: {self.chosen_cycle + 1}/{cycles_number}"

    def draw_frame(self):
        self.screen.fill((18, 20, 26))
        draw_text(self.screen, f"Quadruped robot API {self.instance + 1}", (16, 14), (255, 220, 120), ui_module.FONT_BIG)
        self._draw_viewport()
        self._draw_panel()
        self._draw_gait_grid()
        pygame.draw.rect(self.screen, (24, 27, 34), self.status_bar)
        old_clip = self.screen.get_clip()
        self.screen.set_clip(self.status_bar)
        draw_text(self.screen, self.status, (16, self.status_bar.y + 9), (180, 220, 180), ui_module.FONT_SMALL)
        self.screen.set_clip(old_clip)
        if self.overlay:
            self.overlay.draw(self.screen)

    def _draw_viewport(self):
        pygame.draw.rect(self.screen, (34, 36, 42), self.viewport, border_radius=8)
        pygame.draw.rect(self.screen, (90, 95, 110), self.viewport, 1, border_radius=8)
        old_clip = self.screen.get_clip()
        self.screen.set_clip(self.viewport)
        if not hasattr(self, "canvas_points"):
            self.screen.set_clip(old_clip)
            return
        # terrain
        if self.axis_terrain_enable:
            terrain = [4, 5, 6, 7]
            pts = [(self.canvas_points[i][0], self.canvas_points[i][1]) for i in terrain]
            pygame.draw.polygon(self.screen, (80, 80, 85), pts)
            # axes
            origin = self.canvas_points[0]
            for idx, color, label in [(1, (220, 80, 80), "x"), (2, (80, 220, 120), "y"), (3, (90, 150, 255), "z")]:
                p = self.canvas_points[idx]
                pygame.draw.line(self.screen, color, (origin[0], origin[1]), (p[0], p[1]), 2)
                draw_text(self.screen, label, (p[0] + 4, p[1] - 8), color, ui_module.FONT_SMALL)
        # robot links
        if self.quadruped_robot_enable:
            for point in range(len(self.points_links)):
                if self.points_links[point] is None:
                    continue
                for link in self.points_links[point]:
                    if link < self.axis_terrain_points_num:
                        continue
                    p1 = self.canvas_points[point]
                    p2 = self.canvas_points[link]
                    color = (220, 90, 90) if link < self.axis_terrain_points_num + 2 * self.feet_number else (90, 150, 255)
                    if point == self.axis_terrain_points_num + 3 * self.feet_number and link == self.axis_terrain_points_num + 3 * self.feet_number + 2:
                        color = (220, 100, 220)
                    pygame.draw.line(self.screen, color, (p1[0], p1[1]), (p2[0], p2[1]), 4)
            if self.quadruped_points_enable:
                for i in range(self.axis_terrain_points_num, len(self.canvas_points)):
                    p = self.canvas_points[i]
                    color = (40, 220, 120) if i == len(self.canvas_points) - 1 else (240, 240, 240)
                    pygame.draw.circle(self.screen, color, (int(p[0]), int(p[1])), 4)
        # hint
        draw_text(self.screen, "LMB rotate, RMB pan, wheel zoom, R reset", (self.viewport.x + 8, self.viewport.y + 8), (180, 180, 180), ui_module.FONT_SMALL)
        self.screen.set_clip(old_clip)

    def _draw_panel(self):
        pygame.draw.rect(self.screen, (30, 33, 40), self.panel, border_radius=8)
        pygame.draw.rect(self.screen, (90, 95, 110), self.panel, 1, border_radius=8)
        draw_text(self.screen, "Controls", (self.panel.x + 10, self.panel.y + 8), (255, 220, 120), ui_module.FONT_BIG)
        # tabs
        old_clip = self.screen.get_clip()
        mouse_position = pygame.mouse.get_pos()
        for b in self.buttons:
            if b.rect.y < self.panel.y + 40:
                b.hover = b.rect.collidepoint(mouse_position)
                b.draw(self.screen)
        # section labels + action buttons
        self.screen.set_clip(self._panel_button_clip())
        for title, sx, sy in getattr(self, "panel_sections", []):
            draw_text(self.screen, title, (sx, sy), (170, 210, 255), ui_module.FONT_SMALL)
        for b in self.buttons:
            if b.rect.y < self.panel.y + 40:
                continue
            b.hover = b.rect.collidepoint(mouse_position)
            b.draw(self.screen)
        self.screen.set_clip(old_clip)
        # status box
        lines = [
            f"dt={self.dt:g}s | T={self.total_time:g}s | gait={self.gaits_period:g}s",
            f"{self.integration_method} | speed={self.simulation_speed:g} | legs={self.leg_length_mode}",
            f"mu={self.friction_coefficient:.2f} | tilt={self.max_body_tilt if self.max_body_tilt is not None else 'off'} | clear={self.swing_clearance:.2f}",
            f"waypoints={len(self.waypoints)} | cycle={self.chosen_cycle+1}/{max(1,int(round(self.current_total_time/self.current_cycles_period)))} | {self.chosen_move_type}",
        ]
        y = self.panel.bottom - 82
        for line in lines:
            draw_text(self.screen, line, (self.panel.x + 10, y), (200, 210, 220), ui_module.FONT_SMALL)
            y += 18

    def _draw_gait_grid(self):
        pygame.draw.rect(self.screen, (28, 31, 38), self.gait_area, border_radius=8)
        pygame.draw.rect(self.screen, (90, 95, 110), self.gait_area, 1, border_radius=8)
        grid = pygame.Rect(self.gait_area.x + 90, self.gait_area.y + 34, self.gait_area.w - 110, self.gait_area.h - 44)
        rows = self.feet_number
        total_cols = max(1, len(self.gaits_sequence[0]) if self.gaits_sequence else 1)
        # Keep cells large enough to click. Long schedules are horizontally
        # scrollable with the mouse wheel while the pointer is over this grid.
        visible_cols = min(total_cols, max(1, int(grid.w // 12)))
        max_scroll = max(0, total_cols - visible_cols)
        self.gait_scroll = max(0, min(int(self.gait_scroll), max_scroll))
        first_col = self.gait_scroll
        last_col = min(total_cols, first_col + visible_cols)
        shown_cols = max(1, last_col - first_col)
        draw_text(
            self.screen,
            f"Gait schedule · wheel to scroll ({first_col + 1}-{last_col}/{total_cols}). LF blue, LH green, RF orange, RH purple",
            (self.gait_area.x + 10, self.gait_area.y + 8),
            (230, 230, 230),
            ui_module.FONT_SMALL,
        )
        cell_w = grid.w / shown_cols
        cell_h = grid.h / rows
        labels = ["LF", "LH", "RF", "RH"]
        colors = [(70, 130, 255), (80, 200, 120), (255, 170, 70), (190, 120, 255)]
        old_clip = self.screen.get_clip()
        self.screen.set_clip(self.gait_area)
        self.gait_rects = []
        for r in range(rows):
            draw_text(self.screen, labels[r], (self.gait_area.x + 24, grid.y + r * cell_h + cell_h / 2 - 8), colors[r], ui_module.FONT_SMALL)
            for display_col, gait_index in enumerate(range(first_col, last_col)):
                rect = pygame.Rect(grid.x + display_col * cell_w, grid.y + r * cell_h, max(1, cell_w - 2), max(1, cell_h - 2))
                active = self.gaits_sequence[r][gait_index]
                color = colors[r] if active else (50, 54, 64)
                pygame.draw.rect(self.screen, color, rect, border_radius=3)
                self.gait_rects.append((rect, r, gait_index))
        self.screen.set_clip(old_clip)

        cycles_number = max(1, int(round(self.current_total_time / self.current_cycles_period)))
        gaits_per_cycle = max(1, total_cols // cycles_number)
        for cycle_boundary in range(1, cycles_number):
            boundary_col = cycle_boundary * gaits_per_cycle
            if first_col < boundary_col < last_col:
                x = grid.x + (boundary_col - first_col) * cell_w
                pygame.draw.line(self.screen, (240, 240, 240), (x, grid.y), (x, grid.bottom), 1)

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.running = False
            return
        if event.type == pygame.VIDEORESIZE:
            width = max(800, int(event.w))
            height = max(600, int(event.h))
            self.screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
            self.layout()
            if self.overlay:
                self.overlay.layout(self.screen.get_rect())
            self.apply_workspace_transformation()
            return
        if self.overlay:
            self.overlay.handle(event)
            return

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.running = False
            elif event.key == pygame.K_r:
                self.reset_workspace()
            elif event.key == pygame.K_SPACE:
                self.run_optimization_simulation()
            elif event.key == pygame.K_i:
                self.visualize_quadruped_initial_state()
            elif event.key == pygame.K_f:
                self.visualize_quadruped_final_state()
            return

        if event.type == pygame.MOUSEWHEEL:
            mouse_position = pygame.mouse.get_pos()
            if self._panel_button_clip().collidepoint(mouse_position):
                self.scroll_panel = max(0, min(self._panel_max_scroll(), self.scroll_panel - event.y * 30))
                self._build_buttons()
            elif self.gait_area.collidepoint(mouse_position):
                grid_width = max(1, self.gait_area.w - 110)
                total_cols = max(1, len(self.gaits_sequence[0]) if self.gaits_sequence else 1)
                visible_cols = min(total_cols, max(1, int(grid_width // 12)))
                step = max(1, visible_cols // 4)
                self.gait_scroll = max(0, min(total_cols - visible_cols, self.gait_scroll - event.y * step))
            elif self.viewport.collidepoint(mouse_position):
                if event.y > 0 and self.scale_parameter <= 15.0:
                    self.scale_parameter += self.workspace_sensitivity / 5.0
                elif event.y < 0 and self.scale_parameter >= 0.2:
                    self.scale_parameter -= self.workspace_sensitivity / 5.0
                self.apply_workspace_transformation()
            return

        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                # buttons
                for b in self.buttons:
                    rect = b.rect
                    in_panel = rect.y < self.panel.y + 40 or self._panel_button_clip().collidepoint(event.pos)
                    if rect.collidepoint(event.pos) and in_panel:
                        if self.optimization_pending and b.text not in {
                            "Setup", "Motion", "Trajectory", "View", "View settings", "Reset view", "Toggle terrain", "Toggle robot", "Toggle points", "Model info"
                        }:
                            self.status = "Controls are locked while optimization is running."
                            return
                        b.action()
                        self._build_buttons()
                        return
                # gait grid
                if not self.optimization_pending:
                    for rect, r, c in self.gait_rects:
                        if rect.collidepoint(event.pos):
                            self.toggle_gait(r, c)
                            return
                if self.viewport.collidepoint(event.pos):
                    self.dragging_rotate = True
                    self.last_mouse = event.pos
            elif event.button == 3 and self.viewport.collidepoint(event.pos):
                self.dragging_pan = True
                self.last_mouse = event.pos
            elif event.button == 4 and self.viewport.collidepoint(event.pos):
                self.scale_parameter = min(15.0, self.scale_parameter + self.workspace_sensitivity / 5.0)
                self.apply_workspace_transformation()
            elif event.button == 5 and self.viewport.collidepoint(event.pos):
                self.scale_parameter = max(0.2, self.scale_parameter - self.workspace_sensitivity / 5.0)
                self.apply_workspace_transformation()
            return

        if event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                self.dragging_rotate = False
            if event.button == 3:
                self.dragging_pan = False
            return

        if event.type == pygame.MOUSEMOTION:
            if self.dragging_rotate:
                dx = event.pos[0] - self.last_mouse[0]
                dy = event.pos[1] - self.last_mouse[1]
                self.rot_z_workspace += self.workspace_sensitivity / 2 * dx
                self.rot_y_workspace += self.workspace_sensitivity / 2 * dy
                self.last_mouse = event.pos
                self.apply_workspace_transformation()
            elif self.dragging_pan:
                dx = event.pos[0] - self.last_mouse[0]
                dy = -event.pos[1] + self.last_mouse[1]
                self.y_cor_workspace_center += 2 * self.workspace_sensitivity * dx
                self.z_cor_workspace_center += 2 * self.workspace_sensitivity * dy
                self.last_mouse = event.pos
                self.apply_workspace_transformation()

    def update_simulation(self):
        self._poll_optimization_results()
        if not self.simulation_is_running or self.K <= 0:
            return
        now = pygame.time.get_ticks()
        interval = max(10, int(1000 * self.dt / max(self.simulation_speed, 1e-6)))
        if now - self.last_sim_ms < interval:
            return
        self.last_sim_ms = now
        if self.trajectory_steps_counter < self.K:
            state = self.trajectory_states_list[self.trajectory_steps_counter]
            self.quadruped_traj_com_locations[self.trajectory_steps_counter] = state[: self.body_position_dim]
            self.quadruped_traj_body_orientations[self.trajectory_steps_counter] = state[self.body_com_dim : self.body_com_dim + 4]
            self.x_transfer_quadruped_com = self.quadruped_traj_com_locations[self.trajectory_steps_counter][0] - self.center_of_mass[0]
            self.y_transfer_quadruped_com = self.quadruped_traj_com_locations[self.trajectory_steps_counter][1] - self.center_of_mass[1]
            self.z_transfer_quadruped_com = self.quadruped_traj_com_locations[self.trajectory_steps_counter][2] - self.center_of_mass[2]
            self.rotate_quadruped_matrix = q_to_R(self.quadruped_traj_body_orientations[self.trajectory_steps_counter])
            self.apply_workspace_transformation()
            self.trajectory_steps_counter += 1
        else:
            self.simulation_is_running = False
            self.trajectory_steps_counter = 0
            self.status = "Simulation finished."

    def run(self):
        pygame.init()
        ensure_fonts()
        self.screen = pygame.display.set_mode((1400, 900), pygame.RESIZABLE)
        pygame.display.set_caption(f"Quadruped Robot API {self.instance + 1}")
        self.clock = pygame.time.Clock()
        self.layout()
        self.apply_workspace_transformation()
        while self.running:
            for event in pygame.event.get():
                self.handle_event(event)
            self.update_simulation()
            self.draw_frame()
            pygame.display.flip()
            self.clock.tick(60)
        pygame.quit()
