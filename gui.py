import sys
import tkinter as tk
import tkinter.messagebox as ms

import numpy as np

from config import (
    AXIS_RANGES,
    BODY_TILT_BOUNDS,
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
    FRICTION_COEFFICIENT_BOUNDS,
    GAIT_PERIODS,
    GRAVITY_BOUNDS,
    MASS_BOUNDS,
    MOVE_CONTACT_PHASES,
    MOVE_TYPES,
    SENSITIVITY_DEGREES,
    SENSITIVITY_VALUES,
    SIMULATION_SPEED_DEGREES,
    SIMULATION_SPEED_VALUES,
    SWING_CLEARANCE_BOUNDS,
    TIME_STEPS,
    TOTAL_TIMES,
    CYCLE_PERIODS,
    default_leg_bounds,
)
from dialogs import ask_parameters, choice, number
from dynamics import INTEGRATION_METHODS, QuadrupedDynamics
from math_utils import L_matrix, R_to_q, ZYX_to_R, q_to_R
from optimization import LEG_LENGTH_MODES, ConstraintSettings, ObjectiveSettings, TrajectoryOptimization, Waypoint
from widgets import GaitButton, MenuButton, MenuLabel


class QuadrupedRobotApi:
    def __init__(self, root, instance):
        self.root = root
        self.root.title(f"Quadruped robot api {instance + 1}")
        self.root.geometry("+0+0")
        self.root.resizable(False, False)
        self.instance = instance
        self.grid_color_theme = 0
        self.grid_color_themes_list = ["blue/\ngreen", "red/\nyellow"]
        self.x_axis_range = 5
        self.y_axis_range = 5
        self.z_axis_range = 5
        self.axis_range_values = AXIS_RANGES
        self.magnify_workspace_constant = 60
        self.sensitivity_values = SENSITIVITY_VALUES
        self.sensitivity_degrees = SENSITIVITY_DEGREES
        self.workspace_sensitivity = self.sensitivity_values[self.sensitivity_degrees.index("normal")]
        self.axis_terrain_enable = "on"
        self.quadruped_robot_enable = "on"
        self.quadruped_points_enable = "on"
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
        self.rotate_quadruped_matrix = np.eye(4)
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
        self.chosen_cycle_tens = 0
        self.chosen_cycle_units = 0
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

        self.create_workspace_menus_options()
        self.switch_coor_system_matrix = np.array([[0, 1, 0, self.workspace_width / 2], [0, 0, -1, self.workspace_height / 2], [1, 0, 0, 0], [0, 0, 0, 1]])
        self.create_workspace_points_links()
        self.reset_workspace()
        self.calculate_draw_new_quadruped_model()
        self.draw_next_workspace_frame()

    def ask_fields(self, title, prompt, fields, validate=None):
        return ask_parameters(self.root, title, prompt, fields, validate)

    def create_workspace_menus_options(self):
        self.workspace_height = 4 / 5 * self.root.winfo_screenheight()
        self.workspace_width = 0.85 * 1 / 2 * self.root.winfo_screenwidth()
        self.workspace = tk.Canvas(self.root, width=self.workspace_width, height=self.workspace_height, bg="yellow")
        self.workspace.grid(row=1, rowspan=2, column=1, sticky=tk.NSEW)
        self.workspace.bind("<Button-3>", lambda event: self.transfer_workspace_start(event))
        self.workspace.bind("<B3-Motion>", lambda event: self.transfer_workspace(event))
        self.workspace.bind("<Double-Button-3>", lambda event: self.reset_workspace(event))
        self.workspace.bind("<Button-1>", lambda event: self.rotate_workspace_start(event))
        self.workspace.bind("<B1-Motion>", lambda event: self.rotate_workspace(event))
        if sys.platform.startswith("win"):
            self.workspace.bind("<MouseWheel>", lambda event: self.scale_workspace(event))
        elif sys.platform.startswith("linux") or sys.platform.startswith("cygwin"):
            self.workspace.bind("<Button-4>", lambda event: self.scale_workspace(event, direction="up"))
            self.workspace.bind("<Button-5>", lambda event: self.scale_workspace(event, direction="down"))
        for point in range(self.total_points_num):
            self.workspace.tag_unbind(f"point{point}", "<Enter>")
            self.workspace.tag_bind(f"point{point}", "<Enter>", self.show_point_coordinates_helper(point))

        borders_width = 50
        workspace_edges_color = "cyan"
        self.workspace_up_edge = tk.Frame(self.root, width=2 * self.workspace_width, height=borders_width, bg=workspace_edges_color)
        self.workspace_left_edge = tk.Frame(self.root, width=2 * borders_width, height=self.workspace_height, bg=workspace_edges_color)
        self.workspace_right_edge = tk.Frame(self.root, width=borders_width, height=self.workspace_height, bg=workspace_edges_color)
        self.workspace_up_edge.grid(row=0, column=0, columnspan=5, sticky=tk.NSEW)
        self.workspace_left_edge.grid(row=1, rowspan=2, column=0, sticky=tk.NSEW)
        self.workspace_right_edge.grid(row=1, rowspan=2, column=2, sticky=tk.NSEW)
        MenuLabel(self.workspace_up_edge, "Quadruped Robot API:", "Calibri 20 bold", "black", workspace_edges_color, 1 / 2 * 2 * (self.workspace_width + borders_width), borders_width / 2)

        left_edge_width = 2 * borders_width
        left_edge_height = self.workspace_height
        left_edge_rows = 16
        left_edge_font = 12
        MenuLabel(self.workspace_left_edge, "Control\nsensitivity:", f"Calibri {left_edge_font} bold", "black", workspace_edges_color, left_edge_width / 2, left_edge_height / (left_edge_rows + 1))
        self.change_control_sensitivity_button = MenuButton(self.workspace_left_edge, self.sensitivity_degrees[1], f"Calibri {left_edge_font} bold", "magenta", workspace_edges_color, left_edge_width / 2, 2 * left_edge_height / (left_edge_rows + 1), self.change_workspace_control_sensitivity).button
        MenuLabel(self.workspace_left_edge, "X axis range:", f"Calibri {left_edge_font} bold", "black", workspace_edges_color, left_edge_width / 2, 3 * left_edge_height / (left_edge_rows + 1))
        self.change_x_axis_range_button = MenuButton(self.workspace_left_edge, f"{self.x_axis_range}", f"Calibri {left_edge_font} bold", "magenta", workspace_edges_color, left_edge_width / 2, 4 * left_edge_height / (left_edge_rows + 1), self.change_x_axis_range).button
        MenuLabel(self.workspace_left_edge, "Y axis range:", f"Calibri {left_edge_font} bold", "black", workspace_edges_color, left_edge_width / 2, 5 * left_edge_height / (left_edge_rows + 1))
        self.change_y_axis_range_button = MenuButton(self.workspace_left_edge, f"{self.y_axis_range}", f"Calibri {left_edge_font} bold", "magenta", workspace_edges_color, left_edge_width / 2, 6 * left_edge_height / (left_edge_rows + 1), self.change_y_axis_range).button
        MenuLabel(self.workspace_left_edge, "Z axis range:", f"Calibri {left_edge_font} bold", "black", workspace_edges_color, left_edge_width / 2, 7 * left_edge_height / (left_edge_rows + 1))
        self.change_z_axis_range_button = MenuButton(self.workspace_left_edge, f"{self.z_axis_range}", f"Calibri {left_edge_font} bold", "magenta", workspace_edges_color, left_edge_width / 2, 8 * left_edge_height / (left_edge_rows + 1), self.change_z_axis_range).button
        MenuLabel(self.workspace_left_edge, "Axis/\nTerrain:", f"Calibri {left_edge_font} bold", "black", workspace_edges_color, left_edge_width / 2, 9 * left_edge_height / (left_edge_rows + 1))
        self.show_axis_terrain_button = MenuButton(self.workspace_left_edge, self.axis_terrain_enable, f"Calibri {left_edge_font} bold", "magenta", workspace_edges_color, left_edge_width / 2, 10 * left_edge_height / (left_edge_rows + 1), self.show_axis_terrain).button
        MenuLabel(self.workspace_left_edge, "Quadruped\nrobot:", f"Calibri {left_edge_font} bold", "black", workspace_edges_color, left_edge_width / 2, 11 * left_edge_height / (left_edge_rows + 1))
        self.show_quadruped_robot_button = MenuButton(self.workspace_left_edge, self.quadruped_robot_enable, f"Calibri {left_edge_font} bold", "magenta", workspace_edges_color, left_edge_width / 2, 12 * left_edge_height / (left_edge_rows + 1), self.show_quadruped_robot).button
        MenuLabel(self.workspace_left_edge, "Quadruped\npoints:", f"Calibri {left_edge_font} bold", "black", workspace_edges_color, left_edge_width / 2, 13 * left_edge_height / (left_edge_rows + 1))
        self.show_quadruped_points_button = MenuButton(self.workspace_left_edge, self.quadruped_points_enable, f"Calibri {left_edge_font} bold", "magenta", workspace_edges_color, left_edge_width / 2, 14 * left_edge_height / (left_edge_rows + 1), self.show_quadruped_points).button
        MenuLabel(self.workspace_left_edge, "Simulation\nspeed:", f"Calibri {left_edge_font} bold", "black", workspace_edges_color, left_edge_width / 2, 15 * left_edge_height / (left_edge_rows + 1))
        self.change_simulation_speed_button = MenuButton(self.workspace_left_edge, "normal", f"Calibri {left_edge_font} bold", "magenta", workspace_edges_color, left_edge_width / 2, 16 * left_edge_height / (left_edge_rows + 1), self.change_simulation_speed).button

        menus_background_width = self.workspace_width / 2
        menus_background_height = self.workspace_height - 5 * borders_width
        self.menu1_width = menus_background_width
        self.menu1_height = menus_background_height
        self.menu1_rows = 10
        self.menu2_width = menus_background_width
        self.menu2_height = menus_background_height
        self.menu2_rows = 18
        self.menu3_width = 2 * menus_background_width
        self.menu3_height = self.workspace_height - menus_background_height
        self.menu3_rows = 7
        menu_font = 12
        menu_bg_color = "black"
        self.menu1 = tk.Frame(self.root, width=self.menu1_width, height=self.menu1_height, bg=menu_bg_color, highlightbackground="red", highlightcolor="red", highlightthickness=5)
        self.menu1.grid(row=1, column=3, sticky=tk.NSEW)
        self.menu2 = tk.Frame(self.root, width=self.menu2_width, height=self.menu2_height, bg=menu_bg_color, highlightbackground="red", highlightcolor="red", highlightthickness=5)
        self.menu2.grid(row=1, column=4, sticky=tk.NSEW)
        self.menu3 = tk.Frame(self.root, width=self.menu3_width, height=self.menu3_height, bg=menu_bg_color, highlightbackground="red", highlightcolor="red", highlightthickness=5)
        self.menu3.grid(row=2, column=3, columnspan=2, sticky=tk.NSEW)

        MenuLabel(self.menu1, "Quadruped robot model:", f"Arial {menu_font} bold underline", "gold", menu_bg_color, self.menu1_width / 2, self.menu1_height / (self.menu1_rows + 1))
        MenuLabel(self.menu1, "Mass m\n(kg):", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu1_width / 5, 2.3 * self.menu1_height / (self.menu1_rows + 1))
        self.change_mass_button = MenuButton(self.menu1, "m", f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu1_width / 5, 2.3 * self.menu1_height / (self.menu1_rows + 1), self.change_quadruped_mass).button
        MenuLabel(self.menu1, "Gravity g\n(m/s^2):", f"Arial {menu_font} bold", "lime", menu_bg_color, 3 * self.menu1_width / 5, 2.3 * self.menu1_height / (self.menu1_rows + 1))
        self.change_gravity_button = MenuButton(self.menu1, "g", f"Calibri {menu_font} bold", "white", menu_bg_color, 4 * self.menu1_width / 5, 2.3 * self.menu1_height / (self.menu1_rows + 1), self.change_quadruped_gravity).button
        MenuLabel(self.menu1, "Inertia\ntensor I\n(kg*m^2):", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu1_width / 5, 4.0 * self.menu1_height / (self.menu1_rows + 1))
        inertia_buttons = [
            ("Ixx", 2 / 5, 3.5, self.change_quadruped_Ixx_inertia),
            ("Iyy", 3 / 5, 3.5, self.change_quadruped_Iyy_inertia),
            ("Izz", 4 / 5, 3.5, self.change_quadruped_Izz_inertia),
            ("Ixy", 2 / 5, 4.5, self.change_quadruped_Ixy_inertia),
            ("Ixz", 3 / 5, 4.5, self.change_quadruped_Ixz_inertia),
            ("Iyz", 4 / 5, 4.5, self.change_quadruped_Iyz_inertia),
        ]
        for text, x_ratio, ordinate, command in inertia_buttons:
            button = MenuButton(self.menu1, text, f"Calibri {menu_font} bold", "white", menu_bg_color, x_ratio * self.menu1_width, ordinate * self.menu1_height / (self.menu1_rows + 1), command).button
            setattr(self, f"change_{text.lower()}_button", button)
        MenuLabel(self.menu1, "Body\ndetails:", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu1_width / 4, 6.0 * self.menu1_height / (self.menu1_rows + 1))
        self.change_body_length_x_button = MenuButton(self.menu1, "length x", f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu1_width / 4, 5.5 * self.menu1_height / (self.menu1_rows + 1), self.change_body_length_x).button
        self.change_body_length_y_button = MenuButton(self.menu1, "length y", f"Calibri {menu_font} bold", "white", menu_bg_color, 3 * self.menu1_width / 4, 5.5 * self.menu1_height / (self.menu1_rows + 1), self.change_body_length_y).button
        self.change_body_length_z_button = MenuButton(self.menu1, "length z", f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu1_width / 4, 6.5 * self.menu1_height / (self.menu1_rows + 1), self.change_body_length_z).button
        self.adjust_inertia_button = MenuButton(self.menu1, "adjust I", f"Calibri {menu_font} bold", "white", menu_bg_color, 3 * self.menu1_width / 4, 6.5 * self.menu1_height / (self.menu1_rows + 1), self.adjust_quadruped_inertia).button
        MenuLabel(self.menu1, "Feet /\nLegs\ndetails:", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu1_width / 4, 8.3 * self.menu1_height / (self.menu1_rows + 1))
        self.change_left_fore_foot_button = MenuButton(self.menu1, "LF pos", f"Calibri {menu_font} bold", "white", menu_bg_color, 3 * self.menu1_width / 4, 7.5 * self.menu1_height / (self.menu1_rows + 1), self.change_left_fore_foot_position).button
        self.change_feet_height_button = MenuButton(self.menu1, "height", f"Calibri {menu_font} bold", "white", menu_bg_color, 3 * self.menu1_width / 4, 8.3 * self.menu1_height / (self.menu1_rows + 1), self.change_feet_height).button
        self.change_left_hind_foot_dist_button = MenuButton(self.menu1, "LF -> LH", f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu1_width / 4, 7.8 * self.menu1_height / (self.menu1_rows + 1), self.change_dist_from_left_hind_foot).button
        self.change_right_fore_foot_dist_button = MenuButton(self.menu1, "LF -> RF", f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu1_width / 4, 8.8 * self.menu1_height / (self.menu1_rows + 1), self.change_dist_from_right_fore_foot).button
        self.feet_legs_bounds_button = MenuButton(self.menu1, "bounds", f"Calibri {menu_font} bold", "white", menu_bg_color, 3 * self.menu1_width / 4, 9.1 * self.menu1_height / (self.menu1_rows + 1), self.change_feet_legs_bounds).button
        MenuLabel(self.menu1, "Model:", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu1_width / 4, 10 * self.menu1_height / (self.menu1_rows + 1))
        self.show_model_button = MenuButton(self.menu1, "show", f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu1_width / 4, 10 * self.menu1_height / (self.menu1_rows + 1), self.show_current_quadruped_robot_model).button
        self.default_model_button = MenuButton(self.menu1, "default", f"Calibri {menu_font} bold", "white", menu_bg_color, 3 * self.menu1_width / 4, 10 * self.menu1_height / (self.menu1_rows + 1), self.get_default_quadruped_robot_model).button

        menu2_y = lambda ordinate: ordinate * self.menu2_height / (self.menu2_rows + 1)
        MenuLabel(self.menu2, "Optimization / Simulation options:", f"Arial {menu_font} bold underline", "gold", menu_bg_color, self.menu2_width / 2, menu2_y(1))
        MenuLabel(self.menu2, "Total time (sec):", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu2_width / 3, menu2_y(2))
        self.change_total_time_button = MenuButton(self.menu2, self.total_time, f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu2_width / 3, menu2_y(2), self.change_simulation_total_time).button
        MenuLabel(self.menu2, "Cycles\nT (sec):", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu2_width / 5, menu2_y(3))
        self.change_cycles_period_button = MenuButton(self.menu2, self.cycles_period, f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu2_width / 5, menu2_y(3), self.change_simulation_cycles_period).button
        MenuLabel(self.menu2, "Cycles\nnumber:", f"Arial {menu_font} bold", "lime", menu_bg_color, 3 * self.menu2_width / 5, menu2_y(3))
        self.cycles_number_indicator = MenuLabel(self.menu2, self.cycles_number, f"Calibri {menu_font} bold", "yellow", menu_bg_color, 4 * self.menu2_width / 5, menu2_y(3)).label
        MenuLabel(self.menu2, "Gaits\nT (sec):", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu2_width / 5, menu2_y(4.4))
        self.change_gaits_period_button = MenuButton(self.menu2, self.gaits_period, f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu2_width / 5, menu2_y(4.4), self.change_simulation_gaits_period).button
        MenuLabel(self.menu2, "Gaits\nnumber:", f"Arial {menu_font} bold", "lime", menu_bg_color, 3 * self.menu2_width / 5, menu2_y(4.4))
        self.gaits_number_indicator = MenuLabel(self.menu2, self.gaits_number, f"Calibri {menu_font} bold", "yellow", menu_bg_color, 4 * self.menu2_width / 5, menu2_y(4.4)).label
        MenuLabel(self.menu2, "----------", f"Arial {menu_font} bold", "brown", menu_bg_color, self.menu2_width / 2, menu2_y(5.2))
        MenuLabel(self.menu2, "dt (sec):", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu2_width / 3, menu2_y(6))
        self.change_dt_button = MenuButton(self.menu2, self.dt, f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu2_width / 3, menu2_y(6), self.change_simulation_dt).button
        MenuLabel(self.menu2, "Integrator:", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu2_width / 3, menu2_y(7))
        self.change_integration_method_button = MenuButton(self.menu2, self.integration_method, f"Calibri {menu_font - 2} bold", "white", menu_bg_color, 2 * self.menu2_width / 3, menu2_y(7), self.change_integration_method).button
        MenuLabel(self.menu2, "Friction μ:", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu2_width / 3, menu2_y(8))
        self.change_friction_coefficient_button = MenuButton(self.menu2, f"{self.friction_coefficient:.2f}", f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu2_width / 3, menu2_y(8), self.change_friction_coefficient).button
        MenuLabel(self.menu2, "Initial\nstate:", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu2_width / 5, menu2_y(9.3))
        self.change_initial_com_pos_button = MenuButton(self.menu2, "position", f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu2_width / 4, menu2_y(8.9), self.change_quadruped_initial_position).button
        self.change_initial_body_orient_button = MenuButton(self.menu2, "orientation", f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu2_width / 4, menu2_y(9.7), self.change_quadruped_initial_orientation).button
        self.show_initial_state_button = MenuButton(self.menu2, "show", f"Calibri {menu_font} bold", "white", menu_bg_color, 3 * self.menu2_width / 4, menu2_y(9.3), self.visualize_quadruped_initial_state).button
        MenuLabel(self.menu2, "Final\nstate:", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu2_width / 5, menu2_y(10.6))
        self.change_final_com_pos_button = MenuButton(self.menu2, "position", f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu2_width / 4, menu2_y(10.2), self.change_quadruped_final_position).button
        self.change_final_body_orient_button = MenuButton(self.menu2, "orientation", f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu2_width / 4, menu2_y(11.0), self.change_quadruped_final_orientation).button
        self.show_final_state_button = MenuButton(self.menu2, "show", f"Calibri {menu_font} bold", "white", menu_bg_color, 3 * self.menu2_width / 4, menu2_y(10.6), self.visualize_quadruped_final_state).button
        MenuLabel(self.menu2, "----------", f"Arial {menu_font} bold", "brown", menu_bg_color, self.menu2_width / 2, menu2_y(11.6))
        MenuLabel(self.menu2, "Leg length:", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu2_width / 3, menu2_y(12.4))
        self.change_leg_length_mode_button = MenuButton(self.menu2, self.leg_length_mode, f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu2_width / 3, menu2_y(12.4), self.change_leg_length_mode).button
        MenuLabel(self.menu2, "Max tilt:", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu2_width / 3, menu2_y(13.4))
        self.change_max_body_tilt_button = MenuButton(self.menu2, self.tilt_label(), f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu2_width / 3, menu2_y(13.4), self.change_max_body_tilt).button
        MenuLabel(self.menu2, "Swing clear.:", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu2_width / 3, menu2_y(14.4))
        self.change_swing_clearance_button = MenuButton(self.menu2, self.clearance_label(), f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu2_width / 3, menu2_y(14.4), self.change_swing_clearance).button
        MenuLabel(self.menu2, "Objective:", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu2_width / 3, menu2_y(15.2))
        self.change_objective_button = MenuButton(self.menu2, "weights", f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu2_width / 3, menu2_y(15.2), self.change_objective_weights).button
        MenuLabel(self.menu2, "Waypoints:", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu2_width / 3, menu2_y(16.0))
        self.manage_waypoints_button = MenuButton(self.menu2, "0", f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu2_width / 3, menu2_y(16.0), self.manage_waypoints).button
        MenuLabel(self.menu2, "Optimization /\nSimulation:", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu2_width / 5, menu2_y(16.9))
        self.run_optimization_simulation_button = MenuButton(self.menu2, "START", f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu2_width / 4, menu2_y(16.9), self.run_optimization_simulation).button
        self.show_quadruped_trajectory_button = MenuButton(self.menu2, "show", f"Calibri {menu_font} bold", "white", menu_bg_color, 3 * self.menu2_width / 4, menu2_y(16.9), self.show_quadruped_trajectory).button

        MenuLabel(self.menu3, "Gaits Sequence / Scheduling for the feet of the quadruped robot:", f"Arial {menu_font} bold underline", "gold", menu_bg_color, self.menu3_width / 2, 0.5 * self.menu3_height / (self.menu3_rows + 1))
        for index, text in enumerate(["Left Fore (LF):", "Left Hind (LH):", "Right Fore (RF):", "Right Hind (RH):"]):
            MenuLabel(self.menu3, text, f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu3_width / 8, (1.5 + index) * self.menu3_height / (self.menu3_rows + 1))
        self.gaits_sequence_background_width = 0.95 * 3 / 4 * self.menu3_width
        self.gaits_sequence_background_height = 4 * self.menu3_height / (self.menu3_rows + 1)
        self.gaits_sequence_background = tk.Canvas(self.menu3, width=self.gaits_sequence_background_width, height=self.gaits_sequence_background_height, bg="black", bd=2, relief="solid")
        self.gaits_sequence_background.place(x=1 / 4 * self.menu3_width, y=1.0 * self.menu3_height / (self.menu3_rows + 1))
        self.current_total_time_label = MenuLabel(self.menu3, f"Total time (sec): {self.current_total_time}", f"Arial {menu_font - 3} bold", "pink", menu_bg_color, self.menu3_width / 8, 5.8 * self.menu3_height / (self.menu3_rows + 1)).label
        self.current_cycles_period_label = MenuLabel(self.menu3, f"Cycles period (sec): {self.current_cycles_period}", f"Arial {menu_font - 3} bold", "pink", menu_bg_color, self.menu3_width / 8, 6.5 * self.menu3_height / (self.menu3_rows + 1)).label
        self.current_gaits_period_label = MenuLabel(self.menu3, f"Gaits period (sec): {self.current_gaits_period}", f"Arial {menu_font - 3} bold", "pink", menu_bg_color, self.menu3_width / 8, 7.2 * self.menu3_height / (self.menu3_rows + 1)).label
        MenuLabel(self.menu3, "Cycle number:", f"Arial {menu_font} bold", "lime", menu_bg_color, 1.15 / 3 * self.menu3_width, 6 * self.menu3_height / (self.menu3_rows + 1))
        self.change_chosen_cycle_tens_button = MenuButton(self.menu3, self.chosen_cycle_tens, f"Calibri {menu_font} bold", "white", menu_bg_color, (1.15 / 3 * self.menu3_width + 73), 6 * self.menu3_height / (self.menu3_rows + 1), self.change_chosen_cycle_tens).button
        self.change_chosen_cycle_units_button = MenuButton(self.menu3, self.chosen_cycle_units, f"Calibri {menu_font} bold", "white", menu_bg_color, (1.15 / 3 * self.menu3_width + 87), 6 * self.menu3_height / (self.menu3_rows + 1), self.change_chosen_cycle_units).button
        MenuLabel(self.menu3, "Move type:", f"Arial {menu_font} bold", "lime", menu_bg_color, 1.15 / 3 * self.menu3_width, 7 * self.menu3_height / (self.menu3_rows + 1))
        self.change_chosen_move_type_button = MenuButton(self.menu3, self.chosen_move_type, f"Calibri {menu_font} bold", "white", menu_bg_color, 1.15 / 3 * self.menu3_width + 80, 7 * self.menu3_height / (self.menu3_rows + 1), self.change_chosen_move_type).button
        self.apply_move_to_cycle_button = MenuButton(self.menu3, "apply to cycle", f"Calibri {menu_font} bold", "white", menu_bg_color, 1.15 / 3 * self.menu3_width + 180, 6 * self.menu3_height / (self.menu3_rows + 1), self.apply_move_type_to_cycle).button
        self.apply_move_to_all_cycles_button = MenuButton(self.menu3, "apply to all", f"Calibri {menu_font} bold", "white", menu_bg_color, 1.15 / 3 * self.menu3_width + 180, 7 * self.menu3_height / (self.menu3_rows + 1), self.apply_move_type_to_all_cycles).button
        self.make_new_grid_button = MenuButton(self.menu3, "new\ngrid", f"Calibri {menu_font} bold", "white", menu_bg_color, 9 / 10 * self.menu3_width, 6.5 * self.menu3_height / (self.menu3_rows + 1), self.make_gaits_sequence_grid).button
        self.make_gaits_sequence_grid()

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
        self.axis_terrain_points = np.concatenate((self.axis_terrain_points, np.ones((self.axis_terrain_points_num, 1))), axis=1)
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
        self.quadruped_robot_points = np.concatenate((self.quadruped_robot_points, np.ones((self.quadruped_robot_points_num, 1))), axis=1)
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

    def apply_workspace_transformation(self, event=None):
        self.workspace_transfer_matrix = np.array([[1, 0, 0, 0], [0, 1, 0, self.y_cor_workspace_center], [0, 0, 1, self.z_cor_workspace_center], [0, 0, 0, 1]])
        scale = self.magnify_workspace_constant * self.scale_parameter
        self.workspace_scale_matrix = np.array([[scale, 0, 0, 0], [0, scale, 0, 0], [0, 0, scale, 0], [0, 0, 0, 1]])
        ry = np.deg2rad(self.rot_y_workspace)
        rz = np.deg2rad(self.rot_z_workspace)
        self.workspace_y_rot_matrix = np.array([[np.cos(ry), 0, np.sin(ry), 0], [0, 1, 0, 0], [-np.sin(ry), 0, np.cos(ry), 0], [0, 0, 0, 1]])
        self.workspace_z_rot_matrix = np.array([[np.cos(rz), -np.sin(rz), 0, 0], [np.sin(rz), np.cos(rz), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        self.workspace_rotation_matrix = self.workspace_y_rot_matrix @ self.workspace_z_rot_matrix
        self.workspace_transformation_matrix = self.workspace_transfer_matrix @ self.workspace_rotation_matrix @ self.workspace_scale_matrix
        self.apply_quadruped_robot_transformation()
        self.workspace_points = np.concatenate((self.axis_terrain_points, self.transformed_quadruped_robot_points), axis=0)
        self.canvas_moved_points = (self.switch_coor_system_matrix @ self.workspace_transformation_matrix @ np.concatenate((self.axis_terrain_points, self.transformed_quadruped_robot_points), axis=0).T).T

    def apply_quadruped_robot_transformation(self, event=None):
        transfer_quadruped_matrix = np.array([[1, 0, 0, self.x_transfer_quadruped_com], [0, 1, 0, self.y_transfer_quadruped_com], [0, 0, 1, self.z_transfer_quadruped_com], [0, 0, 0, 1]])
        rotate_quadruped_matrix = np.concatenate((self.rotate_quadruped_matrix, np.array([[0, 0, 0]]).T), axis=1)
        rotate_quadruped_matrix = np.concatenate((rotate_quadruped_matrix, np.array([[0, 0, 0, 1]])), axis=0)
        reset_transfer_inv = np.array([[1, 0, 0, self.center_of_mass[0]], [0, 1, 0, self.center_of_mass[1]], [0, 0, 1, self.center_of_mass[2]], [0, 0, 0, 1]])
        reset_transfer_matrix = np.array([[1, 0, 0, -self.center_of_mass[0]], [0, 1, 0, -self.center_of_mass[1]], [0, 0, 1, -self.center_of_mass[2]], [0, 0, 0, 1]])
        self.transformed_quadruped_robot_points = (transfer_quadruped_matrix @ reset_transfer_inv @ rotate_quadruped_matrix @ reset_transfer_matrix @ self.quadruped_robot_points.T).T
        if self.simulation_is_running and self.trajectory_steps_counter < self.K:
            for foot in range(self.feet_number):
                for j in range(3):
                    self.transformed_quadruped_robot_points[foot][j] = self.quadruped_traj_feet_positions[self.trajectory_steps_counter][3 * foot + j]

    def reset_workspace(self, event=None):
        self.scale_parameter = 1
        self.y_cor_workspace_center = 0
        self.z_cor_workspace_center = 0
        self.rot_y_workspace = 0
        self.rot_z_workspace = 0
        self.x_transfer_quadruped_com = 0
        self.y_transfer_quadruped_com = 0
        self.z_transfer_quadruped_com = 0
        self.rotate_quadruped_matrix = ZYX_to_R(0, 0, 0)
        self.apply_workspace_transformation()

    def transfer_workspace_start(self, event):
        self.last_transfer_y = event.x
        self.last_transfer_z = event.y

    def transfer_workspace(self, event):
        self.y_cor_workspace_center += 2 * self.workspace_sensitivity * (event.x - self.last_transfer_y)
        self.z_cor_workspace_center -= 2 * self.workspace_sensitivity * (event.y - self.last_transfer_z)
        self.last_transfer_y = event.x
        self.last_transfer_z = event.y
        self.apply_workspace_transformation()

    def scale_workspace(self, event, direction=None):
        if direction:
            if direction == "down" and self.scale_parameter >= 0.2:
                self.scale_parameter -= self.workspace_sensitivity / 5.0
            elif direction == "up" and self.scale_parameter <= 15.0:
                self.scale_parameter += self.workspace_sensitivity / 5.0
        else:
            if event.delta < 0.0 and self.scale_parameter >= 0.2:
                self.scale_parameter -= self.workspace_sensitivity / 5.0
            elif event.delta > 0.0 and self.scale_parameter <= 15.0:
                self.scale_parameter += self.workspace_sensitivity / 5.0
        self.apply_workspace_transformation()

    def rotate_workspace_start(self, event):
        self.last_rotation_y = event.y
        self.last_rotation_z = event.x

    def rotate_workspace(self, event):
        self.rot_y_workspace += self.workspace_sensitivity / 2 * (event.y - self.last_rotation_y)
        self.rot_z_workspace += self.workspace_sensitivity / 2 * (event.x - self.last_rotation_z)
        self.last_rotation_y = event.y
        self.last_rotation_z = event.x
        self.apply_workspace_transformation()

    def draw_next_workspace_frame(self):
        self.workspace.delete("all")
        self.points_to_draw = []
        self.links_to_draw = []
        self.canvas_moved_points = np.array(self.canvas_moved_points).tolist()
        if self.axis_terrain_enable == "on":
            self.points_to_draw = self.canvas_moved_points[: self.axis_terrain_points_num] + self.quadruped_robot_points_num * [None]
            self.links_to_draw = self.points_links[: self.axis_terrain_points_num] + self.quadruped_robot_points_num * [None]
        if self.quadruped_robot_enable == "on":
            if self.quadruped_points_enable == "on":
                self.points_to_draw = self.axis_terrain_points_num * [None] + self.canvas_moved_points[self.axis_terrain_points_num :]
            self.links_to_draw = self.axis_terrain_points_num * [None] + self.points_links[self.axis_terrain_points_num :]
        if self.axis_terrain_enable == "on" and self.quadruped_robot_enable == "on":
            if self.quadruped_points_enable == "on":
                self.points_to_draw = self.canvas_moved_points
            else:
                self.points_to_draw = self.canvas_moved_points[: self.axis_terrain_points_num]
            self.links_to_draw = self.points_links
        if self.axis_terrain_enable == "on":
            first_point = 4
            self.workspace.create_polygon(
                [
                    self.canvas_moved_points[first_point][0], self.canvas_moved_points[first_point][1],
                    self.canvas_moved_points[first_point + 1][0], self.canvas_moved_points[first_point + 1][1],
                    self.canvas_moved_points[first_point + 2][0], self.canvas_moved_points[first_point + 2][1],
                    self.canvas_moved_points[first_point + 3][0], self.canvas_moved_points[first_point + 3][1],
                ],
                width=1, fill="gray", activefill="gray",
            )
        for point in range(len(self.links_to_draw)):
            if self.links_to_draw[point] is not None:
                for link in self.points_links[point]:
                    if link < self.axis_terrain_points_num:
                        link_color = "brown"
                    elif link < self.axis_terrain_points_num + 2 * self.feet_number:
                        link_color = "red"
                    else:
                        link_color = "blue"
                    if point == self.axis_terrain_points_num + 3 * self.feet_number and link == self.axis_terrain_points_num + 3 * self.feet_number + 2:
                        link_color = "magenta"
                    self.workspace.create_line(self.canvas_moved_points[point][0], self.canvas_moved_points[point][1], self.canvas_moved_points[link][0], self.canvas_moved_points[link][1], width=5, fill=link_color, activefill="white")
        for point in range(len(self.points_to_draw)):
            if self.points_to_draw[point] is not None:
                self.workspace.create_line(self.canvas_moved_points[point][0], self.canvas_moved_points[point][1], self.canvas_moved_points[point][0], self.canvas_moved_points[point][1], width=10, fill="black", capstyle="round", activefill="white", tags=f"point{point}")
        if self.quadruped_robot_enable == "on":
            self.workspace.create_line(self.canvas_moved_points[-1][0], self.canvas_moved_points[-1][1], self.canvas_moved_points[-1][0], self.canvas_moved_points[-1][1], width=12, fill="green", capstyle="round", activefill="white", tags=f"point{self.total_points_num - 1}")
        if self.axis_terrain_enable == "on":
            self.workspace.create_text(self.canvas_moved_points[1][0] - 15, self.canvas_moved_points[1][1], text="x", font="Calibri 15 bold", fill="black")
            self.workspace.create_text(self.canvas_moved_points[2][0] + 15, self.canvas_moved_points[2][1], text="y", font="Calibri 15 bold", fill="black")
            self.workspace.create_text(self.canvas_moved_points[3][0] + 15, self.canvas_moved_points[3][1], text="z", font="Calibri 15 bold", fill="black")
        self.workspace.after(10, self.draw_next_workspace_frame)

    def show_point_coordinates_helper(self, point):
        return lambda event: self.show_point_coordinates(point, event)

    def show_point_coordinates(self, point, event=None):
        self.pointing_to_point = f"({self.workspace_points[point][0]:.2f}, {self.workspace_points[point][1]:.2f}, {self.workspace_points[point][2]:.2f})"
        self.workspace.create_text(self.workspace_width / 2, self.workspace_height - 20, text=f"Pointing to: {self.pointing_to_point}", font="Calibri 12 bold", fill="black")

    def change_workspace_control_sensitivity(self, event=None):
        values = self.ask_fields(
            "Workspace control sensitivity",
            "Choose the workspace control sensitivity:",
            [choice("sensitivity", "Control sensitivity", self.sensitivity_degrees, self.sensitivity_degrees[self.sensitivity_values.index(self.workspace_sensitivity)])],
        )
        if values is None:
            return
        self.workspace_sensitivity = self.sensitivity_values[self.sensitivity_degrees.index(values["sensitivity"])]
        self.change_control_sensitivity_button.configure(text=values["sensitivity"])

    def _change_axis_range(self, axis):
        current = getattr(self, f"{axis}_axis_range")
        values = self.ask_fields(
            f"Change {axis.upper()} axis range",
            f"Choose the {axis.upper()} axis range:",
            [choice("axis_range", f"{axis.upper()} axis range", self.axis_range_values, current)],
        )
        if values is None:
            return
        setattr(self, f"{axis}_axis_range", values["axis_range"])
        getattr(self, f"change_{axis}_axis_range_button").configure(text=values["axis_range"])
        self.create_workspace_points_links()
        self.apply_workspace_transformation()

    def change_x_axis_range(self, event=None):
        self._change_axis_range("x")

    def change_y_axis_range(self, event=None):
        self._change_axis_range("y")

    def change_z_axis_range(self, event=None):
        self._change_axis_range("z")

    def _change_display_state(self, attribute, button, title):
        values = self.ask_fields(title, "Choose the display state:", [choice("state", "State", ["on", "off"], getattr(self, attribute))])
        if values is None:
            return
        setattr(self, attribute, values["state"])
        button.configure(text=values["state"])

    def show_axis_terrain(self, event=None):
        self._change_display_state("axis_terrain_enable", self.show_axis_terrain_button, "Axis and terrain")

    def show_quadruped_robot(self, event=None):
        self._change_display_state("quadruped_robot_enable", self.show_quadruped_robot_button, "Quadruped robot")

    def show_quadruped_points(self, event=None):
        self._change_display_state("quadruped_points_enable", self.show_quadruped_points_button, "Quadruped points")

    def change_simulation_speed(self, event=None):
        current = self.simulation_speed_degrees[self.simulation_speed_values.index(self.simulation_speed)]
        values = self.ask_fields("Simulation speed", "Choose the simulation speed:", [choice("speed", "Simulation speed", self.simulation_speed_degrees, current)])
        if values is None:
            return
        self.simulation_speed = self.simulation_speed_values[self.simulation_speed_degrees.index(values["speed"])]
        self.change_simulation_speed_button.configure(text=values["speed"])

    def tilt_label(self):
        if self.max_body_tilt is None or self.max_body_tilt >= BODY_TILT_BOUNDS[1]:
            return "off"
        return f"{self.max_body_tilt:.0f}°"

    def clearance_label(self):
        if self.swing_clearance <= 0.0:
            return "off"
        return f"{self.swing_clearance:.2f}"

    def change_integration_method(self, event=None):
        values = self.ask_fields("Integrator", "Choose the integration method:", [choice("method", "Integration method", self.integration_methods, self.integration_method)])
        if values is None:
            return
        self.integration_method = values["method"]
        self.change_integration_method_button.configure(text=self.integration_method)

    def _change_optimization_constraints(self, event=None):
        initial_tilt = BODY_TILT_BOUNDS[1] if self.max_body_tilt is None else self.max_body_tilt
        values = self.ask_fields(
            "Optimization constraints",
            "Set all constraint parameters at once:",
            [
                number("mu", "Friction coefficient μ", self.friction_coefficient, FRICTION_COEFFICIENT_BOUNDS[0], FRICTION_COEFFICIENT_BOUNDS[1]),
                number("max_tilt", "Maximum body tilt (degrees; 90 = off)", initial_tilt, BODY_TILT_BOUNDS[0], BODY_TILT_BOUNDS[1]),
                number("clearance", "Swing clearance (m; 0 = off)", self.swing_clearance, SWING_CLEARANCE_BOUNDS[0], SWING_CLEARANCE_BOUNDS[1]),
            ],
        )
        if values is None:
            return
        self.friction_coefficient = values["mu"]
        self.max_body_tilt = None if values["max_tilt"] >= BODY_TILT_BOUNDS[1] else values["max_tilt"]
        self.swing_clearance = values["clearance"]
        self.change_friction_coefficient_button.configure(text=f"{self.friction_coefficient:.2f}")
        self.change_max_body_tilt_button.configure(text=self.tilt_label())
        self.change_swing_clearance_button.configure(text=self.clearance_label())

    def change_friction_coefficient(self, event=None):
        self._change_optimization_constraints()

    def change_leg_length_mode(self, event=None):
        values = self.ask_fields("Leg length constraint", "Choose the leg length constraint mode:", [choice("mode", "Leg length mode", self.leg_length_modes, self.leg_length_mode)])
        if values is None:
            return
        self.leg_length_mode = values["mode"]
        self.change_leg_length_mode_button.configure(text=self.leg_length_mode)

    def change_max_body_tilt(self, event=None):
        self._change_optimization_constraints()

    def change_swing_clearance(self, event=None):
        self._change_optimization_constraints()

    def change_objective_weights(self, event=None):
        values = self.ask_fields(
            "Objective weights",
            "Set objective weights (0 disables a term):",
            [
                number("control_effort", "Control effort weight", self.objective_control_effort, 0.0, None),
                number("control_rate", "Control rate smoothness weight", self.objective_control_rate, 0.0, None),
                number("body_motion", "Body motion smoothness weight", self.objective_body_motion, 0.0, None),
                number("nominal_height", "Nominal COM height weight", self.objective_nominal_height, 0.0, None),
                number("foot_clearance", "Swing foot clearance soft weight", self.objective_foot_clearance, 0.0, None),
                number("upright", "Upright (roll/pitch) weight", self.objective_upright, 0.0, None),
                number("waypoint", "Soft waypoint weight scale", self.objective_waypoint, 0.0, None),
            ],
        )
        if values is None:
            return
        self.objective_control_effort = values["control_effort"]
        self.objective_control_rate = values["control_rate"]
        self.objective_body_motion = values["body_motion"]
        self.objective_nominal_height = values["nominal_height"]
        self.objective_foot_clearance = values["foot_clearance"]
        self.objective_upright = values["upright"]
        self.objective_waypoint = values["waypoint"]

    def _change_physical_parameters(self, event=None):
        values = self.ask_fields(
            "Quadruped physical parameters",
            "Set the mass and gravity at once:",
            [
                number("mass", "Mass m (kg)", self.mass, self.mass_bounds[0], self.mass_bounds[1]),
                number("gravity", "Gravity g (m/s^2)", self.g, self.gravity_bounds[0], self.gravity_bounds[1]),
            ],
        )
        if values is None:
            return
        self.mass = values["mass"]
        self.g = values["gravity"]

    def change_quadruped_mass(self, event=None):
        self._change_physical_parameters()

    def change_quadruped_gravity(self, event=None):
        self._change_physical_parameters()

    def _change_inertia_parameters(self, event=None):
        values = self.ask_fields(
            "Inertia tensor",
            "Set all inertia tensor components at once:",
            [
                number("Ixx", "Ixx (kg*m^2)", self.I[0][0], 0.0, None),
                number("Iyy", "Iyy (kg*m^2)", self.I[1][1], 0.0, None),
                number("Izz", "Izz (kg*m^2)", self.I[2][2], 0.0, None),
                number("Ixy", "Ixy = Iyx (kg*m^2)", self.I[0][1]),
                number("Ixz", "Ixz = Izx (kg*m^2)", self.I[0][2]),
                number("Iyz", "Iyz = Izy (kg*m^2)", self.I[1][2]),
            ],
        )
        if values is None:
            return
        self.I = np.array([
            [values["Ixx"], values["Ixy"], values["Ixz"]],
            [values["Ixy"], values["Iyy"], values["Iyz"]],
            [values["Ixz"], values["Iyz"], values["Izz"]],
        ], dtype=float)

    def change_quadruped_Ixx_inertia(self, event=None):
        self._change_inertia_parameters()

    def change_quadruped_Iyy_inertia(self, event=None):
        self._change_inertia_parameters()

    def change_quadruped_Izz_inertia(self, event=None):
        self._change_inertia_parameters()

    def change_quadruped_Ixy_inertia(self, event=None):
        self._change_inertia_parameters()

    def change_quadruped_Ixz_inertia(self, event=None):
        self._change_inertia_parameters()

    def change_quadruped_Iyz_inertia(self, event=None):
        self._change_inertia_parameters()

    def _change_body_geometry(self, event=None):
        values = self.ask_fields(
            "Body dimensions",
            "Set all body dimensions at once:",
            [
                number("length_x", "Body length x (m)", self.body_length_x, self.feet_x_dist, None),
                number("length_y", "Body length y (m)", self.body_length_y, self.feet_y_dist, None),
                number("length_z", "Body length z (m)", self.body_length_z, 0.0, None),
            ],
        )
        if values is None:
            return
        self.body_length_x = values["length_x"]
        self.body_length_y = values["length_y"]
        self.body_length_z = values["length_z"]
        self.calculate_draw_new_quadruped_model()

    def change_body_length_x(self, event=None):
        self._change_body_geometry()

    def change_body_length_y(self, event=None):
        self._change_body_geometry()

    def change_body_length_z(self, event=None):
        self._change_body_geometry()

    def adjust_quadruped_inertia(self, event=None):
        if ms.askyesno("Adjust quadruped inertia", "Adjust the inertia tensor I based on the mass and the rectangular body shape?"):
            self.I = np.zeros((3, 3), dtype=float)
            self.I[0][0] = self.mass * (self.body_length_y**2 + self.body_length_z**2) / 12
            self.I[1][1] = self.mass * (self.body_length_x**2 + self.body_length_z**2) / 12
            self.I[2][2] = self.mass * (self.body_length_x**2 + self.body_length_y**2) / 12

    def _change_feet_geometry(self, event=None):
        values = self.ask_fields(
            "Feet and legs geometry",
            "Set the left fore foot position, feet height and foot distances at once:",
            [
                number("lf_x", "Left fore foot x (m)", self.feet_pos[0][0], self.feet_pos_bounds[0], self.feet_pos_bounds[1]),
                number("lf_y", "Left fore foot y (m)", self.feet_pos[0][1], self.feet_pos_bounds[0], self.feet_pos_bounds[1]),
                number("lf_z", "Left fore foot z (m)", self.feet_pos[0][2], self.feet_pos_bounds[0], self.feet_pos_bounds[1]),
                number("feet_height", "Feet height (m)", self.feet_height, self.feet_height_bounds[0], self.feet_height_bounds[1]),
                number("feet_x_dist", "Left fore to left hind distance (m)", self.feet_x_dist, self.feet_x_dist_bounds[0], self.feet_x_dist_bounds[1]),
                number("feet_y_dist", "Left fore to right fore distance (m)", self.feet_y_dist, self.feet_y_dist_bounds[0], self.feet_y_dist_bounds[1]),
            ],
        )
        if values is None:
            return
        self.feet_pos[0] = [values["lf_x"], values["lf_y"], values["lf_z"]]
        self.feet_height = values["feet_height"]
        self.feet_x_dist = values["feet_x_dist"]
        self.feet_y_dist = values["feet_y_dist"]
        self.body_length_x = max(self.body_length_x, self.feet_x_dist)
        self.body_length_y = max(self.body_length_y, self.feet_y_dist)
        self.calculate_draw_new_quadruped_model()

    def change_left_fore_foot_position(self, event=None):
        self._change_feet_geometry()

    def change_feet_height(self, event=None):
        self._change_feet_geometry()

    def change_dist_from_left_hind_foot(self, event=None):
        self._change_feet_geometry()

    def change_dist_from_right_fore_foot(self, event=None):
        self._change_feet_geometry()

    def change_feet_legs_bounds(self, event=None):
        fields = []
        for foot in range(self.feet_number):
            for coordinate, axis in enumerate(["x", "y", "z"]):
                for bound_index, bound_name in enumerate(["lower", "upper"]):
                    name = f"foot{foot}_{axis}_{bound_name}"
                    fields.append(number(name, f"Foot {foot + 1} {axis} {bound_name} bound (m)", self.legs_bounds[foot][coordinate][bound_index]))

        def validate_bounds(values):
            for foot in range(self.feet_number):
                for axis in ["x", "y", "z"]:
                    lower = values[f"foot{foot}_{axis}_lower"]
                    upper = values[f"foot{foot}_{axis}_upper"]
                    if lower > upper:
                        return f"Foot {foot + 1} {axis}: lower bound must not exceed upper bound."
            return None

        values = self.ask_fields("Feet and legs bounds", "Set all 24 bounds at once:", fields, validate_bounds)
        if values is None:
            return
        for foot in range(self.feet_number):
            for coordinate, axis in enumerate(["x", "y", "z"]):
                for bound_index, bound_name in enumerate(["lower", "upper"]):
                    self.legs_bounds[foot][coordinate][bound_index] = values[f"foot{foot}_{axis}_{bound_name}"]

    def calculate_draw_new_quadruped_model(self, event=None):
        for foot in range(self.feet_number):
            self.feet_pos[foot][0] = self.feet_pos[0][0] - (foot % 2) * self.feet_x_dist
            self.feet_pos[foot][1] = self.feet_pos[0][1] - (foot // 2) * self.feet_y_dist
            self.feet_pos[foot][2] = self.feet_pos[0][2]
        self.center_of_mass = np.array([
            self.feet_pos[0][0] - self.feet_x_dist / 2,
            self.feet_pos[0][1] - self.feet_y_dist / 2,
            self.feet_pos[0][2] + self.feet_height + self.body_length_z / 2,
        ])
        self.initial_com_position[2] = self.feet_height + self.body_length_z / 2
        self.final_com_position[2] = self.initial_com_position[2]
        self.legs_bounds = default_leg_bounds(self.feet_pos, self.center_of_mass, self.body_length_x, self.body_length_y, self.feet_height, self.body_length_z)
        self.create_workspace_points_links()
        self.apply_workspace_transformation()

    def show_current_quadruped_robot_model(self, event=None):
        message = (
            "The current quadruped robot model is:\n\n"
            f"mass (kg) = {self.mass}\n"
            f"gravity acceleration (m/s^2) = {self.g}\n"
            f"center of mass position (m) = {self.center_of_mass}\n"
            f"inertia tensor (kg*m^2) =\n{self.I}\n"
            f"left fore foot position (m) = {self.feet_pos[0]}\n"
            f"left hind foot position (m) = {self.feet_pos[1]}\n"
            f"right fore foot position (m) = {self.feet_pos[2]}\n"
            f"right hind foot position (m) = {self.feet_pos[3]}\n"
            f"feet height (m) = {self.feet_height}\n"
            f"feet distance along the x-axis (m) = {self.feet_x_dist}\n"
            f"feet distance along the y-axis (m) = {self.feet_y_dist}\n"
            f"body length on the x-axis (m) = {self.body_length_x}\n"
            f"body width on the y-axis (m) = {self.body_length_y}\n"
            f"body height on the z-axis (m) = {self.body_length_z}\n\n"
            f"integrator = {self.integration_method}\n"
            f"leg length constraint = {self.leg_length_mode}\n"
            f"friction coefficient = {self.friction_coefficient:.2f}\n"
            f"maximum body tilt = {self.tilt_label()}\n"
            f"swing clearance = {self.clearance_label()}"
        )
        ms.showinfo("Current quadruped robot model", message)

    def get_default_quadruped_robot_model(self, event=None):
        if ms.askyesno("Get default quadruped robot model", "Are you sure you want to get the default quadruped robot model?"):
            self.mass = self.default_mass
            self.g = self.default_g
            self.I = np.copy(self.default_I)
            self.feet_pos = np.copy(self.default_feet_pos)
            self.feet_height = self.default_feet_height
            self.feet_x_dist = self.default_feet_x_dist
            self.feet_y_dist = self.default_feet_y_dist
            self.body_length_x = self.default_body_length_x
            self.body_length_y = self.default_body_length_y
            self.body_length_z = self.default_body_length_z
            self.calculate_draw_new_quadruped_model()

    def _change_simulation_timing(self, event=None):
        values = self.ask_fields(
            "Simulation timing",
            "Set all timing values at once; each period must divide the next one:",
            [
                choice("total_time", "Total time (sec)", self.total_time_values, self.total_time),
                choice("cycles_period", "Cycles period (sec)", self.cycles_period_values, self.cycles_period),
                choice("gaits_period", "Gaits period (sec)", self.gaits_period_values, self.gaits_period),
                choice("dt", "Time step dt (sec)", self.dt_values, self.dt),
            ],
            self._validate_timing,
        )
        if values is None:
            return
        self.total_time = values["total_time"]
        self.cycles_period = values["cycles_period"]
        self.gaits_period = values["gaits_period"]
        self.dt = values["dt"]
        self.change_total_time_button.configure(text=self.total_time)
        self.change_cycles_period_button.configure(text=self.cycles_period)
        self.change_gaits_period_button.configure(text=self.gaits_period)
        self.change_dt_button.configure(text=self.dt)
        self.calculate_cycles_number()
        self.calculate_gaits_number()
        self.current_total_time = self.total_time
        self.current_cycles_period = self.cycles_period
        self.current_gaits_period = self.gaits_period
        self.current_total_time_label.configure(text=f"Total time (sec): {self.current_total_time}")
        self.current_cycles_period_label.configure(text=f"Cycles period (sec): {self.current_cycles_period}")
        self.current_gaits_period_label.configure(text=f"Gaits period (sec): {self.current_gaits_period}")
        self.make_gaits_sequence_grid()

    def _validate_timing(self, values):
        total_time = float(values["total_time"])
        cycles_period = float(values["cycles_period"])
        gaits_period = float(values["gaits_period"])
        dt = float(values["dt"])
        cycles_ratio = total_time / cycles_period
        gaits_ratio = cycles_period / gaits_period
        steps_ratio = gaits_period / dt
        if not np.isclose(cycles_ratio, round(cycles_ratio)):
            return "Total time must be an integer multiple of the cycles period."
        if not np.isclose(gaits_ratio, round(gaits_ratio)):
            return "Cycles period must be an integer multiple of the gaits period."
        if not np.isclose(steps_ratio, round(steps_ratio)):
            return "Gaits period must be an integer multiple of the time step."
        return None

    def change_simulation_total_time(self, event=None):
        self._change_simulation_timing()

    def change_simulation_cycles_period(self, event=None):
        self._change_simulation_timing()

    def calculate_cycles_number(self, event=None):
        self.cycles_number = int(self.total_time / self.cycles_period)
        self.cycles_number_indicator.configure(text=self.cycles_number)

    def change_simulation_gaits_period(self, event=None):
        self._change_simulation_timing()

    def calculate_gaits_number(self, event=None):
        self.gaits_number = int(self.total_time / self.gaits_period)
        self.gaits_number_indicator.configure(text=self.gaits_number)

    def change_simulation_dt(self, event=None):
        self._change_simulation_timing()

    def _change_state_parameters(self, state_name):
        com_position = getattr(self, f"{state_name}_com_position")
        body_orientation = getattr(self, f"{state_name}_body_orientation")
        label = "initial" if state_name == "initial" else "final"
        fields = [
            number("pos_x", f"Center of mass {label} x (m)", com_position[0], self.feet_pos_bounds[0], self.feet_pos_bounds[1]),
            number("pos_y", f"Center of mass {label} y (m)", com_position[1], self.feet_pos_bounds[0], self.feet_pos_bounds[1]),
            number("pos_z", f"Center of mass {label} z (m)", com_position[2], self.feet_pos_bounds[0], self.feet_pos_bounds[1]),
            number("orient_z", f"Body {label} z rotation (degrees)", body_orientation[0], -360, 360),
            number("orient_y", f"Body {label} y rotation (degrees)", body_orientation[1], -360, 360),
            number("orient_x", f"Body {label} x rotation (degrees)", body_orientation[2], -360, 360),
        ]
        if state_name == "final":
            fields += [
                choice("fix_position", "Fix final position", ["yes", "no"], "yes" if self.fix_final_position else "no"),
                choice("fix_orientation", "Fix final orientation", ["yes", "no"], "yes" if self.fix_final_orientation else "no"),
                choice("fix_linear_velocity", "Fix final linear velocity (to zero)", ["yes", "no"], "yes" if self.fix_final_linear_velocity else "no"),
                choice("fix_angular_velocity", "Fix final angular velocity (to zero)", ["yes", "no"], "yes" if self.fix_final_angular_velocity else "no"),
                choice("fix_feet", "Fix final feet positions", ["yes", "no"], "yes" if self.fix_final_feet else "no"),
            ]
        values = self.ask_fields(f"Change {label} state", "Set state/constraints:", fields)
        if values is None:
            return
        setattr(self, f"{state_name}_com_position", np.array([values["pos_x"], values["pos_y"], values["pos_z"]]))
        setattr(self, f"{state_name}_body_orientation", np.array([values["orient_z"], values["orient_y"], values["orient_x"]]))
        if state_name == "final":
            self.fix_final_position = values["fix_position"] == "yes"
            self.fix_final_orientation = values["fix_orientation"] == "yes"
            self.fix_final_linear_velocity = values["fix_linear_velocity"] == "yes"
            self.fix_final_angular_velocity = values["fix_angular_velocity"] == "yes"
            self.fix_final_feet = values["fix_feet"] == "yes"

    def change_quadruped_initial_position(self, event=None):
        self._change_state_parameters("initial")

    def change_quadruped_initial_orientation(self, event=None):
        self._change_state_parameters("initial")

    def visualize_quadruped_initial_state(self, event=None):
        self.x_transfer_quadruped_com = self.initial_com_position[0] - self.center_of_mass[0]
        self.y_transfer_quadruped_com = self.initial_com_position[1] - self.center_of_mass[1]
        self.z_transfer_quadruped_com = self.initial_com_position[2] - self.center_of_mass[2]
        self.rotate_quadruped_matrix = ZYX_to_R(self.initial_body_orientation[0], self.initial_body_orientation[1], self.initial_body_orientation[2])
        self.apply_workspace_transformation()

    def change_quadruped_final_position(self, event=None):
        self._change_state_parameters("final")

    def change_quadruped_final_orientation(self, event=None):
        self._change_state_parameters("final")

    def visualize_quadruped_final_state(self, event=None):
        self.x_transfer_quadruped_com = self.final_com_position[0] - self.center_of_mass[0]
        self.y_transfer_quadruped_com = self.final_com_position[1] - self.center_of_mass[1]
        self.z_transfer_quadruped_com = self.final_com_position[2] - self.center_of_mass[2]
        self.rotate_quadruped_matrix = ZYX_to_R(self.final_body_orientation[0], self.final_body_orientation[1], self.final_body_orientation[2])
        self.apply_workspace_transformation()

    def make_gaits_sequence_grid(self, event=None):
        if event is None or (event is not None and ms.askyesno("Make new gaits sequence grid", "Are you sure you want to make a new clear gaits sequence grid?")):
            self.gaits_sequence_background.delete("all")
            self.current_total_time = self.total_time
            self.current_cycles_period = self.cycles_period
            self.current_gaits_period = self.gaits_period
            self.current_total_time_label.configure(text=f"Total time (sec): {self.current_total_time}")
            self.current_cycles_period_label.configure(text=f"Cycles period (sec): {self.current_cycles_period}")
            self.current_gaits_period_label.configure(text=f"Gaits period (sec): {self.current_gaits_period}")
            self.chosen_cycle_tens = 0
            self.chosen_cycle_units = 1
            self.change_chosen_cycle_tens_button.configure(text=self.chosen_cycle_tens)
            self.change_chosen_cycle_units_button.configure(text=self.chosen_cycle_units)
            current_gaits_number = int(self.current_total_time / self.current_gaits_period)
            current_cycles_number = int(self.current_total_time / self.current_cycles_period)
            width = self.gaits_sequence_background_width / current_gaits_number
            height = self.gaits_sequence_background_height / self.feet_number
            self.gaits_sequence = []
            for foot in range(self.feet_number):
                cycle_gaits = []
                for gait in range(current_gaits_number):
                    button = GaitButton(self.gaits_sequence_background, width, height, foot, gait, gait // int(current_gaits_number / current_cycles_number))
                    button.set_button_on_grid(foot, gait)
                    cycle_gaits.append(button)
                self.gaits_sequence.append(cycle_gaits)

    def _change_chosen_cycle(self, event=None):
        max_cycle = int(self.current_total_time / self.current_cycles_period)
        current_cycle = max(1, 10 * self.chosen_cycle_tens + self.chosen_cycle_units)

        def validate(values):
            cycle = 10 * int(values["tens"]) + int(values["units"])
            if not 1 <= cycle <= max_cycle:
                return f"Choose a cycle from 1 to {max_cycle}."
            return None

        values = self.ask_fields(
            "Choose cycle",
            f"Choose a cycle from 1 to {max_cycle} using tens and units:",
            [
                choice("tens", "Cycle tens", list(range(10)), current_cycle // 10),
                choice("units", "Cycle units", list(range(10)), current_cycle % 10),
            ],
            validate,
        )
        if values is None:
            return
        self.chosen_cycle_tens = int(values["tens"])
        self.chosen_cycle_units = int(values["units"])
        self.change_chosen_cycle_tens_button.configure(text=self.chosen_cycle_tens)
        self.change_chosen_cycle_units_button.configure(text=self.chosen_cycle_units)

    def change_chosen_cycle_tens(self, event=None):
        self._change_chosen_cycle()

    def change_chosen_cycle_units(self, event=None):
        self._change_chosen_cycle()

    def change_chosen_move_type(self, event=None):
        values = self.ask_fields("Move type", "Choose the move type:", [choice("move_type", "Move type", self.move_types_list, self.chosen_move_type)])
        if values is None:
            return
        self.chosen_move_type = values["move_type"]
        self.change_chosen_move_type_button.configure(text=self.chosen_move_type)

    def apply_move_type_to_cycle(self, event=None):
        cycles_number = int(self.current_total_time / self.current_cycles_period)
        gaits_number_per_cycle = int(self.current_total_time / self.current_gaits_period / cycles_number)
        current_cycle = 10 * self.chosen_cycle_tens + self.chosen_cycle_units - 1
        move_type_index = self.move_types_list.index(self.chosen_move_type)
        for foot in range(self.feet_number):
            contact_gaits = []
            for interval in self.move_types_contact_phases[move_type_index][foot]:
                contact_gaits += list(range(int(interval[0] * gaits_number_per_cycle), int(interval[1] * gaits_number_per_cycle)))
            for gait in range(gaits_number_per_cycle):
                button = self.gaits_sequence[foot][current_cycle * gaits_number_per_cycle + gait]
                if (gait in contact_gaits) != button.gait_button_is_pressed:
                    button.press_button()

    def apply_move_type_to_all_cycles(self, event=None):
        for cycle in range(int(self.current_total_time / self.current_cycles_period)):
            self.chosen_cycle_tens = cycle // 10
            self.chosen_cycle_units = cycle % 10
            self.change_chosen_cycle_tens_button.configure(text=self.chosen_cycle_tens)
            self.change_chosen_cycle_units_button.configure(text=self.chosen_cycle_units)
            self.apply_move_type_to_cycle()

    def _world_foot_positions(self, com_position, body_orientation):
        R = ZYX_to_R(body_orientation[0], body_orientation[1], body_orientation[2])
        foot_offsets = self.feet_pos - self.center_of_mass
        return com_position.reshape(3) + (R @ foot_offsets.T).T

    def _knot_from_time(self, time_value):
        knot = int(round(float(time_value) / self.dt))
        return max(0, min(self.K - 1 if self.K > 0 else int(round(self.current_total_time / self.dt)), knot))

    def manage_waypoints(self, event=None):
        while True:
            summary = f"Waypoints: {len(self.waypoints)}\n"
            for i, wp in enumerate(self.waypoints):
                t = wp.knot * self.dt
                parts = []
                if wp.position is not None: parts.append("pos")
                if wp.orientation is not None: parts.append("ori")
                if wp.linear_velocity is not None: parts.append("v")
                if wp.angular_velocity is not None: parts.append("w")
                if wp.feet is not None: parts.append("feet")
                summary += f"{i+1}. k={wp.knot} t={t:.2f}s {wp.mode} [{','.join(parts) or 'empty'}]\n"
            values = self.ask_fields(
                "Waypoints",
                summary + "\nChoose action:",
                [choice("action", "Action", ["add", "remove", "clear", "close"], "add")],
            )
            if values is None or values["action"] == "close":
                break
            if values["action"] == "clear":
                self.waypoints = []
            elif values["action"] == "remove" and self.waypoints:
                options = [str(i + 1) for i in range(len(self.waypoints))]
                v = self.ask_fields("Remove waypoint", "Select waypoint index:", [choice("index", "Waypoint", options, options[-1])])
                if v is not None:
                    self.waypoints.pop(int(v["index"]) - 1)
            elif values["action"] == "add":
                self._add_waypoint_dialog()
        self.manage_waypoints_button.configure(text=str(len(self.waypoints)))

    def _add_waypoint_dialog(self):
        max_time = self.current_total_time
        values = self.ask_fields(
            "Add waypoint",
            "Define an intermediate/final body pose. Use 'nan' in a field is not supported; select which parts to constrain.",
            [
                number("time", "Time (sec)", min(0.5 * max_time, max_time), 0.0, max_time),
                choice("mode", "Mode", ["hard", "soft"], "hard"),
                number("weight", "Soft weight (used if soft)", 100.0, 0.0, None),
                choice("use_position", "Constrain position", ["yes", "no"], "yes"),
                number("pos_x", "Position x (m)", self.initial_com_position[0]),
                number("pos_y", "Position y (m)", self.initial_com_position[1]),
                number("pos_z", "Position z (m)", self.initial_com_position[2]),
                choice("use_orientation", "Constrain orientation", ["yes", "no"], "yes"),
                number("yaw", "Yaw z (deg)", 0.0, -360.0, 360.0),
                number("pitch", "Pitch y (deg)", 0.0, -360.0, 360.0),
                number("roll", "Roll x (deg)", 0.0, -360.0, 360.0),
                choice("use_linear_velocity", "Constrain linear velocity", ["yes", "no"], "no"),
                number("vel_x", "Linear velocity x (m/s)", 0.0),
                number("vel_y", "Linear velocity y (m/s)", 0.0),
                number("vel_z", "Linear velocity z (m/s)", 0.0),
                choice("use_angular_velocity", "Constrain angular velocity", ["yes", "no"], "no"),
                number("omega_x", "Angular velocity x (rad/s)", 0.0),
                number("omega_y", "Angular velocity y (rad/s)", 0.0),
                number("omega_z", "Angular velocity z (rad/s)", 0.0),
                choice("use_feet", "Constrain feet positions (current model pose)", ["yes", "no"], "no"),
            ],
        )
        if values is None:
            return
        knot = int(round(values["time"] / self.dt))
        knot = max(0, min(int(round(self.current_total_time / self.dt)), knot))
        waypoint = Waypoint(knot=knot, mode=values["mode"], weight=values["weight"], label=f"t={values['time']:.2f}")
        if values["use_position"] == "yes":
            waypoint.position = np.array([values["pos_x"], values["pos_y"], values["pos_z"]], dtype=float)
        if values["use_orientation"] == "yes":
            waypoint.orientation = R_to_q(ZYX_to_R(values["yaw"], values["pitch"], values["roll"]))
        if values["use_linear_velocity"] == "yes":
            waypoint.linear_velocity = np.array([values["vel_x"], values["vel_y"], values["vel_z"]], dtype=float)
        if values["use_angular_velocity"] == "yes":
            waypoint.angular_velocity = np.array([values["omega_x"], values["omega_y"], values["omega_z"]], dtype=float)
        if values["use_feet"] == "yes":
            pos = waypoint.position if waypoint.position is not None else self.initial_com_position
            orient = np.array([values["yaw"], values["pitch"], values["roll"]], dtype=float)
            waypoint.feet = self._world_foot_positions(pos, orient).ravel()
        self.waypoints.append(waypoint)
        self.waypoints.sort(key=lambda item: item.knot)

    def run_optimization_simulation(self, event=None):
        settings_summary = (
            f"Are you sure you want to run the optimization procedure?\n\n"
            f"Integrator: {self.integration_method}\n"
            f"Leg length: {self.leg_length_mode}\n"
            f"Friction coefficient: {self.friction_coefficient:.2f}\n"
            f"Maximum body tilt: {self.tilt_label()}\n"
            f"Swing clearance: {self.clearance_label()}\n"
            f"Waypoints: {len(self.waypoints)}\n"
            f"Objective: effort={self.objective_control_effort:g}, smooth={self.objective_body_motion:g}"
        )
        if not ms.askyesno("Run optimization/simulation", settings_summary):
            return
        self.inv_I = np.linalg.inv(self.I)
        initial_q_body = R_to_q(ZYX_to_R(self.initial_body_orientation[0], self.initial_body_orientation[1], self.initial_body_orientation[2]))
        final_q_body = R_to_q(ZYX_to_R(self.final_body_orientation[0], self.final_body_orientation[1], self.final_body_orientation[2]))
        initial_feet = self._world_foot_positions(self.initial_com_position, self.initial_body_orientation)
        final_feet = self._world_foot_positions(self.final_com_position, self.final_body_orientation)
        x0 = np.concatenate((self.initial_com_position, np.zeros(3), initial_q_body, np.zeros(3), initial_feet.ravel()))
        x_target = np.concatenate((self.final_com_position, np.zeros(3), final_q_body, np.zeros(3), final_feet.ravel()))
        self.visualize_quadruped_initial_state()
        self.visualize_quadruped_final_state()

        self.K = round(self.current_total_time / self.dt) + 1
        self.feet_phases = np.zeros((self.feet_number, self.K), dtype=bool)
        current_gaits_number = int(self.current_total_time / self.current_gaits_period)
        time_steps_per_gait = int(self.current_gaits_period / self.dt)
        for foot in range(self.feet_number):
            for gait in range(current_gaits_number):
                for k in range(time_steps_per_gait):
                    self.feet_phases[foot][gait * time_steps_per_gait + k] = self.gaits_sequence[foot][gait].gait_button_is_pressed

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
            model, x0, x_target, self.K, self.dt, self.feet_phases, settings,
            integration_method=self.integration_method,
            objective_settings=objective,
            waypoints=self.waypoints,
        )
        try:
            xopt, info = problem.solve()
        except Exception as exc:
            ms.showerror("Optimization error", f"{type(exc).__name__}: {exc}")
            return
        self.trajectory_states_list = [xopt[k * self.N : (k + 1) * self.N] for k in range(self.K)]
        self.trajectory_control_inputs_list = [xopt[self.K * self.N + k * self.M : self.K * self.N + (k + 1) * self.M] for k in range(self.K - 1)]
        status = info.get("status", -1)
        status_msg = info.get("status_msg", "")
        if status == 0:
            ms.showinfo("Optimization Info", f"Successful optimization!\n\nstatus={status} {status_msg}")
        else:
            ms.showwarning("Optimization Info", f"Optimization finished without full success.\n\nstatus={status} {status_msg}\n\nTry softer waypoints/constraints, more iterations, or different gait/timing.")
        self.quadruped_traj_com_locations = []
        self.quadruped_traj_body_orientations = []
        self.quadruped_traj_feet_positions = []
        for state in self.trajectory_states_list:
            self.quadruped_traj_com_locations.append(state[: self.body_position_dim])
            self.quadruped_traj_body_orientations.append(state[self.body_com_dim : self.body_com_dim + 4])
            self.quadruped_traj_feet_positions.append(state[self.body_state_dim : self.N])
        self.trajectory_steps_counter = 0
        self.show_quadruped_trajectory()

    def show_quadruped_trajectory(self, event=None):
        if self.trajectory_steps_counter < self.K:
            self.simulation_is_running = True
            self.x_transfer_quadruped_com = self.quadruped_traj_com_locations[self.trajectory_steps_counter][0] - self.center_of_mass[0]
            self.y_transfer_quadruped_com = self.quadruped_traj_com_locations[self.trajectory_steps_counter][1] - self.center_of_mass[1]
            self.z_transfer_quadruped_com = self.quadruped_traj_com_locations[self.trajectory_steps_counter][2] - self.center_of_mass[2]
            self.rotate_quadruped_matrix = q_to_R(self.quadruped_traj_body_orientations[self.trajectory_steps_counter])
            self.apply_workspace_transformation()
            self.trajectory_steps_counter += 1
            self.workspace.after(int(1000 * self.dt / self.simulation_speed), self.show_quadruped_trajectory)
        else:
            self.trajectory_steps_counter = 0
            self.simulation_is_running = False


quadruped_robot_api = QuadrupedRobotApi
