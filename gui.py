import sys
import tkinter as tk
import tkinter.messagebox as ms
import tkinter.simpledialog as sd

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
    INERTIA_COMPONENT_BOUNDS,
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
from dynamics import INTEGRATION_METHODS, QuadrupedDynamics
from math_utils import L_matrix, R_to_q, ZYX_to_R, q_to_R
from optimization import LEG_LENGTH_MODES, ConstraintSettings, TrajectoryOptimization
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
        self.I_components_bounds = INERTIA_COMPONENT_BOUNDS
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
        self.menu2_rows = 16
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
        MenuLabel(self.menu2, "Optimization /\nSimulation:", f"Arial {menu_font} bold", "lime", menu_bg_color, self.menu2_width / 5, menu2_y(15.5))
        self.run_optimization_simulation_button = MenuButton(self.menu2, "START", f"Calibri {menu_font} bold", "white", menu_bg_color, 2 * self.menu2_width / 4, menu2_y(15.5), self.run_optimization_simulation).button
        self.show_quadruped_trajectory_button = MenuButton(self.menu2, "show", f"Calibri {menu_font} bold", "white", menu_bg_color, 3 * self.menu2_width / 4, menu2_y(15.5), self.show_quadruped_trajectory).button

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
        self.workspace_sensitivity = self.alternate_matrix_elements(self.sensitivity_values, self.workspace_sensitivity)
        self.change_control_sensitivity_button.configure(text=self.sensitivity_degrees[self.sensitivity_values.index(self.workspace_sensitivity)])

    def change_x_axis_range(self, event=None):
        self.x_axis_range = self.alternate_matrix_elements(self.axis_range_values, self.x_axis_range)
        self.change_x_axis_range_button.configure(text=self.x_axis_range)
        self.create_workspace_points_links()
        self.apply_workspace_transformation()

    def change_y_axis_range(self, event=None):
        self.y_axis_range = self.alternate_matrix_elements(self.axis_range_values, self.y_axis_range)
        self.change_y_axis_range_button.configure(text=self.y_axis_range)
        self.create_workspace_points_links()
        self.apply_workspace_transformation()

    def change_z_axis_range(self, event=None):
        self.z_axis_range = self.alternate_matrix_elements(self.axis_range_values, self.z_axis_range)
        self.change_z_axis_range_button.configure(text=self.z_axis_range)
        self.create_workspace_points_links()
        self.apply_workspace_transformation()

    def show_axis_terrain(self, event=None):
        self.axis_terrain_enable = self.alternate_matrix_elements(["on", "off"], self.axis_terrain_enable)
        self.show_axis_terrain_button.configure(text=self.axis_terrain_enable)

    def show_quadruped_robot(self, event=None):
        self.quadruped_robot_enable = self.alternate_matrix_elements(["on", "off"], self.quadruped_robot_enable)
        self.show_quadruped_robot_button.configure(text=self.quadruped_robot_enable)

    def show_quadruped_points(self, event=None):
        self.quadruped_points_enable = self.alternate_matrix_elements(["on", "off"], self.quadruped_points_enable)
        self.show_quadruped_points_button.configure(text=self.quadruped_points_enable)

    def change_simulation_speed(self, event=None):
        self.simulation_speed = self.alternate_matrix_elements(self.simulation_speed_values, self.simulation_speed)
        self.change_simulation_speed_button.configure(text=self.simulation_speed_degrees[self.simulation_speed_values.index(self.simulation_speed)])

    def tilt_label(self):
        if self.max_body_tilt is None or self.max_body_tilt >= BODY_TILT_BOUNDS[1]:
            return "off"
        return f"{self.max_body_tilt:.0f}°"

    def clearance_label(self):
        if self.swing_clearance <= 0.0:
            return "off"
        return f"{self.swing_clearance:.2f}"

    def change_integration_method(self, event=None):
        self.integration_method = self.alternate_matrix_elements(self.integration_methods, self.integration_method)
        self.change_integration_method_button.configure(text=self.integration_method)

    def change_friction_coefficient(self, event=None):
        value = sd.askfloat("Change friction coefficient", "Enter the friction coefficient μ:", initialvalue=self.friction_coefficient, minvalue=FRICTION_COEFFICIENT_BOUNDS[0], maxvalue=FRICTION_COEFFICIENT_BOUNDS[1], parent=self.root)
        if value is not None:
            self.friction_coefficient = value
            self.change_friction_coefficient_button.configure(text=f"{value:.2f}")

    def change_leg_length_mode(self, event=None):
        self.leg_length_mode = self.alternate_matrix_elements(self.leg_length_modes, self.leg_length_mode)
        self.change_leg_length_mode_button.configure(text=self.leg_length_mode)

    def change_max_body_tilt(self, event=None):
        value = sd.askfloat("Change maximum body tilt", "Enter the maximum roll/pitch tilt (degrees, 90 = off):", initialvalue=BODY_TILT_BOUNDS[1] if self.max_body_tilt is None else self.max_body_tilt, minvalue=BODY_TILT_BOUNDS[0], maxvalue=BODY_TILT_BOUNDS[1], parent=self.root)
        if value is not None:
            self.max_body_tilt = None if value >= BODY_TILT_BOUNDS[1] else value
            self.change_max_body_tilt_button.configure(text=self.tilt_label())

    def change_swing_clearance(self, event=None):
        value = sd.askfloat("Change swing clearance", "Enter the minimum swing foot height (m, 0 = off):", initialvalue=self.swing_clearance, minvalue=SWING_CLEARANCE_BOUNDS[0], maxvalue=SWING_CLEARANCE_BOUNDS[1], parent=self.root)
        if value is not None:
            self.swing_clearance = value
            self.change_swing_clearance_button.configure(text=self.clearance_label())

    def change_quadruped_mass(self, event=None):
        mass = sd.askfloat("Change mass m", "Enter the quadruped robot mass (kg):", initialvalue=self.mass, minvalue=self.mass_bounds[0], maxvalue=self.mass_bounds[1], parent=self.root)
        if mass is not None:
            self.mass = mass

    def change_quadruped_gravity(self, event=None):
        gravity = sd.askfloat("Change gravity g", "Enter the quadruped robot gravity (m/s^2):", initialvalue=self.g, minvalue=self.gravity_bounds[0], maxvalue=self.gravity_bounds[1], parent=self.root)
        if gravity is not None:
            self.g = gravity

    def change_quadruped_Ixx_inertia(self, event=None):
        value = sd.askfloat("Change Ixx", "Enter the quadruped robot Ixx inertia (kg*m^2):", initialvalue=self.I[0][0], minvalue=0.0, maxvalue=self.I_components_bounds[1], parent=self.root)
        if value is not None:
            self.I[0][0] = value

    def change_quadruped_Iyy_inertia(self, event=None):
        value = sd.askfloat("Change Iyy", "Enter the quadruped robot Iyy inertia (kg*m^2):", initialvalue=self.I[1][1], minvalue=0.0, maxvalue=self.I_components_bounds[1], parent=self.root)
        if value is not None:
            self.I[1][1] = value

    def change_quadruped_Izz_inertia(self, event=None):
        value = sd.askfloat("Change Izz", "Enter the quadruped robot Izz inertia (kg*m^2):", initialvalue=self.I[2][2], minvalue=0.0, maxvalue=self.I_components_bounds[1], parent=self.root)
        if value is not None:
            self.I[2][2] = value

    def change_quadruped_Ixy_inertia(self, event=None):
        value = sd.askfloat("Change Ixy", "Enter the quadruped robot Ixy (=Iyx) inertia (kg*m^2):", initialvalue=self.I[0][1], minvalue=self.I_components_bounds[0], maxvalue=self.I_components_bounds[1], parent=self.root)
        if value is not None:
            self.I[0][1] = value
        self.I[1][0] = self.I[0][1]

    def change_quadruped_Ixz_inertia(self, event=None):
        value = sd.askfloat("Change Ixz", "Enter the quadruped robot Ixz (=Izx) inertia (kg*m^2):", initialvalue=self.I[0][2], minvalue=self.I_components_bounds[0], maxvalue=self.I_components_bounds[1], parent=self.root)
        if value is not None:
            self.I[0][2] = value
        self.I[2][0] = self.I[0][2]

    def change_quadruped_Iyz_inertia(self, event=None):
        value = sd.askfloat("Change Iyz", "Enter the quadruped robot Iyz (=Izy) inertia (kg*m^2):", initialvalue=self.I[1][2], minvalue=self.I_components_bounds[0], maxvalue=self.I_components_bounds[1], parent=self.root)
        if value is not None:
            self.I[1][2] = value
        self.I[2][1] = self.I[1][2]

    def change_body_length_x(self, event=None):
        value = sd.askfloat("Change body length x", "Enter the body length x (m):", initialvalue=self.body_length_x, minvalue=self.feet_x_dist, maxvalue=np.inf, parent=self.root)
        if value is not None:
            self.body_length_x = value
        self.calculate_draw_new_quadruped_model()

    def change_body_length_y(self, event=None):
        value = sd.askfloat("Change body length y", "Enter the body length y (m):", initialvalue=self.body_length_y, minvalue=self.feet_y_dist, maxvalue=np.inf, parent=self.root)
        if value is not None:
            self.body_length_y = value
        self.calculate_draw_new_quadruped_model()

    def change_body_length_z(self, event=None):
        value = sd.askfloat("Change body length z", "Enter the body length z (m):", initialvalue=self.body_length_z, minvalue=0.0, maxvalue=np.inf, parent=self.root)
        if value is not None:
            self.body_length_z = value
        self.calculate_draw_new_quadruped_model()

    def adjust_quadruped_inertia(self, event=None):
        if ms.askyesno("Adjust quadruped inertia", "Adjust the inertia tensor I based on the mass and the rectangular body shape?"):
            self.I = np.zeros((3, 3), dtype=float)
            self.I[0][0] = self.mass * (self.body_length_y**2 + self.body_length_z**2) / 12
            self.I[1][1] = self.mass * (self.body_length_x**2 + self.body_length_z**2) / 12
            self.I[2][2] = self.mass * (self.body_length_x**2 + self.body_length_y**2) / 12

    def change_left_fore_foot_position(self, event=None):
        for coordinate, name in enumerate(["x", "y", "z"]):
            value = sd.askfloat("Change left fore foot position", f"Enter the left fore foot {name} position (m):", initialvalue=self.feet_pos[0][coordinate], minvalue=self.feet_pos_bounds[0], maxvalue=self.feet_pos_bounds[1], parent=self.root)
            if value is not None:
                self.feet_pos[0][coordinate] = value
        self.calculate_draw_new_quadruped_model()

    def change_feet_height(self, event=None):
        value = sd.askfloat("Change feet height", "Enter the feet height (m):", initialvalue=self.feet_height, minvalue=self.feet_height_bounds[0], maxvalue=self.feet_height_bounds[1], parent=self.root)
        if value is not None:
            self.feet_height = value
        self.calculate_draw_new_quadruped_model()

    def change_dist_from_left_hind_foot(self, event=None):
        value = sd.askfloat("Change distance from left hind foot", "Enter the distance from left fore foot to left hind foot (m):", initialvalue=self.feet_x_dist, minvalue=self.feet_x_dist_bounds[0], maxvalue=self.feet_x_dist_bounds[1], parent=self.root)
        if value is not None:
            self.feet_x_dist = value
            if self.feet_x_dist > self.body_length_x:
                self.body_length_x = self.feet_x_dist
        self.calculate_draw_new_quadruped_model()

    def change_dist_from_right_fore_foot(self, event=None):
        value = sd.askfloat("Change distance from right fore foot", "Enter the distance from left fore foot to right fore foot (m):", initialvalue=self.feet_y_dist, minvalue=self.feet_y_dist_bounds[0], maxvalue=self.feet_y_dist_bounds[1], parent=self.root)
        if value is not None:
            self.feet_y_dist = value
            if self.feet_y_dist > self.body_length_y:
                self.body_length_y = self.feet_y_dist
        self.calculate_draw_new_quadruped_model()

    def change_feet_legs_bounds(self, event=None):
        for foot in range(self.feet_number):
            for coordinate, name in enumerate(["x", "y", "z"]):
                for bound_index, bound_name in enumerate(["lower", "upper"]):
                    value = sd.askfloat("Change feet/legs bounds", f"Foot {foot + 1}, {name} axis, {bound_name} bound (m):", initialvalue=self.legs_bounds[foot][coordinate][bound_index], parent=self.root)
                    if value is not None:
                        self.legs_bounds[foot][coordinate][bound_index] = value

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

    def change_simulation_total_time(self, event=None):
        self.total_time = self.alternate_matrix_elements(self.total_time_values, self.total_time)
        while int(self.total_time / self.cycles_period) * self.cycles_period != self.total_time:
            self.total_time = self.alternate_matrix_elements(self.total_time_values, self.total_time)
        self.change_total_time_button.configure(text=self.total_time)
        self.calculate_cycles_number()
        self.calculate_gaits_number()

    def change_simulation_cycles_period(self, event=None):
        self.cycles_period = self.alternate_matrix_elements(self.cycles_period_values, self.cycles_period)
        while int(self.total_time / self.cycles_period) * self.cycles_period != self.total_time or self.cycles_period < self.gaits_period:
            self.cycles_period = self.alternate_matrix_elements(self.cycles_period_values, self.cycles_period)
        self.change_cycles_period_button.configure(text=self.cycles_period)
        self.calculate_cycles_number()
        self.calculate_gaits_number()

    def calculate_cycles_number(self, event=None):
        self.cycles_number = int(self.total_time / self.cycles_period)
        self.cycles_number_indicator.configure(text=self.cycles_number)

    def change_simulation_gaits_period(self, event=None):
        self.gaits_period = self.alternate_matrix_elements(self.gaits_period_values, self.gaits_period)
        while int(self.total_time / self.gaits_period) * self.gaits_period != self.total_time or int(self.cycles_period / self.gaits_period) * self.gaits_period != self.cycles_period:
            self.gaits_period = self.alternate_matrix_elements(self.gaits_period_values, self.gaits_period)
        self.change_gaits_period_button.configure(text=self.gaits_period)
        self.calculate_cycles_number()
        self.calculate_gaits_number()

    def calculate_gaits_number(self, event=None):
        self.gaits_number = int(self.total_time / self.gaits_period)
        self.gaits_number_indicator.configure(text=self.gaits_number)

    def change_simulation_dt(self, event=None):
        self.dt = self.alternate_matrix_elements(self.dt_values, self.dt)
        self.change_dt_button.configure(text=self.dt)

    def change_quadruped_initial_position(self, event=None):
        for coordinate, name in enumerate(["x", "y", "z"]):
            value = sd.askfloat("Change c.o.m. initial position", f"Enter the center of mass initial {name} position (m):", initialvalue=self.initial_com_position[coordinate], minvalue=self.feet_pos_bounds[0], maxvalue=self.feet_pos_bounds[1], parent=self.root)
            if value is not None:
                self.initial_com_position[coordinate] = value

    def change_quadruped_initial_orientation(self, event=None):
        for index, name in enumerate(["z", "y", "x"]):
            value = sd.askfloat("Change initial body orientation", f"Enter the initial body {name} rotation (degrees):", initialvalue=self.initial_body_orientation[index], minvalue=-180, maxvalue=180, parent=self.root)
            if value is not None:
                self.initial_body_orientation[index] = value

    def visualize_quadruped_initial_state(self, event=None):
        self.x_transfer_quadruped_com = self.initial_com_position[0] - self.center_of_mass[0]
        self.y_transfer_quadruped_com = self.initial_com_position[1] - self.center_of_mass[1]
        self.z_transfer_quadruped_com = self.initial_com_position[2] - self.center_of_mass[2]
        self.rotate_quadruped_matrix = ZYX_to_R(self.initial_body_orientation[0], self.initial_body_orientation[1], self.initial_body_orientation[2])
        self.apply_workspace_transformation()

    def change_quadruped_final_position(self, event=None):
        for coordinate, name in enumerate(["x", "y", "z"]):
            value = sd.askfloat("Change c.o.m. final position", f"Enter the center of mass final {name} position (m):", initialvalue=self.final_com_position[coordinate], minvalue=self.feet_pos_bounds[0], maxvalue=self.feet_pos_bounds[1], parent=self.root)
            if value is not None:
                self.final_com_position[coordinate] = value

    def change_quadruped_final_orientation(self, event=None):
        for index, name in enumerate(["z", "y", "x"]):
            value = sd.askfloat("Change final body orientation", f"Enter the final body {name} rotation (degrees):", initialvalue=self.final_body_orientation[index], minvalue=-180, maxvalue=180, parent=self.root)
            if value is not None:
                self.final_body_orientation[index] = value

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

    def change_chosen_cycle_tens(self, event=None):
        self.chosen_cycle_units = 0
        self.chosen_cycle_tens = self.alternate_matrix_elements(list(range(0, 10)), self.chosen_cycle_tens)
        while 10 * self.chosen_cycle_tens + self.chosen_cycle_units > int(self.current_total_time / self.current_cycles_period):
            self.chosen_cycle_tens = self.alternate_matrix_elements(list(range(0, 10)), self.chosen_cycle_tens)
        if self.chosen_cycle_tens == 0:
            self.chosen_cycle_units = 1
        self.change_chosen_cycle_units_button.configure(text=self.chosen_cycle_units)
        self.change_chosen_cycle_tens_button.configure(text=self.chosen_cycle_tens)

    def change_chosen_cycle_units(self, event=None):
        self.chosen_cycle_units = self.alternate_matrix_elements(list(range(0, 10)), self.chosen_cycle_units)
        while 10 * self.chosen_cycle_tens + self.chosen_cycle_units > int(self.current_total_time / self.current_cycles_period) or (self.chosen_cycle_tens == 0 and self.chosen_cycle_units == 0):
            self.chosen_cycle_units = self.alternate_matrix_elements(list(range(0, 10)), self.chosen_cycle_units)
        self.change_chosen_cycle_units_button.configure(text=self.chosen_cycle_units)

    def change_chosen_move_type(self, event=None):
        self.chosen_move_type = self.alternate_matrix_elements(self.move_types_list, self.chosen_move_type)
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

    def alternate_matrix_elements(self, matrix, index_element):
        return (matrix[1:] + [matrix[0]])[matrix.index(index_element)]

    def _world_foot_positions(self, com_position, body_orientation):
        R = ZYX_to_R(body_orientation[0], body_orientation[1], body_orientation[2])
        foot_offsets = self.feet_pos - self.center_of_mass
        return com_position.reshape(3) + (R @ foot_offsets.T).T

    def run_optimization_simulation(self, event=None):
        settings_summary = (
            f"Are you sure you want to run the optimization procedure?\n\n"
            f"Integrator: {self.integration_method}\n"
            f"Leg length: {self.leg_length_mode}\n"
            f"Friction coefficient: {self.friction_coefficient:.2f}\n"
            f"Maximum body tilt: {self.tilt_label()}\n"
            f"Swing clearance: {self.clearance_label()}"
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
        )
        model = QuadrupedDynamics(self.mass, self.g, self.I, self.feet_number)
        problem = TrajectoryOptimization(model, x0, x_target, self.K, self.dt, self.feet_phases, settings, integration_method=self.integration_method)
        xopt, info = problem.solve()
        self.trajectory_states_list = [xopt[k * self.N : (k + 1) * self.N] for k in range(self.K)]
        self.trajectory_control_inputs_list = [xopt[self.K * self.N + k * self.M : self.K * self.N + (k + 1) * self.M] for k in range(self.K - 1)]
        if info["status"] == 0:
            ms.showinfo("Optimization Info", "Successful optimization!")
        else:
            ms.showinfo("Optimization Info", "The maximum number of iterations was reached. Unsuccessful optimization!")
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
