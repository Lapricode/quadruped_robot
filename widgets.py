import tkinter as tk


class GaitButton:
    press_colors = ["red", "yellow", "brown", "magenta"]
    unpress_colors = ["#000077", "#0000ff"]
    highlight_color = "white"
    enter_button_state = "highlight"
    continuous_paint_state = "mark"
    background_offset = 3

    def __init__(self, grid_background, width, height, foot_index, time_index, cycle_index):
        self.grid_background = grid_background
        self.width = width
        self.height = height
        self.foot_index = foot_index
        self.time_index = time_index
        self.cycle_index = cycle_index
        self.control_highlight = 0
        self.gait_button_is_pressed = False

    def set_button_on_grid(self, row, column):
        tag = f"button{self.cycle_index}_{self.foot_index}_{self.time_index}"
        self.button = self.grid_background.create_rectangle([
            column * self.width + GaitButton.background_offset,
            row * self.height + GaitButton.background_offset,
            (column + 1) * self.width + GaitButton.background_offset,
            (row + 1) * self.height + GaitButton.background_offset,
        ], width=1, fill=GaitButton.unpress_colors[self.cycle_index % 2], outline="black", tags=tag)
        self.grid_background.tag_bind(tag, "<Button-1>", self.press_button)
        self.grid_background.tag_bind(tag, "<Button-2>", self.change_continuous_paint_state)
        self.grid_background.tag_bind(tag, "<Button-3>", self.change_enter_button_mode)
        self.grid_background.tag_bind(tag, "<Enter>", self.highlight_button_paint_continuously)
        self.grid_background.tag_bind(tag, "<Leave>", self.unhighlight_button)

    def change_enter_button_mode(self, event=None):
        if GaitButton.enter_button_state == "highlight":
            GaitButton.enter_button_state = "paint"
        elif GaitButton.enter_button_state == "paint":
            GaitButton.enter_button_state = "highlight"

    def change_continuous_paint_state(self, event=None):
        if GaitButton.continuous_paint_state == "mark":
            GaitButton.continuous_paint_state = "erase"
        elif GaitButton.continuous_paint_state == "erase":
            GaitButton.continuous_paint_state = "mark"

    def highlight_button_paint_continuously(self, event=None):
        if GaitButton.enter_button_state == "highlight":
            self.grid_background.itemconfigure(self.button, fill=GaitButton.highlight_color)
        if GaitButton.enter_button_state == "paint":
            if GaitButton.continuous_paint_state == "mark":
                if not self.gait_button_is_pressed:
                    self.press_button()
            elif GaitButton.continuous_paint_state == "erase":
                if self.gait_button_is_pressed:
                    self.press_button()

    def unhighlight_button(self, event=None):
        try:
            if self.control_highlight == 0:
                self.grid_background.itemconfigure(self.button, fill=GaitButton.unpress_colors[self.cycle_index % 2])
            elif self.control_highlight == 1:
                self.grid_background.itemconfigure(self.button, fill=GaitButton.press_colors[self.foot_index])
        except tk.TclError:
            pass

    def press_button(self, event=None):
        if self.gait_button_is_pressed:
            self.grid_background.itemconfigure(self.button, fill=GaitButton.unpress_colors[self.cycle_index % 2])
            self.control_highlight = 0
        else:
            self.grid_background.itemconfigure(self.button, fill=GaitButton.press_colors[self.foot_index])
            self.control_highlight = 1
        self.gait_button_is_pressed = not self.gait_button_is_pressed


class MenuButton:
    def __init__(self, background, text, font, fg, bg, x, y, command):
        self.button = tk.Label(master=background, text=text, font=font, fg=fg, bg=bg)
        self.button.place(x=x, y=y, anchor="center")
        self.button.bind("<Enter>", lambda event, button=self.button: button.configure(font="{} {} bold".format(button["font"].split(" ")[0], int(button["font"].split(" ")[1]) + 10)))
        self.button.bind("<Leave>", lambda event, button=self.button, original=font: button.configure(font=original))
        self.button.bind("<Button-1>", lambda event: command(event))


class MenuLabel:
    def __init__(self, background, text, font, fg, bg, x, y):
        self.label = tk.Label(master=background, text=text, font=font, fg=fg, bg=bg)
        self.label.place(x=x, y=y, anchor="center")


GaitButtonAlias = GaitButton
menu_button = MenuButton
menu_label = MenuLabel
gait_button = GaitButton
