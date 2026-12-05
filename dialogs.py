import math

import tkinter as tk
import tkinter.messagebox as ms
from tkinter import ttk


def number(name, label, initial, minimum=None, maximum=None, kind=float, width=18):
    return {
        "name": name,
        "label": label,
        "initial": initial,
        "minimum": minimum,
        "maximum": maximum,
        "kind": kind,
        "width": width,
    }


def choice(name, label, values, initial):
    return {
        "name": name,
        "label": label,
        "values": list(values),
        "initial": initial,
    }


def validate_parameters(fields, values, validate=None):
    errors = []
    for field in fields:
        name = field["name"]
        label = field.get("label", name)
        raw_value = values[name]
        if "values" in field:
            if raw_value not in field["values"]:
                errors.append(f"{label}: choose one of the available options.")
            continue
        try:
            value = field.get("kind", float)(raw_value)
        except (TypeError, ValueError):
            errors.append(f"{label}: enter a valid number.")
            continue
        try:
            finite = math.isfinite(float(value))
        except (TypeError, ValueError, OverflowError):
            finite = False
        if not finite:
            errors.append(f"{label}: enter a finite number.")
            continue
        minimum = field.get("minimum")
        maximum = field.get("maximum")
        if minimum is not None and value < minimum:
            errors.append(f"{label}: value must be at least {minimum}.")
        elif maximum is not None and value > maximum:
            errors.append(f"{label}: value must be at most {maximum}.")
        else:
            values[name] = value
    if not errors and validate is not None:
        message = validate(values)
        if message:
            errors.append(message)
    return errors


class ParameterDialog:
    def __init__(self, parent, title, prompt, fields, validate=None):
        self.parent = parent
        self.validate = validate
        self.fields = fields
        self.result = None
        self.variables = {}
        self.choice_maps = {}
        self.top = tk.Toplevel(parent)
        self.top.title(title)
        self.top.transient(parent)
        self.top.withdraw()
        self.top.resizable(True, True)
        self.top.protocol("WM_DELETE_WINDOW", self.cancel)

        container = ttk.Frame(self.top, padding=10)
        container.pack(fill=tk.BOTH, expand=True)
        if prompt:
            ttk.Label(container, text=prompt, wraplength=520, justify=tk.LEFT).pack(fill=tk.X, pady=(0, 10))

        canvas = tk.Canvas(container, height=min(520, 60 + 34 * len(fields)), highlightthickness=0)
        scrollbar = ttk.Scrollbar(container, orient=tk.VERTICAL, command=canvas.yview)
        form = ttk.Frame(canvas)
        form.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=form, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        for row, field in enumerate(fields):
            ttk.Label(form, text=field.get("label", field["name"])).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=3)
            variable = tk.StringVar()
            if "values" in field:
                choices = list(field["values"])
                mapping = {str(value): value for value in choices}
                self.choice_maps[field["name"]] = mapping
                initial = str(field.get("initial", choices[0]))
                variable.set(initial if initial in mapping else str(choices[0]))
                widget = ttk.Combobox(form, textvariable=variable, values=[str(value) for value in choices], state="readonly", width=field.get("width", 18))
            else:
                variable.set(str(field.get("initial", 0)))
                widget = ttk.Entry(form, textvariable=variable, width=field.get("width", 18))
            widget.grid(row=row, column=1, sticky="w", pady=3)
            self.variables[field["name"]] = variable

        button_frame = ttk.Frame(container)
        button_frame.pack(fill=tk.X, pady=(10, 0))
        ttk.Button(button_frame, text="OK", command=self.apply).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(button_frame, text="Cancel", command=self.cancel).pack(side=tk.RIGHT)
        self.top.bind("<Return>", lambda event: self.apply())
        self.top.bind("<Escape>", lambda event: self.cancel())

        self.top.update_idletasks()
        self.top.deiconify()
        self.top.lift()
        self.top.wait_visibility()
        self.top.grab_set()
        self.top.focus_force()

    def apply(self):
        values = {}
        for field in self.fields:
            name = field["name"]
            raw_value = self.variables[name].get()
            if "values" in field:
                values[name] = self.choice_maps[name].get(raw_value, raw_value)
            else:
                values[name] = raw_value
        errors = validate_parameters(self.fields, values, self.validate)
        if errors:
            ms.showerror(self.top.title(), "\n".join(errors), parent=self.top)
            return
        self.result = values
        self.top.destroy()

    def cancel(self):
        self.result = None
        self.top.destroy()


def ask_parameters(parent, title, prompt, fields, validate=None):
    dialog = ParameterDialog(parent, title, prompt, fields, validate)
    parent.wait_window(dialog.top)
    return dialog.result
