import tkinter as tk

from gui import QuadrupedRobotApi

if __name__ == "__main__":
    windows_number = int(input("How many windows (program instances) do you want to be created? "))
    roots = []
    apis = []
    for window in range(windows_number):
        roots.append(tk.Tk())
        apis.append(QuadrupedRobotApi(roots[window], window))
    for root in roots:
        root.mainloop()
