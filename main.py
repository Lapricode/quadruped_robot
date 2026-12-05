from gui import QuadrupedRobotApi


if __name__ == "__main__":
    try:
        count = int(input("How many windows (program instances) do you want to be created? "))
    except Exception:
        count = 1
    count = max(1, min(4, count))
    for instance in range(count):
        app = QuadrupedRobotApi(instance=instance)
        app.run()
