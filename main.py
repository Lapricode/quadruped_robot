"""Launch the primary Pygame quadruped robot application."""

from gui import QuadrupedRobotApi


def main():
    app = QuadrupedRobotApi()
    app.run()


if __name__ == "__main__":
    main()
