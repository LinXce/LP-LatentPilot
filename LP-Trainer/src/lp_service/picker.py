"""On-demand native directory picker. Never launched from an imported graph."""

import sys

from .resources import LABELS


def main():
    import tkinter as tk
    from tkinter.filedialog import askdirectory

    window = tk.Tk()
    window.withdraw()
    try:
        window.attributes("-topmost", True)
        role = sys.argv[1]
        action = "选择工作流存储目录" if role == "workflows" else f"授权{LABELS[role]}目录"
        print(askdirectory(parent=window, title=f"LP Canvas · {action}", mustexist=True))
    finally:
        window.destroy()


if __name__ == "__main__":
    main()
