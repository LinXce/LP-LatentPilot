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
        print(askdirectory(parent=window, title=f"LP Canvas · 授权{LABELS[sys.argv[1]]}目录", mustexist=True))
    finally:
        window.destroy()


if __name__ == "__main__":
    main()
