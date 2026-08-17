from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import messagebox, ttk


class RegionSelector(tk.Toplevel):
    def __init__(
        self,
        parent: tk.Misc,
        image_path: str | Path,
        initial_region: tuple[float, float, float, float],
        on_confirm: Callable[[tuple[float, float, float, float]], None],
        allow_fullscreen: bool = False,
    ) -> None:
        super().__init__(parent)
        self.title("框选画面字幕区域")
        self.configure(bg="#f4f7f7")
        self.resizable(False, False)
        self.transient(parent)
        self.on_confirm = on_confirm
        self.allow_fullscreen = allow_fullscreen
        self.start: tuple[int, int] | None = None
        self.region = initial_region

        original = tk.PhotoImage(file=str(image_path))
        divisor = max(1, (max(original.width(), original.height()) + 999) // 1000)
        self.image = original.subsample(divisor, divisor) if divisor > 1 else original
        self.image_width = self.image.width()
        self.image_height = self.image.height()

        header = tk.Frame(self, bg="#f4f7f7", padx=20, pady=16)
        header.pack(fill="x")
        tk.Label(
            header,
            text="框选字幕区域",
            font=("Microsoft YaHei UI", 14, "bold"),
            fg="#173f3b",
            bg="#f4f7f7",
        ).pack(side="left")
        tk.Label(
            header,
            text=(
                "整屏随机文字模式：可保留整个画面"
                if allow_fullscreen
                else "只框字幕文字，不要框整幅画面"
            ),
            font=("Microsoft YaHei UI", 9),
            fg="#617572",
            bg="#f4f7f7",
        ).pack(side="right")

        self.canvas = tk.Canvas(
            self,
            width=self.image_width,
            height=self.image_height,
            borderwidth=0,
            highlightthickness=1,
            highlightbackground="#c8d6d4",
            cursor="crosshair",
        )
        self.canvas.pack(padx=20)
        self.canvas.create_image(0, 0, anchor="nw", image=self.image)
        self.rectangle = self.canvas.create_rectangle(
            *self._region_to_pixels(initial_region),
            outline="#f97316",
            width=3,
        )
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._release)

        footer = tk.Frame(self, bg="#f4f7f7", padx=20, pady=16)
        footer.pack(fill="x")
        ttk.Button(footer, text="取消", command=self.destroy).pack(side="right", padx=(8, 0))
        ttk.Button(
            footer,
            text="应用区域",
            style="Accent.TButton",
            command=self._confirm,
        ).pack(side="right")

        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.grab_set()
        self.update_idletasks()
        x = parent.winfo_rootx() + max(0, (parent.winfo_width() - self.winfo_width()) // 2)
        y = parent.winfo_rooty() + max(0, (parent.winfo_height() - self.winfo_height()) // 2)
        self.geometry(f"+{x}+{y}")

    def _clamp(self, value: int, limit: int) -> int:
        return max(0, min(limit, value))

    def _region_to_pixels(
        self, region: tuple[float, float, float, float]
    ) -> tuple[int, int, int, int]:
        x, y, width, height = region
        return (
            round(x * self.image_width),
            round(y * self.image_height),
            round((x + width) * self.image_width),
            round((y + height) * self.image_height),
        )

    def _press(self, event: tk.Event) -> None:
        self.start = (
            self._clamp(event.x, self.image_width),
            self._clamp(event.y, self.image_height),
        )
        self.canvas.coords(self.rectangle, *self.start, *self.start)

    def _drag(self, event: tk.Event) -> None:
        if self.start is None:
            return
        current = (
            self._clamp(event.x, self.image_width),
            self._clamp(event.y, self.image_height),
        )
        self.canvas.coords(self.rectangle, *self.start, *current)

    def _release(self, event: tk.Event) -> None:
        if self.start is None:
            return
        end = (
            self._clamp(event.x, self.image_width),
            self._clamp(event.y, self.image_height),
        )
        x1, x2 = sorted((self.start[0], end[0]))
        y1, y2 = sorted((self.start[1], end[1]))
        if x2 - x1 >= 10 and y2 - y1 >= 10:
            self.region = (
                x1 / self.image_width,
                y1 / self.image_height,
                (x2 - x1) / self.image_width,
                (y2 - y1) / self.image_height,
            )
        else:
            self.canvas.coords(self.rectangle, *self._region_to_pixels(self.region))
        self.start = None

    def _confirm(self) -> None:
        _, _, width, height = self.region
        if not self.allow_fullscreen and (height > 0.55 or width * height > 0.55):
            messagebox.showwarning(
                "字幕区域过大",
                "当前区域覆盖了大部分画面，会把背景纹理识别成乱码。\n\n"
                "请只框住字幕实际出现的窄条区域。",
                parent=self,
            )
            return
        self.on_confirm(self.region)
        self.destroy()
