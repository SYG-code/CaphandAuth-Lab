"""Preview synthetic frames or one local swipe without loading inference models."""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from Utils.FrameInput import load_frames


def synthetic_frames() -> list[np.ndarray]:
    """Generate a moving grayscale pattern at the sensor's example resolution."""
    y, x = np.ogrid[:49, :37]
    frames = []
    for center in range(7, 30, 2):
        distance = ((x - center) / 10) ** 2 + ((y - 24) / 17) ** 2
        frames.append(np.clip(255 * (1 - distance), 0, 255).astype(np.uint8))
    return frames


class FramePreview(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, padding=20)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        toolbar = ttk.Frame(self)
        toolbar.grid(row=0, column=0, sticky="ew")
        ttk.Label(toolbar, text="输入帧预览", font=("TkDefaultFont", 16, "bold")).pack(side="left")
        ttk.Button(toolbar, text="选择图像目录…", command=self.choose_directory).pack(side="right")
        ttk.Button(toolbar, text="合成示例", command=self.show_example).pack(side="right", padx=8)

        self.source = ttk.Label(self, wraplength=600)
        self.source.grid(row=1, column=0, sticky="w", pady=12)
        self.canvas = tk.Canvas(self, background="#202933", highlightthickness=0)
        self.canvas.grid(row=2, column=0, sticky="nsew")
        self.image_id = self.canvas.create_image(0, 0)
        self.canvas.bind("<Configure>", self.draw)

        controls = ttk.Frame(self)
        controls.grid(row=3, column=0, pady=(16, 0))
        self.previous = ttk.Button(controls, text="上一帧", command=lambda: self.step(-1))
        self.previous.pack(side="left")
        self.info = ttk.Label(controls, anchor="center", width=32)
        self.info.pack(side="left", padx=8)
        self.next = ttk.Button(controls, text="下一帧", command=lambda: self.step(1))
        self.next.pack(side="left")
        self.show_example()

    def show_example(self):
        self.show_sequence("合成示例 · 移动灰度光斑", synthetic_frames())

    def choose_directory(self):
        directory = filedialog.askdirectory(parent=self, title="选择一次滑动的图像目录", mustexist=True)
        if not directory:
            return
        try:
            frames = load_frames(directory)
        except (OSError, ValueError) as exc:
            messagebox.showerror(
                "读取图像序列失败",
                f"请选择包含同尺寸、可解码图像的目录。\n\n{exc}",
                parent=self,
            )
            return
        self.show_sequence(directory, frames)

    def show_sequence(self, source, frames):
        self.source.configure(text=source)
        self.frames = frames
        self.index = 0
        self.display_frame()

    def step(self, offset):
        target = self.index + offset
        if 0 <= target < len(self.frames):
            self.index = target
            self.display_frame()

    def display_frame(self):
        count = len(self.frames)
        self.image = Image.fromarray(self.frames[self.index])
        width, height = self.image.size
        self.info.configure(text=f"第 {self.index + 1} / {count} 帧    ·    {width} × {height} 像素")
        self.previous.configure(state="disabled" if self.index == 0 else "normal")
        self.next.configure(state="disabled" if self.index == count - 1 else "normal")
        self.draw()

    def draw(self, event=None):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if width <= 1 or height <= 1:
            return
        scale = min(width / self.image.width, height / self.image.height)
        size = (max(1, round(self.image.width * scale)), max(1, round(self.image.height * scale)))
        # Keep individual sensor cells visible when enlarging low-resolution frames.
        resample = Image.Resampling.NEAREST if scale >= 1 else Image.Resampling.LANCZOS
        self.photo = ImageTk.PhotoImage(self.image.resize(size, resample), master=self.canvas)
        self.canvas.coords(self.image_id, width // 2, height // 2)
        self.canvas.itemconfigure(self.image_id, image=self.photo)


def main():
    root = tk.Tk()
    root.title("CaphandAuth · 输入帧预览")
    root.geometry("800x640")
    root.minsize(540, 380)
    FramePreview(root).pack(fill="both", expand=True)
    root.mainloop()
