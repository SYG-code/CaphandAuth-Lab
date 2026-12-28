"""Preview synthetic frames or one local swipe without loading inference models."""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from Utils.FrameInput import load_frames
from app.demo import WINDOW_SIZE, center_crops, mean_frames
from app.preflight import model_issues
from caphandauth.swipe_quality import inspect_frames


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
        self.rowconfigure(4, weight=1)

        toolbar = ttk.Frame(self)
        toolbar.grid(row=0, column=0, sticky="ew")
        ttk.Label(toolbar, text="序列预览", font=("TkDefaultFont", 16, "bold")).pack(side="left")
        ttk.Button(toolbar, text="选择图像目录…", command=self.choose_directory).pack(side="right")
        ttk.Button(toolbar, text="合成示例", command=self.show_example).pack(side="right", padx=8)

        self.source = ttk.Label(self, wraplength=600)
        self.source.grid(row=1, column=0, sticky="w", pady=12)
        stages = ttk.Frame(self)
        stages.grid(row=2, column=0, sticky="ew")
        self.run = ttk.Button(stages, text="运行 CPU 演示", command=self.run_demo)
        self.run.pack(side="left", padx=(0, 12))
        self.details = ttk.Button(stages, text="模型详情", command=self.show_model_details)
        self.pending_check = None
        self.stage = tk.IntVar(master=self, value=0)
        self.tabs = []
        for index, name in enumerate(("输入帧", "裁剪帧", "聚合帧")):
            tab = ttk.Radiobutton(
                stages, text=name, variable=self.stage, value=index, command=self.display_frame
            )
            tab.pack(side="left", padx=6)
            self.tabs.append(tab)
        self.status = ttk.Label(self, wraplength=480)
        self.status.grid(row=3, column=0, sticky="w", pady=10)

        self.canvas = tk.Canvas(self, background="#202933", highlightthickness=0)
        self.canvas.grid(row=4, column=0, sticky="nsew")
        self.image_id = self.canvas.create_image(0, 0)
        self.canvas.bind("<Configure>", self.draw)

        controls = ttk.Frame(self)
        controls.grid(row=5, column=0, pady=(16, 0))
        self.previous = ttk.Button(controls, text="上一帧", command=lambda: self.step(-1))
        self.previous.pack(side="left")
        self.info = ttk.Label(controls, anchor="center", width=32)
        self.info.pack(side="left", padx=8)
        self.next = ttk.Button(controls, text="下一帧", command=lambda: self.step(1))
        self.next.pack(side="left")
        self.show_example()

    def show_example(self):
        self.show_sequence("合成示例 · 移动灰度光斑", synthetic_frames(), synthetic=True)

    def choose_directory(self):
        directory = filedialog.askdirectory(parent=self, title="选择一次滑动的图像目录", mustexist=True)
        if not directory:
            return
        previous_status = self.status["text"]
        self.status.configure(text=f"正在读取图像序列…\n{directory}")
        self.update_idletasks()
        try:
            frames = load_frames(directory)
        except (OSError, ValueError) as exc:
            self.status.configure(text=previous_status)
            messagebox.showerror(
                "读取图像序列失败",
                f"请选择包含同尺寸、可解码图像的目录。\n\n{exc}",
                parent=self,
            )
            return
        self.show_sequence(directory, frames)

    def cancel_checks(self):
        if self.pending_check is not None:
            self.after_cancel(self.pending_check)
            self.pending_check = None

    def destroy(self):
        self.cancel_checks()
        super().destroy()

    def show_sequence(self, source, frames, *, synthetic=False):
        self.cancel_checks()
        self.quality = None
        self.issues = []
        self.details.pack_forget()
        self.source.configure(text=source)
        self.frames = frames
        self.outputs = [frames]
        self.stage.set(0)
        self.run.configure(state="normal" if synthetic else "disabled")
        for tab in self.tabs[1:]:
            tab.configure(state="disabled")
        status = "合成输入已就绪 · 等待裁剪和聚合" if synthetic else f"已读取 {len(frames)} 帧 · 正在检查帧质量…"
        self.status.configure(text=status)
        self.index = 0
        self.display_frame()
        if not synthetic:
            self.pending_check = self.after_idle(self.inspect_sequence)

    def inspect_sequence(self):
        self.pending_check = None
        try:
            self.quality = inspect_frames(self.frames)
        except ValueError as exc:
            self.status.configure(text=f"帧检查失败：{exc}\n已跳过模型预检和认证。")
            return
        self.status.configure(text="帧检查完成 · 正在预检模型文件…")
        self.pending_check = self.after_idle(self.check_models)

    def check_models(self):
        self.pending_check = None
        self.issues = model_issues()
        self.details.pack(side="right")
        self.display_quality()

    def show_model_details(self):
        report = "\n\n".join(self.issues) or "指定的模型文件和默认缓存均已找到。"
        messagebox.showinfo(
            "模型文件预检",
            f"{report}\n\n仅预检本地文件，未验证权重兼容性。未加载模型或执行认证。",
            parent=self,
        )

    def display_quality(self):
        frame = self.quality["frames"][self.index]
        flags = []
        if frame["constant"]:
            flags.append("恒定帧")
        if frame["same_as_previous"]:
            flags.append("与上一帧相同")
        models = "模型预检发现问题，请查看模型详情" if self.issues else "模型文件预检通过"
        self.status.configure(text=(
            f"帧检查完成 · 恒定帧 {len(self.quality['constant_frames'])} 张"
            f" · 相邻重复帧 {len(self.quality['repeated_frames'])} 张\n"
            f"当前帧灰度 {frame['min']}–{frame['max']}    {' · '.join(flags)}\n"
            f"{models} · 未执行认证"
        ))

    def run_demo(self):
        if self.run.instate(["disabled"]):
            return
        crops = center_crops(self.frames)
        self.outputs = [self.frames, crops, mean_frames(crops)]
        for tab in self.tabs[1:]:
            tab.configure(state="normal")
        self.stage.set(2)
        self.display_frame()

    def step(self, offset):
        target = self.index + offset
        if 0 <= target < len(self.frames):
            self.index = target
            self.display_frame()

    def display_frame(self):
        count = len(self.frames)
        if self.quality is not None and self.pending_check is None:
            self.display_quality()
        elif len(self.outputs) > 1:
            end = min(self.index + WINDOW_SIZE, count)
            window = f"第 {self.index + 1} 至 {end} 帧" if end > self.index + 1 else f"第 {end} 帧"
            self.status.configure(text=(
                "CPU 演示 · 已完成裁剪和聚合 · 未执行认证\n"
                "测试替身：固定中心裁剪代替检测和跟踪，跳过对齐，用灰度均值代替超分辨率。\n"
                f"聚合范围：{window}"
            ))
        self.image = Image.fromarray(self.outputs[self.stage.get()][self.index])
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
    root.title("CaphandAuth · 序列预览与 CPU 演示")
    root.geometry("800x640")
    root.minsize(540, 380)
    FramePreview(root).pack(fill="both", expand=True)
    root.mainloop()
