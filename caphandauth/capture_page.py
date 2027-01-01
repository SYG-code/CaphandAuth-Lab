"""Desktop page for opening and checking CapImg captures."""

from __future__ import annotations

import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageTk

from .capture_import import DEFAULT_CAPTURE_SHAPE, Capture, export_capture, load_capture, load_image_capture


class CapturePage(ttk.Frame):
    def __init__(self, parent, run_task, show_status):
        super().__init__(parent)
        self.run_task = run_task
        self.show_status = show_status
        self.source: Path | None = None
        self.source_is_directory = False
        self.capture: Capture | None = None
        self.last_export: Path | None = None
        self.index = 0
        self.photo = None
        self.image = None

        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="选择 CapImg CSV…", command=self.choose_file).pack(side="left")
        ttk.Button(toolbar, text="打开图像文件夹…", command=self.choose_directory).pack(side="left", padx=(6, 0))
        self.reload = ttk.Button(toolbar, text="重新读取", command=self.read_selected, state="disabled")
        self.reload.pack(side="right")
        width, height = DEFAULT_CAPTURE_SHAPE
        self.width_text = tk.StringVar(master=self, value=str(width))
        self.height_text = tk.StringVar(master=self, value=str(height))
        dimensions = ttk.Frame(toolbar)
        dimensions.pack(side="right", padx=12)
        self.dimension_entries = []
        for label, value in (("宽", self.width_text), ("高", self.height_text)):
            ttk.Label(dimensions, text=label).pack(side="left", padx=(8, 4))
            entry = ttk.Entry(dimensions, textvariable=value, width=5)
            entry.pack(side="left")
            self.dimension_entries.append(entry)

        self.filename = ttk.Label(self, text="打开采集 APP 导出的 CSV 或一组手掌帧图像。", wraplength=620)
        self.filename.pack(anchor="w", pady=(9, 6))

        content = ttk.Frame(self)
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=1)
        content.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(content, background="#202933", highlightthickness=0, width=310, height=210)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.image_id = self.canvas.create_image(0, 0)
        self.empty_id = self.canvas.create_text(0, 0, fill="#e5ebf2", text="导入后预览采集帧")
        self.canvas.bind("<Configure>", self.draw)

        checks = ttk.LabelFrame(content, text="采集检查", padding=10)
        checks.grid(row=0, column=1, sticky="nsew", padx=(12, 0))
        self.summary = ttk.Label(checks, text="等待导入", wraplength=204)
        self.summary.pack(anchor="w", pady=(0, 8))
        table = ttk.Frame(checks)
        table.pack(fill="both", expand=True)
        self.flagged = ttk.Treeview(table, columns=("frame", "finding"), show="headings", height=5)
        self.flagged.heading("frame", text="帧号")
        self.flagged.heading("finding", text="已标记的现象")
        self.flagged.column("frame", width=48, stretch=False, anchor="center")
        self.flagged.column("finding", width=150, stretch=True)
        self.flagged.configure(selectmode="browse")
        self.flagged.bind("<<TreeviewSelect>>", self.choose_flagged_frame)
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.flagged.yview)
        self.flagged.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.flagged.pack(side="left", fill="both", expand=True)

        navigation = ttk.Frame(self)
        navigation.pack(fill="x", pady=(8, 0))
        self.previous = ttk.Button(navigation, text="上一帧", state="disabled", command=lambda: self.step(-1))
        self.previous.pack(side="left")
        self.next = ttk.Button(navigation, text="下一帧", state="disabled", command=lambda: self.step(1))
        self.next.pack(side="left", padx=(6, 12))
        self.frame_info = ttk.Label(navigation)
        self.frame_info.pack(side="left")

        export = ttk.Frame(self)
        export.pack(fill="x", pady=(8, 0))
        self.export_button = ttk.Button(export, text="导出 PNG…", command=self.choose_export, state="disabled")
        self.export_button.pack(side="left")
        self.drop_constant = tk.BooleanVar(master=self)
        ttk.Checkbutton(export, text="跳过恒定帧", variable=self.drop_constant).pack(side="left", padx=8)
        self.open_export = ttk.Button(export, text="打开导出文件夹", command=self.open_export_folder, state="disabled")
        if os.name == "nt":
            self.open_export.pack(side="left")
        ttk.Label(self, text="原始采集可在这里预览和检查。注册与验证仍需提取后的特征。").pack(
            anchor="w", pady=(7, 0),
        )

    def choose_file(self):
        selected = filedialog.askopenfilename(
            parent=self, title="选择 CapImg 导出的原始文件", filetypes=[("CSV 文件", "*.csv")],
        )
        if selected:
            self.select_source(Path(selected), is_directory=False)

    def choose_directory(self):
        selected = filedialog.askdirectory(parent=self, title="选择手掌帧图像文件夹", mustexist=True)
        if selected:
            self.select_source(Path(selected), is_directory=True)

    def select_source(self, source: Path, *, is_directory: bool):
        self.source = source
        self.source_is_directory = is_directory
        self.filename.configure(text=self.source.name)
        self.reload.state(["!disabled"])
        for entry in self.dimension_entries:
            entry.state(["disabled"] if is_directory else ["!disabled"])
        self._clear_preview()
        self.read_selected()

    def read_selected(self):
        if self.source is None:
            return
        source = self.source
        if self.source_is_directory:
            def load():
                return load_image_capture(source)
        else:
            try:
                shape = int(self.width_text.get()), int(self.height_text.get())
                if min(shape) <= 0:
                    raise ValueError
            except ValueError:
                self.show_status("请输入正整数表示采集宽度和高度，再点击「重新读取」。")
                return

            def load():
                return load_capture(source, shape)

        self._clear_preview()
        self.run_task("正在读取并检查采集帧…", load, self._show_capture)

    def _clear_preview(self):
        self.capture = None
        self.image = self.photo = None
        self.canvas.itemconfigure(self.image_id, image="")
        self.canvas.itemconfigure(self.empty_id, state="normal")
        self.summary.configure(text="等待采集数据")
        self.flagged.delete(*self.flagged.get_children())
        self.frame_info.configure(text="")
        self.previous.state(["disabled"])
        self.next.state(["disabled"])
        self.last_export = None
        self.export_button.state(["disabled"])
        self.open_export.state(["disabled"])

    def _show_capture(self, capture: Capture):
        self.capture = capture
        report = capture.report
        constant = len(report["constant_frames"])
        repeated = len(report["repeated_frames"])
        self.summary.configure(text=(
            f'{report["frame_count"]} 帧，{report["width"]} × {report["height"]}\n'
            f"恒定帧 {constant} · 与上一帧相同 {repeated}"
        ))
        for frame in report["frames"]:
            labels = self._frame_flags(frame)
            if labels:
                self.flagged.insert("", "end", iid=str(frame["index"]), values=(frame["index"], labels))
        self._show_frame(0)
        self.export_button.state(["!disabled"])
        self.show_status(f"检查完成。{constant} 帧灰度恒定，{repeated} 帧与上一帧相同。")

    def choose_export(self):
        capture = self.capture
        if capture is None:
            return
        selected = filedialog.askdirectory(
            parent=self, title="选择存放导出结果的文件夹", initialdir=capture.source.parent, mustexist=True,
        )
        if not selected:
            return
        drop_constant = self.drop_constant.get()

        def done(result):
            destination, count = result
            self.last_export = destination
            self.open_export.state(["!disabled"])
            self.show_status(f"已导出 {count} 张 PNG 和检查清单。保存位置：{destination}")

        self.run_task("正在导出图像和检查清单…",
                      lambda: export_capture(capture, Path(selected), drop_constant=drop_constant), done)

    def open_export_folder(self):
        if self.last_export is not None and os.name == "nt":
            try:
                os.startfile(self.last_export)
            except OSError:
                self.show_status(f"无法打开目录。上次导出位置：{self.last_export}")

    @staticmethod
    def _frame_flags(frame) -> str:
        findings = []
        if frame["constant"]:
            findings.append("灰度恒定")
        if frame["same_as_previous"]:
            findings.append("与上一帧相同")
        return "、".join(findings)

    def step(self, offset: int):
        if self.capture and 0 <= self.index + offset < len(self.capture.frames):
            self._show_frame(self.index + offset)

    def choose_flagged_frame(self, _event=None):
        selection = self.flagged.selection()
        if self.capture and selection:
            index = int(selection[0]) - 1
            if index != self.index:
                self._show_frame(index)

    def _show_frame(self, index: int):
        self.index = index
        count = len(self.capture.frames)
        self.image = Image.fromarray(self.capture.frames[index])
        detail = self._frame_flags(self.capture.report["frames"][index])
        caption = f"第 {index + 1} / {count} 帧"
        self.frame_info.configure(text=f"{caption} · {detail}" if detail else caption)
        self.previous.state(["disabled"] if index == 0 else ["!disabled"])
        self.next.state(["disabled"] if index == count - 1 else ["!disabled"])
        row = str(index + 1)
        selection = self.flagged.selection()
        if self.flagged.exists(row):
            if selection != (row,):
                self.flagged.selection_set(row)
            self.flagged.see(row)
        elif selection:
            self.flagged.selection_remove(*selection)
        self.draw()

    def draw(self, _event=None):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        center = (width // 2, height // 2)
        self.canvas.coords(self.empty_id, *center)
        if self.image is None or min(width, height) <= 1:
            return
        scale = min(width / self.image.width, height / self.image.height)
        size = max(1, round(self.image.width * scale)), max(1, round(self.image.height * scale))
        resampling = Image.Resampling.NEAREST if scale >= 1 else Image.Resampling.LANCZOS
        self.photo = ImageTk.PhotoImage(self.image.resize(size, resampling), master=self.canvas)
        self.canvas.coords(self.image_id, *center)
        self.canvas.itemconfigure(self.image_id, image=self.photo)
        self.canvas.itemconfigure(self.empty_id, state="hidden")
