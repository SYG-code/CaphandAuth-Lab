"""File selection shared by the desktop feature workflows."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk


class FeatureFile(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.path: Path | None = None
        self.label = tk.StringVar(master=self, value="尚未选择文件")
        ttk.Button(self, text="选择特征 CSV…", command=self._choose).pack(side="left")
        ttk.Label(self, textvariable=self.label, wraplength=500).pack(side="left", padx=12)

    def _choose(self):
        selected = filedialog.askopenfilename(
            parent=self, title="选择提取后的手掌特征 CSV", filetypes=[("CSV 文件", "*.csv")],
        )
        if selected:
            self.path = Path(selected)
            self.label.set(self.path.name)
            self.event_generate("<<FeatureSelected>>")
