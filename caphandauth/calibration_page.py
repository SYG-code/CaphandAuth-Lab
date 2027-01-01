"""Preview and apply a saved SVM profile's threshold from held-out samples."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from .calibration import (
    ProfileCalibrationPreview, check_validation_files, preview_profile_calibration, save_profile_calibration,
)
from .desktop_widgets import FeatureFile
from .feature_csv import import_features
from .svm_profiles import load_profile


class CalibrationPage(ttk.Frame):
    def __init__(self, parent, run_task, show_status, on_saved):
        super().__init__(parent)
        self.run_task = run_task
        self.show_status = show_status
        self.on_saved = on_saved
        self.directory = None
        self.preview: ProfileCalibrationPreview | None = None
        self.user = tk.StringVar(master=self)
        self.max_percent = tk.StringVar(master=self, value="0")

        ttk.Label(
            self, text="从与注册时来源一致、未用于注册的特征样本中估算阈值。", wraplength=650,
        ).pack(anchor="w")
        options = ttk.Frame(self)
        options.pack(fill="x", pady=(8, 6))
        ttk.Label(options, text="档案").pack(side="left")
        self.profile_select = ttk.Combobox(options, textvariable=self.user, state="readonly", width=19)
        self.profile_select.pack(side="left", padx=(6, 16))
        ttk.Label(options, text="样本误受率上限（%）").pack(side="left")
        ttk.Entry(options, textvariable=self.max_percent, width=7).pack(side="left", padx=6)
        self.genuine_file = self._file_row("本人样本")
        self.impostor_file = self._file_row("非本人样本")

        actions = ttk.Frame(self)
        actions.pack(fill="x", pady=(10, 6))
        ttk.Button(actions, text="预览校准", command=self._calculate).pack(side="left")
        self.apply_button = ttk.Button(actions, text="保存新阈值…", command=self._confirm_save, state="disabled")
        self.apply_button.pack(side="left", padx=8)
        self.report = tk.StringVar(master=self)
        ttk.Label(self, textvariable=self.report, wraplength=650, justify="left").pack(anchor="w")
        ttk.Label(
            self,
            text="每一行应代表独立样本。误受和误拒仅统计这批样本，整次滑动需单独验证。",
            wraplength=650,
        ).pack(anchor="w", pady=(6, 0))
        self.user.trace_add("write", self._clear_preview)
        self.max_percent.trace_add("write", self._clear_preview)

    def _file_row(self, label):
        row = ttk.Frame(self)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text=label, width=13).pack(side="left")
        file = FeatureFile(row)
        file.pack(side="left", fill="x", expand=True)
        file.bind("<<FeatureSelected>>", self._clear_preview)
        return file

    def use_profiles(self, directory, users):
        self.directory = directory
        self.profile_select.configure(values=users)
        selected = self.user.get()
        self.user.set(selected if selected in users else (users[0] if users else ""))

    def _clear_preview(self, *_):
        self.preview = None
        self.report.set("")
        self.apply_button.state(["disabled"])

    def _calculate(self):
        self._clear_preview()
        user = self.user.get()
        genuine = self.genuine_file.path
        impostor = self.impostor_file.path
        directory = self.directory
        if not user or genuine is None or impostor is None:
            self.show_status("请选择档案，以及本人和非本人两份特征 CSV。")
            return
        try:
            maximum = float(self.max_percent.get()) / 100
        except ValueError:
            maximum = float("nan")
        if not 0 <= maximum <= 1:
            self.show_status("样本误受率上限应为 0 到 100 之间的百分数。")
            return

        def calculate():
            check_validation_files(genuine, impostor)
            profile = load_profile(directory, user, extractor_id=None)
            return preview_profile_calibration(
                profile, import_features(genuine), import_features(impostor), max_observed_far=maximum,
            )

        self.run_task("正在比较当前阈值和建议阈值…", calculate, self._show_preview)

    def _show_preview(self, preview: ProfileCalibrationPreview):
        self.preview = preview
        current = preview.profile
        result = preview.result
        self.report.set(
            f"当前阈值 {current.threshold:.12g}，建议阈值 {result.threshold:.12g}\n"
            f"非本人被接受（误受，{result.impostor_count} 行）  {preview.current_far:.2%} → {result.observed_far:.2%}\n"
            f"本人被拒绝（误拒，{result.genuine_count} 行）  {preview.current_frr:.2%} → {result.observed_frr:.2%}"
        )
        self.apply_button.state(["!disabled"])
        self.show_status(f"已预览档案 {current.user_id}。特征来源为 {current.extractor_id}。")

    def _confirm_save(self):
        preview = self.preview
        if preview and messagebox.askyesno(
            "保存新阈值", f"确定为档案 {preview.profile.user_id} 保存建议阈值？后续验证将使用它。",
            parent=self, default="no",
        ):
            self._save()

    def _save(self):
        preview, directory = self.preview, self.directory
        if preview is None:
            return
        self._clear_preview()

        def done(_):
            self.on_saved()
            self.show_status(f"档案 {preview.profile.user_id} 已保存新阈值，后续验证将使用它。")

        self.run_task("正在写入新阈值…", lambda: save_profile_calibration(directory, preview), done)
