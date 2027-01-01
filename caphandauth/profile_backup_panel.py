"""Backup and restore controls for the desktop's profile management page."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from .profile_backup import (
    BACKUP_EXTENSION, ProfileBackup, conflicting_profiles, create_profile_backup, read_profile_backup,
    restore_profile_backup,
)


_BACKUP_FILES = [("CaphandAuth 档案备份", f"*{BACKUP_EXTENSION}")]


class ProfileBackupPanel(ttk.LabelFrame):
    def __init__(self, parent, run_task, show_status, get_directory, refresh):
        super().__init__(parent, text="备份与恢复", padding=10)
        self.run_task = run_task
        self.show_status = show_status
        self.get_directory = get_directory
        self.refresh = refresh
        actions = ttk.Frame(self)
        actions.pack(fill="x")
        self.backup_button = ttk.Button(actions, text="备份全部档案…", command=self.choose_backup)
        self.backup_button.pack(side="left")
        ttk.Button(actions, text="恢复档案…", command=self.choose_restore).pack(side="left", padx=8)
        ttk.Label(
            self, text="备份含生物特征模板和校准阈值，请私下保管。", wraplength=590,
        ).pack(anchor="w", pady=(6, 0))

    def refresh_available(self, users):
        self.backup_button.state(["!disabled"] if users else ["disabled"])

    def choose_backup(self):
        name = datetime.now().strftime("CaphandAuth-%Y%m%d-%H%M%S") + BACKUP_EXTENSION
        destination = filedialog.asksaveasfilename(
            parent=self, title="保存档案备份", initialfile=name, defaultextension=BACKUP_EXTENSION,
            filetypes=_BACKUP_FILES,
        )
        if destination:
            self._backup_to(Path(destination))

    def _backup_to(self, destination: Path):
        directory = self.get_directory()

        def done(count):
            self.show_status(f"已备份 {count} 个档案。保存位置：{destination}")

        self.run_task("正在备份档案和阈值…", lambda: create_profile_backup(directory, destination), done)

    def choose_restore(self):
        source = filedialog.askopenfilename(
            parent=self, title="选择档案备份文件", filetypes=_BACKUP_FILES + [("所有文件", "*.*")],
        )
        if source:
            self._preview(Path(source))

    def _preview(self, source: Path):
        directory = self.get_directory()

        def read():
            backup = read_profile_backup(source)
            return backup, conflicting_profiles(backup, directory)

        def done(result):
            backup, conflicts = result
            self.show_status("备份已检查。确认后才会导入档案。")
            RestoreDialog(
                self, source, directory, backup, conflicts,
                lambda: self._restore(backup, directory),
            )

        self.run_task("正在检查备份并查找同名档案…", read, done)

    def _restore(self, backup: ProfileBackup, directory: Path):
        def done(result):
            self.refresh()
            self.show_status(f"恢复完成。已导入 {len(result.restored)} 个，跳过同名档案 {len(result.skipped)} 个。")

        self.run_task(
            "正在恢复档案…", lambda: restore_profile_backup(backup, directory), done, on_error=self.refresh,
        )


class RestoreDialog(tk.Toplevel):
    def __init__(self, parent, source: Path, directory: Path, backup: ProfileBackup, conflicts, confirm):
        super().__init__(parent)
        self.title("预览档案恢复")
        self.transient(parent.winfo_toplevel())
        self.minsize(610, 320)
        contents = ttk.Frame(self, padding=12)
        contents.pack(fill="both", expand=True)
        ttk.Label(contents, text=f"备份文件：{source.name}", wraplength=625).pack(anchor="w")
        ttk.Label(contents, text=f"恢复位置：{directory}", wraplength=625).pack(anchor="w", pady=(3, 8))
        count = len(backup.entries) - len(conflicts)
        ttk.Label(contents, text=f"将导入 {count} 个档案，保留并跳过 {len(conflicts)} 个同名档案。").pack(anchor="w")
        table = ttk.Frame(contents)
        table.pack(fill="both", expand=True, pady=8)
        self.entries = ttk.Treeview(
            table, columns=("user", "source", "threshold", "action"), show="headings", height=8, selectmode="none",
        )
        for key, title, width in (
            ("user", "档案", 155), ("source", "特征来源", 175),
            ("threshold", "保存的阈值", 135), ("action", "恢复操作", 110),
        ):
            self.entries.heading(key, text=title)
            self.entries.column(key, width=width)
        skip = set(conflicts)
        for entry in backup.entries:
            action = "保留现有" if entry.user_id in skip else "导入"
            self.entries.insert("", "end", values=(entry.user_id, entry.extractor_id, f"{entry.threshold:.12g}", action))
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.entries.yview)
        self.entries.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.entries.pack(side="left", fill="both", expand=True)
        actions = ttk.Frame(contents)
        actions.pack(fill="x")

        def dismiss():
            self.destroy()
            parent.show_status("已取消恢复。")

        cancel = ttk.Button(actions, text="取消", command=dismiss)
        cancel.pack(side="right")

        def commit():
            self.destroy()
            confirm()

        self.confirm_button = ttk.Button(actions, text="确认恢复", command=commit)
        self.confirm_button.pack(side="right", padx=8)
        if not count:
            self.confirm_button.state(["disabled"])
        self.bind("<Escape>", lambda _: dismiss())
        self.protocol("WM_DELETE_WINDOW", dismiss)

        def focus_dialog(_event=None):
            if self.winfo_viewable():
                self.grab_set()
                cancel.focus_set()

        self.bind("<Map>", focus_dialog)
