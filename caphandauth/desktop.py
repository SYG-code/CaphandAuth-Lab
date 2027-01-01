"""Local desktop interface for registering and verifying palm feature files."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, font, messagebox, ttk

from Utils.Resources import PipelinePaths, check_resources

from .calibration_page import CalibrationPage
from .capture_import import CaptureError
from .capture_page import CapturePage
from .desktop_widgets import FeatureFile
from .feature_csv import FeatureImportError, import_features
from .identification import identify_saved_swipe
from .profile_backup import ProfileBackupError
from .profile_backup_panel import ProfileBackupPanel
from .svm_profiles import ProfileChangedError, delete_profile, fit_profile, list_profiles, load_profile, save_profile
from .swipe_verification import decide_swipe


def default_profile_directory() -> Path:
    local_data = os.environ.get("LOCALAPPDATA")
    if local_data:
        return Path(local_data) / "CaphandAuth" / "profiles"
    return Path.home() / ".caphandauth" / "profiles"


def friendly_error(error: Exception) -> str:
    if isinstance(error, (CaptureError, FeatureImportError, ProfileBackupError)):
        return str(error)
    if isinstance(error, ProfileChangedError):
        return "档案在预览后发生了变化。请刷新档案列表并重新预览。"
    if isinstance(error, FileExistsError):
        return "这个档案名称已存在。请换一个名称，或在档案管理中处理旧档案。"
    if isinstance(error, FileNotFoundError):
        return "档案已不存在。请刷新档案列表后重试。"
    if isinstance(error, OSError):
        return "无法读取或写入档案。请检查档案目录的读写权限，并重试。"
    detail = str(error)
    translations = {
        "user_id must": "档案名称请使用 1–64 个英文字母、数字、点、下划线或短横线，开头须为字母或数字。",
        "extractor_id must": "请填写特征来源名称，最多 128 个字符。",
        "enrollment needs": "注册需要至少两行特征，请选择包含多帧的特征文件。",
        "feature dimension mismatch": "特征列数与档案不一致。请使用与注册时相同的提取器和预处理。",
        "no profiles for this extractor": "没有找到对应来源的档案。请先注册，或核对填写的特征来源。",
        "profiles must use the same feature extractor": "档案有多个特征来源。请填入本次特征文件对应的来源，再查找档案。",
        "genuine and impostor validation files must differ": "本人和非本人样本请选择不同的特征文件。",
    }
    for prefix, message in translations.items():
        if detail.startswith(prefix):
            return message
    return "处理失败。请检查特征文件和档案是否完整。"


class DesktopApp:
    def __init__(self, root: tk.Tk, profile_directory: Path | None = None):
        self.root = root
        self.profile_directory = profile_directory or default_profile_directory()
        self.pending: Queue = Queue()
        self.busy = False
        self.controls: list[ttk.Widget] = []

        root.title("CaphandAuth · 手掌认证")
        root.geometry("820x620")
        root.minsize(720, 590)
        root.protocol("WM_DELETE_WINDOW", self._close)
        self._build_menu()

        heading = font.nametofont("TkDefaultFont").copy()
        heading.configure(size=21, weight="bold")
        self.heading_font = heading
        shell = ttk.Frame(root, padding=(24, 20))
        shell.pack(fill="both", expand=True)
        ttk.Label(shell, text="手掌认证", font=heading).pack(anchor="w")
        ttk.Label(
            shell, text="在本机预览 CapImg 采集文件、注册档案和验证滑动。",
        ).pack(anchor="w", pady=(6, 16))

        tabs = ttk.Notebook(shell)
        tabs.pack(fill="both", expand=True)
        self.capture_page = CapturePage(self._tab(tabs, "采集文件"), self._run, self._show_status)
        self.capture_page.pack(fill="both", expand=True)
        self._build_enrollment(self._tab(tabs, "注册手掌"))
        self._build_verification(self._tab(tabs, "验证滑动"))
        self.calibration_page = CalibrationPage(
            self._tab(tabs, "校准档案"), self._run, self._show_status, lambda: self.verify_result.set(""),
        )
        self.calibration_page.pack(fill="both", expand=True)
        self._build_profiles(self._tab(tabs, "档案管理"))
        self._register_controls(tabs)

        ttk.Separator(shell).pack(fill="x", pady=(12, 8))
        self.status = tk.StringVar(value="可以先打开 CapImg 导出的原始 CSV。")
        ttk.Label(shell, textvariable=self.status, wraplength=650).pack(anchor="w")
        self.refresh_profiles()

    def _build_menu(self):
        menu = tk.Menu(self.root)
        tools = tk.Menu(menu, tearoff=False)
        tools.add_command(label="检查原模型文件…", command=self._check_models)
        menu.add_cascade(label="工具", menu=tools)
        help_menu = tk.Menu(menu, tearoff=False)
        help_menu.add_command(label="使用说明", command=self._show_guide)
        if os.name == "nt":
            help_menu.add_command(label="第三方许可", command=self._show_notices)
        menu.add_cascade(label="帮助", menu=help_menu)
        self.root.config(menu=menu)

    def _check_models(self):
        if self.busy:
            return
        folder = filedialog.askdirectory(parent=self.root, title="选择原项目模型文件夹", mustexist=True)
        if not folder:
            return
        try:
            check_resources(PipelinePaths(model_dir=folder), stage="authentication")
        except FileNotFoundError as error:
            messagebox.showwarning(
                "模型文件检查", "以下原模型文件需要补齐或更换为实际权重：\n\n" + str(error),
                parent=self.root,
            )
        else:
            messagebox.showinfo("模型文件检查", "五个所需模型文件均可读取。", parent=self.root)

    def _show_guide(self):
        path = Path(__file__).resolve().parents[1] / "docs" / "windows.md"
        try:
            guide = path.read_text(encoding="utf-8")
        except OSError:
            messagebox.showerror("使用说明", "无法打开随包附带的说明文件。", parent=self.root)
            return
        window = tk.Toplevel(self.root)
        window.title("CaphandAuth 使用说明")
        window.geometry("690x480")
        window.transient(self.root)
        scroll = ttk.Scrollbar(window)
        scroll.pack(side="right", fill="y")
        text = tk.Text(window, wrap="word", padx=12, pady=12, yscrollcommand=scroll.set)
        scroll.config(command=text.yview)
        text.pack(fill="both", expand=True)
        text.insert("1.0", guide)
        text.configure(state="disabled")

    def _show_notices(self):
        root = Path(__file__).resolve().parents[1]
        directory = root / "Third-party notices"
        try:
            os.startfile(directory if directory.is_dir() else root / "third_party")
        except OSError:
            messagebox.showerror("第三方许可", "无法打开随包附带的许可文件。", parent=self.root)

    @staticmethod
    def _tab(tabs, title):
        frame = ttk.Frame(tabs, padding=18)
        tabs.add(frame, text=title)
        return frame

    def _register_controls(self, container):
        for widget in container.winfo_children():
            if isinstance(widget, (ttk.Entry, ttk.Button, ttk.Combobox, ttk.Checkbutton)):
                self.controls.append(widget)
            self._register_controls(widget)

    @staticmethod
    def _field(parent, label, value):
        ttk.Label(parent, text=label).pack(anchor="w", pady=(12, 4))
        ttk.Entry(parent, textvariable=value, width=36).pack(anchor="w")

    def _build_enrollment(self, page):
        self.enroll_name = tk.StringVar()
        self.extractor = tk.StringVar()
        ttk.Label(page, text="注册文件须包含同一人的至少两行手掌特征。").pack(anchor="w")
        self._field(page, "档案名称（例 alice）", self.enroll_name)
        self._field(page, "特征来源（例原模型的版本名称）", self.extractor)
        self.enroll_file = FeatureFile(page)
        self.enroll_file.pack(fill="x", pady=14)
        ttk.Button(page, text="创建档案", command=self._enroll).pack(anchor="w")

    def _build_verification(self, page):
        self.verify_result = tk.StringVar()
        ttk.Label(page, text="导入一次滑动的特征文件后，可以验证指定档案或查找匹配档案。").pack(anchor="w")
        ttk.Label(page, text="档案").pack(anchor="w", pady=(10, 4))
        self.verify_user = ttk.Combobox(page, state="readonly", width=32)
        self.verify_user.pack(anchor="w")
        self.verify_user.bind("<<ComboboxSelected>>", lambda _: self.verify_result.set(""))
        self.verify_file = FeatureFile(page)
        self.verify_file.pack(fill="x", pady=10)
        self.verify_file.bind("<<FeatureSelected>>", lambda _: self.verify_result.set(""))
        ttk.Label(page, text="请使用与注册时相同来源和格式的特征。").pack(anchor="w", pady=(0, 8))

        policy = ttk.LabelFrame(page, text="判定条件", padding=(10, 7))
        policy.pack(fill="x", pady=(0, 10))
        self.min_frames = tk.StringVar(value="3")
        self.min_percent = tk.StringVar(value="60")
        for column, (label, value) in enumerate((
            ("最低帧数", self.min_frames), ("最低通过比例（%）", self.min_percent),
        )):
            ttk.Label(policy, text=label).grid(row=0, column=column * 2, padx=(0, 6))
            ttk.Entry(policy, textvariable=value, width=7).grid(row=0, column=column * 2 + 1, padx=(0, 14))
            value.trace_add("write", lambda *_: self.verify_result.set(""))

        self.search_extractor = tk.StringVar()
        ttk.Label(policy, text="查找用的特征来源").grid(row=1, column=0, sticky="w", pady=(7, 0))
        ttk.Entry(policy, textvariable=self.search_extractor, width=28).grid(
            row=1, column=1, columnspan=3, sticky="w", pady=(7, 0),
        )
        ttk.Label(policy, text="只有一种来源时可留空").grid(row=1, column=4, sticky="w", pady=(7, 0))
        self.search_extractor.trace_add("write", lambda *_: self.verify_result.set(""))
        actions = ttk.Frame(page)
        actions.pack(fill="x")
        ttk.Button(actions, text="验证这次滑动", command=self._verify).pack(side="left")
        ttk.Button(actions, text="查找匹配档案", command=self._identify).pack(side="left", padx=(8, 0))
        ttk.Label(page, textvariable=self.verify_result, wraplength=620).pack(anchor="w", pady=10)

    def _build_profiles(self, page):
        self.folder = tk.StringVar(value=str(self.profile_directory))
        ttk.Label(page, text="档案保存位置").pack(anchor="w")
        ttk.Label(page, textvariable=self.folder, wraplength=620).pack(anchor="w", pady=(4, 10))
        actions = ttk.Frame(page)
        actions.pack(fill="x")
        ttk.Button(actions, text="切换档案文件夹…", command=self._choose_folder).pack(side="left")
        ttk.Button(actions, text="刷新", command=self.refresh_profiles).pack(side="left", padx=8)
        ttk.Label(page, text="已注册档案").pack(anchor="w", pady=(14, 4))
        self.manage_user = ttk.Combobox(page, state="readonly", width=32)
        self.manage_user.pack(anchor="w")
        ttk.Button(page, text="删除所选档案…", command=self._delete).pack(anchor="w", pady=10)
        self.backup_panel = ProfileBackupPanel(
            page, self._run, self._show_status, lambda: self.profile_directory, self._refresh_after_restore,
        )
        self.backup_panel.pack(fill="x", pady=(4, 0))

    def _refresh_after_restore(self):
        self.verify_result.set("")
        self.refresh_profiles()

    def _choose_folder(self):
        selection = filedialog.askdirectory(parent=self.root, title="切换到已有档案文件夹")
        if selection:
            self.profile_directory = Path(selection)
            self.folder.set(selection)
            self.status.set("已切换档案目录。本次启动期间创建的档案保存到这里。")
            self.verify_result.set("")
            self.refresh_profiles()

    def refresh_profiles(self):
        try:
            users = list_profiles(self.profile_directory)
        except OSError as error:
            self.status.set(friendly_error(error))
            users = []
        for picker in (self.verify_user, self.manage_user):
            selection = picker.get()
            picker.configure(values=users)
            picker.set(selection if selection in users else (users[0] if users else ""))
        self.calibration_page.use_profiles(self.profile_directory, users)
        self.backup_panel.refresh_available(users)

    def _show_status(self, text):
        self.status.set(text)

    def _run(self, label, work: Callable, done: Callable, *, on_error: Callable | None = None):
        if self.busy:
            return
        self.busy = True
        self.status.set(label)
        suspended = [control for control in self.controls if not control.instate(["disabled"])]
        for control in suspended:
            control.state(["disabled"])

        def task():
            try:
                self.pending.put((True, work()))
            except Exception as error:
                self.pending.put((False, error))

        Thread(target=task, daemon=True).start()
        self.root.after(40, self._poll, done, suspended, on_error)

    def _poll(self, done, suspended, on_error):
        try:
            succeeded, result = self.pending.get_nowait()
        except Empty:
            self.root.after(40, self._poll, done, suspended, on_error)
            return
        self.busy = False
        for control in suspended:
            control.state(["!disabled"])
        if succeeded:
            done(result)
        else:
            if on_error is not None:
                on_error()
            self.status.set(friendly_error(result))

    def _enroll(self):
        user = self.enroll_name.get().strip()
        extractor = self.extractor.get().strip()
        path = self.enroll_file.path
        directory = self.profile_directory
        if not user or not extractor or path is None:
            self.status.set("请填写档案名称和特征来源，然后选择注册文件。")
            return

        def work():
            profile = fit_profile(user, extractor, import_features(path))
            return save_profile(directory, profile)

        def done(_):
            self.refresh_profiles()
            self.verify_user.set(user)
            self.verify_result.set("")
            self.status.set(f"档案 {user} 已创建。可以切换到「验证滑动」。")

        self._run("正在创建档案…", work, done)

    def _verification_policy(self):
        try:
            minimum = int(self.min_frames.get())
            percent = float(self.min_percent.get())
            if minimum < 1 or not 0 < percent <= 100:
                raise ValueError
        except ValueError:
            self.status.set("最低帧数须为正整数，通过比例须大于 0 且不超过 100。")
            return None
        return minimum, percent / 100

    def _verify(self):
        self.verify_result.set("")
        user = self.verify_user.get()
        path = self.verify_file.path
        directory = self.profile_directory
        if not user or path is None:
            self.status.set("请选择已注册档案和本次滑动的特征 CSV。")
            return
        policy = self._verification_policy()
        if policy is None:
            return
        minimum, fraction = policy

        def work():
            profile = load_profile(directory, user, extractor_id=None)
            scores = profile.scores(import_features(path))
            decision = decide_swipe(scores, threshold=profile.threshold,
                                    minimum_frames=minimum, minimum_pass_fraction=fraction)
            return profile.extractor_id, decision

        def done(result):
            extractor, decision = result
            outcome = "验证通过" if decision.accepted else "验证未通过"
            if decision.reason == "insufficient_frames":
                outcome = "验证未通过，采集帧数不足"
            self.verify_result.set(f"{outcome}。{decision.passed_frames} / {decision.frame_count} 帧通过。")
            self.status.set(f"已完成档案 {user} 的滑动验证。档案特征来源为 {extractor}。")

        self._run("正在验证滑动…", work, done)

    def _identify(self):
        self.verify_result.set("")
        path = self.verify_file.path
        if path is None:
            self.status.set("请选择本次滑动的特征 CSV。")
            return
        policy = self._verification_policy()
        if policy is None:
            return
        minimum, fraction = policy
        extractor = self.search_extractor.get().strip() or None
        directory = self.profile_directory

        def work():
            return identify_saved_swipe(
                directory, import_features(path), extractor_id=extractor,
                minimum_frames=minimum, minimum_pass_fraction=fraction,
            )

        def done(result):
            messages = {
                "identified": f"唯一匹配档案：{result.matched_user_id}",
                "no_match": "没有匹配档案。",
                "ambiguous": f"{result.candidate_count} 个档案通过，无法确定唯一匹配。",
                "insufficient_frames": f"采集帧数不足。读到 {result.frame_count} 帧，至少需要 {minimum} 帧。",
            }
            self.verify_result.set(messages[result.status])
            self.status.set(f"已查找 {result.profile_count} 个档案。")

        self._run("正在查找匹配档案…", work, done)

    def _delete(self):
        user = self.manage_user.get()
        directory = self.profile_directory
        if not user:
            self.status.set("请先选择要删除的档案。")
            return
        if not messagebox.askyesno(
            "删除档案", f"删除档案 {user} 后，需要重新注册才能继续验证。确定删除？",
            parent=self.root, default="no",
        ):
            return

        def done(_):
            self.refresh_profiles()
            self.verify_result.set("")
            self.status.set(f"已删除档案 {user}。")

        self._run("正在删除档案…", lambda: delete_profile(directory, user), done)

    def _close(self):
        if self.busy:
            self.status.set("请等当前操作完成后再关闭窗口。")
        else:
            self.root.destroy()


def main():
    root = tk.Tk()
    DesktopApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
