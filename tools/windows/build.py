"""Build and check the portable Windows x64 desktop executable."""

import argparse
from importlib.metadata import distributions
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tkinter


ROOT = Path(__file__).resolve().parents[2]
APP = "CaphandAuth"


def copy_notices(bundle):
    notices = bundle / "Third-party notices"
    notices.mkdir(exist_ok=True)
    for distribution in distributions():
        for file in distribution.files or ():
            filename = file.name.lower()
            if not file.parts[0].endswith(".dist-info") or not filename.startswith(("license", "licence", "notice", "copying")):
                continue
            source = distribution.locate_file(file)
            if source.is_file():
                target = notices / file
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)

    base = Path(sys.base_prefix)
    for filename in ("LICENSE.txt", "LICENSE_PYTHON.txt"):
        if (base / filename).is_file():
            shutil.copy2(base / filename, notices / "Python.txt")
            break
    tcl_version = tkinter.Tcl().eval("info patchlevel")
    conda_tcl_notices = (base / "pkgs").glob(
        f"tk-{tcl_version}-*/info/licenses/tcl{tcl_version}/license.terms"
    )
    tcl_sources = (base / "tcl/tcl8.6/license.terms", base / "Library/lib/tcl8.6/license.terms", *conda_tcl_notices)
    if tcl_version == "8.6.14":
        tcl_sources += (ROOT / "third_party" / "Tcl-LICENSE.txt",)
    for label, sources in (
        ("Tcl", tcl_sources),
        ("Tk", (base / "tcl/tk8.6/license.terms", base / "Library/lib/tk8.6/license.terms")),
    ):
        for source in sources:
            if source.is_file():
                shutil.copy2(source, notices / f"{label}.txt")
                break


def check_executable(executable, work):
    environment = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "TCL_LIBRARY", "TK_LIBRARY"):
        environment.pop(key, None)
    environment["PATH"] = str(Path(os.environ["SystemRoot"]) / "System32")
    with TemporaryDirectory(prefix="test-portable-", dir=work) as directory:
        isolated = Path(directory)
        if executable.parent == ROOT / "dist":
            executable = Path(shutil.copy2(executable, isolated / executable.name))
        report = isolated / "installation-check.txt"
        check = subprocess.run(
            [str(executable), "--check-installation", str(report)],
            cwd=isolated, env=environment, timeout=90,
        )
        details = report.read_text(encoding="utf-8") if report.is_file() else "No installation-check report was created."
        if check.returncode != 0 or details.strip() != "OK":
            raise SystemExit(details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable-zip", action="store_true", help="build the directory-style ZIP instead of one EXE")
    options = parser.parse_args()
    if sys.platform != "win32" or platform.machine().upper() not in {"AMD64", "X86_64"} or sys.maxsize <= 2**32:
        raise SystemExit("Build on Windows with 64-bit x86 Python.")
    output = ROOT / "dist"
    mode = "onedir" if options.portable_zip else "onefile"
    work = ROOT / "build" / "windows" / mode
    work.mkdir(parents=True, exist_ok=True)
    guide = ROOT / "docs" / "windows.md"
    with TemporaryDirectory(prefix="runtime-notices-", dir=work) as directory:
        assets = Path(directory)
        copy_notices(assets)
        subprocess.run(
            [
                sys.executable, "-m", "PyInstaller",
                "--name", APP, f"--{mode}", "--windowed", "--icon", "NONE", "--noupx", "--noconfirm",
                "--paths", str(ROOT), "--distpath", str(output),
                "--workpath", str(work), "--specpath", str(work),
                "--add-data", f"{guide}:docs",
                "--add-data", f"{assets / 'Third-party notices'}:Third-party notices",
                str(ROOT / "tools" / "windows" / "launch.py"),
            ],
            cwd=ROOT, check=True,
        )
    bundle = output / APP if options.portable_zip else output
    executable = bundle / f"{APP}.exe"
    check_executable(executable, work)
    if options.portable_zip:
        shutil.copy2(guide, bundle / "使用说明.md")
        print(shutil.make_archive(str(output / f"{APP}-Windows-x64"), "zip", output, APP))
    else:
        print(executable)


if __name__ == "__main__":
    main()
