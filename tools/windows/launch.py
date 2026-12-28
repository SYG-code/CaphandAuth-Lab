import sys
from pathlib import Path
import traceback


def check_installation():
    """Exercise the bundled preview and classifier through the desktop APIs."""
    from tempfile import TemporaryDirectory
    from time import monotonic, sleep
    import tkinter as tk

    from PIL import ImageTk

    from caphandauth.desktop import DesktopApp
    from caphandauth.feature_csv import import_features
    from caphandauth.svm_profiles import fit_profile, load_profile, save_profile

    with TemporaryDirectory() as directory:
        folder = Path(directory)
        root = tk.Tk()
        root.withdraw()
        try:
            app = DesktopApp(root, folder / "profiles")
            capture = folder / "capimg.csv"
            capture.write_text(
                'Matrix,Size\n"[0, 10, 20, 30, 40, 50]",6\n[7 7 7 7 7 7],6\n[7 7 7 7 7 7],6\n',
                encoding="utf-8",
            )
            page = app.capture_page
            page.source = capture
            page.width_text.set("3")
            page.height_text.set("2")
            page.read_selected()
            deadline = monotonic() + 10
            while app.busy and monotonic() < deadline:
                root.update()
                sleep(0.01)
            if app.busy or page.capture is None or page.flagged.get_children() != ("2", "3"):
                raise RuntimeError(f"Bundled capture import failed. {app.status.get()}")
            preview = ImageTk.PhotoImage(page.image, master=root)
            if (preview.width(), preview.height()) != (3, 2):
                raise RuntimeError("Bundled capture preview returned unexpected image dimensions.")

            features = folder / "enrollment.csv"
            features.write_text("0,0\n0.1,0\n0,0.1\n-0.1,0\n0,-0.1\n", encoding="utf-8")
            model = fit_profile("check", "internal", import_features(features))
            save_profile(folder / "profiles", model)
            model = load_profile(folder / "profiles", "check", extractor_id="internal")
            accepted, rejected = model.verify([[0.03, 0.02], [3, 3]])
            if not accepted or rejected:
                raise RuntimeError("Bundled SVM returned unexpected verification results.")
            root.update_idletasks()
        finally:
            root.destroy()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--check-installation":
        report = Path(sys.argv[2])
        try:
            check_installation()
        except Exception:
            report.write_text(traceback.format_exc(), encoding="utf-8")
            sys.exit(1)
        report.write_text("OK\n", encoding="utf-8")
    else:
        from caphandauth.desktop import main

        main()
