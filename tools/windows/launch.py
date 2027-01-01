import sys
from pathlib import Path
import traceback


def check_installation():
    """Exercise the bundled preview and classifier through the desktop APIs."""
    from tempfile import TemporaryDirectory
    from time import monotonic, sleep
    import tkinter as tk

    from PIL import ImageTk

    from caphandauth.capture_import import export_capture
    from caphandauth.desktop import DesktopApp
    from caphandauth.feature_csv import import_features
    from caphandauth.profile_backup import read_profile_backup
    from caphandauth.svm_profiles import fit_profile, load_profile, save_profile

    if getattr(sys, "frozen", False):
        bundle = Path(__file__).resolve().parent
        if not (bundle / "docs" / "windows.md").is_file() or not (bundle / "Third-party notices").is_dir():
            raise RuntimeError("The package is missing its user guide or dependency notices.")

    with TemporaryDirectory() as directory:
        folder = Path(directory)
        root = tk.Tk()
        root.withdraw()
        try:
            app = DesktopApp(root, folder / "profiles")

            def wait_for_desktop():
                deadline = monotonic() + 10
                while app.busy and monotonic() < deadline:
                    root.update()
                    sleep(0.01)
                if app.busy:
                    raise RuntimeError(f"Desktop operation did not complete. {app.status.get()}")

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
            wait_for_desktop()
            if page.capture is None or page.flagged.get_children() != ("2", "3"):
                raise RuntimeError(f"Bundled capture import failed. {app.status.get()}")
            preview = ImageTk.PhotoImage(page.image, master=root)
            if (preview.width(), preview.height()) != (3, 2):
                raise RuntimeError("Bundled capture preview returned unexpected image dimensions.")
            exported, count = export_capture(page.capture, folder, drop_constant=True)
            if count != 1 or not (exported / "frame_0001.png").is_file() or not (exported / "manifest.json").is_file():
                raise RuntimeError("Bundled PNG export did not preserve the expected frame and report.")

            features = folder / "enrollment.csv"
            features.write_text("0,0\n0.1,0\n0,0.1\n-0.1,0\n0,-0.1\n", encoding="utf-8")
            model = fit_profile("check", "internal", import_features(features))
            save_profile(folder / "profiles", model)
            model = load_profile(folder / "profiles", "check", extractor_id="internal")
            accepted, rejected = model.verify([[0.03, 0.02], [3, 3]])
            if not accepted or rejected:
                raise RuntimeError("Bundled SVM returned unexpected verification results.")
            swipe = folder / "attempt.csv"
            swipe.write_text("0.03,0.02\n" * 3, encoding="utf-8")
            app.verify_file.path = swipe
            app._identify()
            wait_for_desktop()
            if "check" not in app.verify_result.get():
                raise RuntimeError(f"Bundled profile lookup failed. {app.status.get()}")

            negatives = folder / "other-user.csv"
            negatives.write_text("3;3\n", encoding="utf-8")
            app.refresh_profiles()
            calibration = app.calibration_page
            calibration.genuine_file.path = swipe
            calibration.impostor_file.path = negatives
            calibration._calculate()
            wait_for_desktop()
            proposal = calibration.preview
            if proposal is None or load_profile(folder / "profiles", "check", extractor_id=None).threshold != model.threshold:
                raise RuntimeError(f"Bundled calibration preview failed. {app.status.get()}")
            calibration._save()
            wait_for_desktop()
            saved = load_profile(folder / "profiles", "check", extractor_id=None)
            if saved.threshold != proposal.result.threshold or saved.threshold == model.threshold:
                raise RuntimeError(f"Bundled calibration did not persist the proposed threshold. {app.status.get()}")

            path = folder / "export.caphandbackup"
            app.backup_panel._backup_to(path)
            wait_for_desktop()
            if not path.is_file():
                raise RuntimeError(f"Bundled profile backup failed. {app.status.get()}")
            restored_directory = folder / "restored-profiles"
            app.profile_directory = restored_directory
            app.refresh_profiles()
            app.backup_panel._restore(read_profile_backup(path), restored_directory)
            wait_for_desktop()
            restored = load_profile(restored_directory, "check", extractor_id="internal")
            if restored.threshold != saved.threshold or app.verify_user.get() != "check":
                raise RuntimeError(f"Bundled profile restore did not preserve the calibrated profile. {app.status.get()}")
            app._verify()
            wait_for_desktop()
            if "3 / 3" not in app.verify_result.get():
                raise RuntimeError(f"Bundled verification did not use the restored profile. {app.status.get()}")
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
