import sys
from pathlib import Path
import traceback


def check_installation():
    """Exercise the two bundled dependencies through the desktop's normal APIs."""
    from tempfile import TemporaryDirectory
    import tkinter as tk

    from caphandauth.desktop import DesktopApp
    from caphandauth.feature_csv import import_features
    from caphandauth.svm_profiles import fit_profile, load_profile, save_profile

    with TemporaryDirectory() as directory:
        folder = Path(directory)
        root = tk.Tk()
        root.withdraw()
        try:
            DesktopApp(root, folder / "profiles")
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
