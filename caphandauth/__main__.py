"""Feature-vector enrollment and verification from the command line."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import sys
from pathlib import Path

import numpy as np

from .svm_profiles import ExtractorMismatchError, delete_profile, fit_profile, list_profiles, load_profile, save_profile


def _gamma(value: str) -> str | float:
    if value in {"scale", "auto"}:
        return value
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("gamma must be 'scale', 'auto' or a positive number") from error
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("gamma must be positive and finite")
    return number


def _read_features(path: str, delimiter: str) -> np.ndarray:
    try:
        data = np.loadtxt(path, delimiter=delimiter, ndmin=2, encoding="utf-8-sig")
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read numeric feature CSV {path}: {error}") from error
    if data.ndim != 2 or data.size == 0:
        raise ValueError(f"feature CSV {path} has no rows")
    return data


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m caphandauth",
        description="Enroll, verify, identify and revoke local one-class SVM profiles from numeric feature CSV files.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    enroll = commands.add_parser("enroll", help="train and save a user profile")
    enroll.add_argument("--user", required=True)
    enroll.add_argument("--extractor-id", required=True, help="identifier of the model and preprocessing used to create feature rows")
    enroll.add_argument("--features", required=True, help="numeric CSV; one extracted feature vector per row")
    enroll.add_argument("--profiles", default="profiles", help="local directory for enrollment profiles (default: ./profiles)")
    enroll.add_argument("--delimiter", choices=[",", ";"], default=",")
    enroll.add_argument("--kernel", choices=["linear", "poly", "rbf"], default="rbf")
    enroll.add_argument("--nu", type=float, default=0.1)
    enroll.add_argument("--gamma", type=_gamma, default="scale")
    enroll.add_argument("--degree", type=int, default=3)
    enroll.add_argument("--threshold", type=float, default=0.0)
    enroll.add_argument("--replace", action="store_true", help="replace an existing profile for the same user")

    verify = commands.add_parser("verify", help="score one or more feature rows against a saved profile")
    verify.add_argument("--user", required=True)
    verify.add_argument("--extractor-id", required=True)
    verify.add_argument("--features", required=True)
    verify.add_argument("--profiles", default="profiles")
    verify.add_argument("--delimiter", choices=[",", ";"], default=",")

    swipe = commands.add_parser("verify-swipe", help="return one decision for all feature rows from a single swipe")
    swipe.add_argument("--user", required=True)
    swipe.add_argument("--extractor-id", required=True)
    swipe.add_argument("--features", required=True, help="numeric CSV; one frame feature vector per row from one swipe")
    swipe.add_argument("--profiles", default="profiles")
    swipe.add_argument("--delimiter", choices=[",", ";"], default=",")
    swipe.add_argument("--min-frames", required=True, type=int, help="minimum number of frames in one swipe")
    swipe.add_argument("--min-pass-fraction", required=True, type=float, help="minimum fraction of frames meeting the saved threshold, above 0 and at most 1")

    identify = commands.add_parser("identify", help="find a unique enrolled user from one swipe")
    identify.add_argument("--extractor-id", required=True)
    identify.add_argument("--features", required=True, help="numeric CSV; one frame feature vector per row from one swipe")
    identify.add_argument("--profiles", default="profiles")
    identify.add_argument("--delimiter", choices=[",", ";"], default=",")
    identify.add_argument("--min-frames", required=True, type=int)
    identify.add_argument("--min-pass-fraction", required=True, type=float)

    calibrate = commands.add_parser("calibrate", help="set a profile threshold from held-out genuine and impostor features")
    calibrate.add_argument("--user", required=True)
    calibrate.add_argument("--extractor-id", required=True)
    calibrate.add_argument("--genuine", required=True, help="held-out genuine feature CSV")
    calibrate.add_argument("--impostor", required=True, help="impostor feature CSV")
    calibrate.add_argument("--profiles", default="profiles")
    calibrate.add_argument("--delimiter", choices=[",", ";"], default=",")
    calibrate.add_argument("--max-observed-far", required=True, type=float, help="maximum accepted fraction of supplied impostor rows, between 0 and 1")

    listing = commands.add_parser("list", help="list enrolled user IDs without exposing feature vectors")
    listing.add_argument("--profiles", default="profiles")

    delete = commands.add_parser("delete", help="remove one user's saved profile")
    delete.add_argument("--user", required=True)
    delete.add_argument("--profiles", default="profiles")

    swipe = commands.add_parser("inspect-swipe", help="inspect captured frames and optionally export lossless PNGs")
    swipe.add_argument("source", help="one image directory or CapImg Matrix CSV")
    swipe.add_argument("--width", type=int, help="CSV matrix width")
    swipe.add_argument("--height", type=int, help="CSV matrix height")
    swipe.add_argument("--export", help="new output directory for PNG frames and a manifest")
    swipe.add_argument("--drop-constant", action="store_true", help="omit constant frames from export only")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    exit_code = 0
    try:
        if args.command == "enroll":
            features = _read_features(args.features, args.delimiter)
            profile = fit_profile(
                args.user, args.extractor_id, features,
                kernel=args.kernel, nu=args.nu, gamma=args.gamma,
                degree=args.degree, threshold=args.threshold,
            )
            path = save_profile(args.profiles, profile, replace=args.replace)
            result = {"user_id": profile.user_id, "feature_count": profile.feature_count, "enrollment_rows": len(features), "profile": str(path)}
        elif args.command == "verify":
            profile = load_profile(args.profiles, args.user, extractor_id=args.extractor_id)
            features = _read_features(args.features, args.delimiter)
            scores = profile.scores(features)
            result = {
                "user_id": profile.user_id,
                "threshold": profile.threshold,
                "results": [
                    {"row": index, "score": float(score), "accepted": bool(score >= profile.threshold)}
                    for index, score in enumerate(scores, start=1)
                ],
            }
        elif args.command == "calibrate":
            from .calibration import calibrate_threshold

            if Path(args.genuine).resolve() == Path(args.impostor).resolve():
                raise ValueError("genuine and impostor validation files must differ")
            profile = load_profile(args.profiles, args.user, extractor_id=args.extractor_id)
            genuine = _read_features(args.genuine, args.delimiter)
            impostor = _read_features(args.impostor, args.delimiter)
            calibration = calibrate_threshold(
                profile.scores(genuine), profile.scores(impostor),
                max_observed_far=args.max_observed_far,
            )
            save_profile(args.profiles, replace(profile, threshold=calibration.threshold), replace=True)
            result = {"user_id": profile.user_id, **asdict(calibration)}
        elif args.command == "verify-swipe":
            from .swipe_verification import decide_swipe

            profile = load_profile(args.profiles, args.user, extractor_id=args.extractor_id)
            scores = profile.scores(_read_features(args.features, args.delimiter))
            decision = decide_swipe(
                scores, threshold=profile.threshold,
                minimum_frames=args.min_frames,
                minimum_pass_fraction=args.min_pass_fraction,
            )
            result = {"user_id": profile.user_id, "threshold": profile.threshold, **asdict(decision)}
            exit_code = 0 if decision.accepted else 1
        elif args.command == "identify":
            from .identification import identify_swipe

            features = _read_features(args.features, args.delimiter)
            profiles = []
            for user_id in list_profiles(args.profiles):
                try:
                    profiles.append(load_profile(args.profiles, user_id, extractor_id=args.extractor_id))
                except ExtractorMismatchError:
                    continue
            identification = identify_swipe(
                profiles, features, minimum_frames=args.min_frames,
                minimum_pass_fraction=args.min_pass_fraction,
            )
            result = asdict(identification)
            exit_code = 0 if identification.status == "identified" else 1
        elif args.command == "list":
            result = {"users": list_profiles(args.profiles)}
        elif args.command == "delete":
            delete_profile(args.profiles, args.user)
            result = {"deleted": args.user}
        else:
            from Utils.FrameInput import load_frames
            from .swipe_quality import export_frames, inspect_frames

            if (args.width is None) != (args.height is None):
                raise ValueError("provide both --width and --height for CSV input")
            if args.drop_constant and not args.export:
                raise ValueError("--drop-constant requires --export")
            shape = (args.width, args.height) if args.width is not None else None
            frames = load_frames(args.source, shape=shape)
            result = inspect_frames(frames)
            if args.export:
                manifest = export_frames(frames, args.export, drop_constant=args.drop_constant)
                result["export_directory"] = args.export
                result["exported_indices"] = manifest["exported_indices"]
    except (ValueError, FileNotFoundError, FileExistsError, OSError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(result, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
