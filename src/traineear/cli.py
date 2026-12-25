"""Command line: ``traineear track | synth | label | eval``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from . import pituitary, synthetic
from .endovis import find_recordings
from .evaluate import evaluate
from .report import to_markdown, write_report
from .session import discover_sessions, find_video, read_camera, read_video, write_session
from .track import DEFAULT_METHOD, LEARNED_METHODS, METHODS, build_tracker


def _cmd_track(args: argparse.Namespace) -> int:
    """Live or file tracking with an overlay (replaces the original scripts)."""
    source = args.source
    frames = read_camera(int(source)) if source.isdigit() else read_video(source)
    tracker = build_tracker(args.method, include_gold=args.gold, checkpoint=args.checkpoint)

    writer = None
    trail: list[tuple[int, int]] = []
    prev_t = None
    try:
        for frame in frames:
            dt = 0.0 if prev_t is None else frame.t - prev_t
            prev_t = frame.t
            tip = tracker.step(frame.image, dt)
            view = frame.image
            if tip is not None:
                x, y = int(round(tip[0])), int(round(tip[1]))
                cv2.circle(view, (x, y), 5, (0, 255, 0), -1)
                cv2.line(view, (x - 30, y), (x + 30, y), (0, 0, 255), 2)
                if args.trail:
                    trail.append((x, y))
            for a, b in zip(trail, trail[1:]):
                cv2.line(view, a, b, (255, 0, 0), 2)

            if args.save:
                if writer is None:
                    h, w = view.shape[:2]
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                writer.write(view)
            if not args.no_display:
                cv2.imshow("TrainEEAr tool tracker", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
    return 0


def _cmd_synth(args: argparse.Namespace) -> int:
    out = Path(args.out)
    for cfg in synthetic.default_suite(n_frames=args.frames, seed=args.seed):
        write_session(
            out / cfg.name,
            synthetic.frames(cfg),
            synthetic.labels(cfg).values(),
            cfg.fps,
            {"synthetic": True, "description": cfg.description, "seed": cfg.seed},
        )
        print(f"wrote {out / cfg.name}")
    return 0


def _cmd_label(args: argparse.Namespace) -> int:
    from .label import run_labeller

    target = Path(args.session)
    video = find_video(target) if target.is_dir() else target
    run_labeller(video, video.parent / "labels.csv", step=args.every)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    if args.synthetic:
        sessions = [synthetic.session(c) for c in synthetic.default_suite(args.frames, args.seed)]
    elif args.endovis15 or args.endovis15_test:
        recordings = find_recordings(args.endovis15, args.endovis15_test)
        sessions = [r.session() for r in recordings]
    elif args.pituitary:
        sessions = [r.session(args.stride) for r in pituitary.find_recordings(args.pituitary)]
    else:
        sessions = discover_sessions(args.data)
        if not sessions:
            print(f"no sessions with labels.csv under {args.data}")
            return 1
    methods = list(args.methods or METHODS)
    checkpoint_for = None
    if args.learned:
        if not (args.endovis15 or args.endovis15_test or args.pituitary):
            print("--learned needs --endovis15 or --pituitary: its checkpoints are per held-out group")
            return 1
        from .learned import held_out_checkpoint

        if args.methods is None:
            methods += LEARNED_METHODS
        checkpoint_for = lambda s: held_out_checkpoint(
            args.learned, s.meta.get("held_out_group") or s.meta["surgery"]
        )
    elif any(m in LEARNED_METHODS for m in methods):
        print("learned methods need --learned DIR with the trained checkpoints")
        return 1
    result = evaluate(sessions, methods, tolerance_px=args.tolerance, checkpoint_for=checkpoint_for)
    out = write_report(result, args.out)
    print(to_markdown(result))
    print(f"report written to {out}/")
    return 0


def _cmd_grade(args: argparse.Namespace) -> int:
    """K-03 and K-08 on the phantom dataset, from annotations and from the tracker."""
    from . import agreement, grading

    thresholds_path = Path(args.thresholds)
    if not thresholds_path.exists():
        print(f"no thresholds file at {thresholds_path}: every result needs review")
    thresholds = grading.load_thresholds(thresholds_path if thresholds_path.exists() else None)
    cache, out = Path(args.tracks), Path(args.out)
    methods = ("learned", "learned+kf")
    cases = []
    for rec in pituitary.find_recordings(args.pituitary):
        paths = {m: cache / f"{rec.name}.{m}.csv" for m in ("annotation", *methods)}
        if not paths["annotation"].exists():
            grading.save_track(paths["annotation"], grading.annotation_track(rec))
        if not all(paths[m].exists() for m in methods):
            from .learned import held_out_checkpoint

            print(f"tracking {rec.name}")
            checkpoint = held_out_checkpoint(args.learned, rec.fold)
            for m, track in grading.tracker_tracks(rec, checkpoint, args.stride).items():
                grading.save_track(paths[m], track)
        reference = grading.load_track(paths["annotation"])
        case = agreement.Case(rec.name, rec.experience, rec.scores["total_mOSATS"])
        case.metrics[agreement.REFERENCE] = grading.metrics_of(reference)
        for m in methods:
            full = grading.load_track(paths[m])
            same_frames = full.at_frames(reference.frame, reference.step_s)
            case.metrics[f"{m}, annotated frames"] = grading.metrics_of(same_frames)
            case.metrics[f"{m}, every frame tracked"] = grading.metrics_of(full)
            if m == args.report_method:
                result = grading.case_result(full, thresholds)
                (out / "cases").mkdir(parents=True, exist_ok=True)
                (out / "cases" / f"{rec.name}.json").write_text(json.dumps(result, indent=2) + "\n")
        cases.append(case)
    notes = [
        "Each case is tracked by a model that was not trained on its surgeon.",
        f"`annotated frames`: the tracker's output on the frames that are annotated "
        f"(one every {reference.step_s:g} s). `every frame tracked`: one every {full.step_s:g} s.",
        "Phase: nasal, as given by the dataset. No phase is detected.",
    ]
    compare = [f"{m}, annotated frames" for m in methods]
    result = agreement.write_report(cases, out, compare[0], notes, compare, args.bootstrap)
    print(agreement.to_markdown(result, notes))
    print(f"report written to {out}/")
    return 0


def _cmd_train_pituitary(args: argparse.Namespace) -> int:
    from .learned import TrainConfig, pituitary_samples, train_leave_one_surgery_out

    cfg = TrainConfig(steps=args.steps, seed=args.seed, input_scale=args.scale)
    recordings = pituitary.find_recordings(args.root)
    print(f"loading annotated frames of {len(recordings)} videos")
    samples = pituitary_samples(recordings, args.scale)
    summary = train_leave_one_surgery_out(
        samples, args.out, cfg, device=args.device, prescaled=True
    )
    summary["folds_of_videos"] = {r.name: r.fold for r in recordings}
    (Path(args.out) / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, fold in summary["folds"].items():
        print(f"{name}: trained on {fold['train_frames']} frames in {fold['seconds']:.0f} s")
    print(f"checkpoints written to {args.out}/")
    return 0


def _cmd_train_endovis(args: argparse.Namespace) -> int:
    from .learned import TrainConfig, train_leave_one_surgery_out

    cfg = TrainConfig(epochs=args.epochs, steps=args.steps, seed=args.seed, input_scale=args.scale)
    recordings = find_recordings(args.root, args.test)
    summary = train_leave_one_surgery_out(recordings, args.out, cfg, device=args.device)
    for name, fold in summary["folds"].items():
        print(f"{name}: trained on {', '.join(fold['trained_on'])} in {fold['seconds']:.0f} s")
    print(f"checkpoints written to {args.out}/")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="traineear", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("track", help="track the tooltip in a camera feed or video file")
    p.add_argument("source", nargs="?", default="0", help="camera index or video path (default: 0)")
    p.add_argument("--method", choices=METHODS + LEARNED_METHODS, default=DEFAULT_METHOD)
    p.add_argument("--checkpoint", metavar="PATH", help="trained model for the learned methods")
    p.add_argument("--trail", action="store_true", help="draw the path of the tip")
    p.add_argument("--gold", action="store_true", help="also segment gold (topmost methods only)")
    p.add_argument("--save", metavar="PATH", help="write the annotated video to PATH")
    p.add_argument("--fps", type=float, default=30.0, help="frame rate of the saved video")
    p.add_argument("--no-display", action="store_true", help="do not open a window")
    p.set_defaults(func=_cmd_track)

    p = sub.add_parser("synth", help="write the synthetic benchmark sessions to disk")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_synth)

    p = sub.add_parser("label", help="label tooltip ground truth for a recording")
    p.add_argument("session", help="session directory or video file")
    p.add_argument("--every", type=int, default=5, help="step between labelled frames")
    p.set_defaults(func=_cmd_label)

    p = sub.add_parser("eval", help="evaluate tracking methods against ground truth")
    p.add_argument("data", nargs="?", default="data", help="directory of labelled sessions")
    p.add_argument("--synthetic", action="store_true", help="use the built-in synthetic suite instead")
    p.add_argument(
        "--endovis15",
        metavar="DIR",
        help="use the EndoVis'15 rigid tracking data: the extracted Training directory",
    )
    p.add_argument(
        "--endovis15-test",
        nargs=2,
        metavar=("FRAMES", "GT"),
        help="also use the EndoVis'15 test set: its Testing directory and its ground-truth directory",
    )
    p.add_argument(
        "--pituitary",
        metavar="DIR",
        help="use the pituitary phantom dataset: the directory with its videos and CSV files",
    )
    p.add_argument(
        "--stride",
        type=int,
        default=5,
        help="with --pituitary: give the trackers every Nth video frame (default 5)",
    )
    p.add_argument(
        "--learned",
        metavar="DIR",
        help="also score the learned detector, using the held-out checkpoints in DIR "
        "(from `traineear train-endovis` or `traineear train-pituitary`)",
    )
    p.add_argument("--methods", nargs="+", choices=METHODS + LEARNED_METHODS)
    p.add_argument("--tolerance", type=float, default=10.0, help="accuracy tolerance in px")
    p.add_argument("--out", default="results")
    p.add_argument("--frames", type=int, default=300, help="frames per synthetic session")
    p.add_argument("--seed", type=int, default=0, help="seed of the synthetic suite")
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser(
        "train-endovis",
        help="train the learned detector on EndoVis'15, one model per held-out surgery",
    )
    p.add_argument("root", help="the extracted Training directory")
    p.add_argument("--out", default="models/endovis15-loso")
    p.add_argument(
        "--test",
        nargs=2,
        metavar=("FRAMES", "GT"),
        help="also train on the test set: its Testing directory and its ground-truth directory",
    )
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument(
        "--steps", type=int, help="train for about this many gradient steps instead of --epochs"
    )
    p.add_argument("--scale", type=float, default=0.5, help="resize factor applied to frames")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", help="torch device (default: mps, cuda or cpu, whichever exists)")
    p.set_defaults(func=_cmd_train_endovis)

    p = sub.add_parser(
        "grade",
        help="checklist criteria K-03 and K-08 on the pituitary phantom dataset: per-case JSON, "
        "agreement with the annotations, and relation to expertise",
    )
    p.add_argument("--pituitary", required=True, metavar="DIR", help="the dataset directory")
    p.add_argument("--learned", required=True, metavar="DIR", help="held-out-fold checkpoints")
    p.add_argument("--out", default="results/pituitary-phantom-grading")
    p.add_argument(
        "--tracks",
        default="data/pituitary-phantom/tracks",
        help="where per-frame tracks are cached (tracking is skipped for cases already there)",
    )
    p.add_argument(
        "--thresholds",
        default="thresholds.yaml",
        help="faculty-set thresholds by criterion ID; nothing is defaulted in code",
    )
    p.add_argument("--stride", type=int, default=5, help="track every Nth video frame (default 5)")
    p.add_argument(
        "--bootstrap",
        type=int,
        default=10_000,
        metavar="N",
        help="resamples for the confidence intervals (default 10000; 0 for none)",
    )
    p.add_argument(
        "--report-method",
        default="learned",
        choices=("learned", "learned+kf"),
        help="tracker whose values go into the per-case JSON files",
    )
    p.set_defaults(func=_cmd_grade)

    p = sub.add_parser(
        "train-pituitary",
        help="train the learned detector on the pituitary phantom dataset, one model per held-out fold of surgeons",
    )
    p.add_argument("root", help="the directory with the dataset's videos and CSV files")
    p.add_argument("--out", default="models/pituitary-5fold")
    p.add_argument("--steps", type=int, default=10000, help="gradient steps per model")
    p.add_argument("--scale", type=float, default=0.5, help="resize factor applied to frames")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", help="torch device (default: mps, cuda or cpu, whichever exists)")
    p.set_defaults(func=_cmd_train_pituitary)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
