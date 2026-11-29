"""Browser viewer for finished runs, served from this machine to your VS Code or local browser.

sonovision-web review --subject 263L compounding=outputs/trusted-dynunet-v1-test \\
    implicitvol=outputs/postseg-implicitvol-dynunet
sonovision-web learn outputs/trusted-dynunet-v1-test --subject 263L

Review mode compares methods against the reference (needs the runs' datasets on this machine);
learn mode shows one reconstruction with its labelled structures. The server listens on this
machine only and prints the single URL (with a per-launch key) that can connect; VS Code forwards
the port automatically. Educational use only.
"""

from __future__ import annotations

import argparse
import os
import sys

from sonovision.cli.results import _split_run

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def _server_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--subject", help="subject to open first (default: the first subject common to every run)")
    parser.add_argument("--port", type=int, default=0, help="port on this machine (default 0: any free port)")
    parser.add_argument("--host", default="127.0.0.1", help="loopback address to listen on")
    parser.add_argument("--egl-device", type=int, default=0, help="EGL GPU index for server-side rendering on Linux")
    parser.add_argument(
        "--snapshot-dir", help="where the Screenshot button writes PNGs (default: viewer/ next to the first run)"
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("SONOVISION_DATA_ROOT"),
        help="data root on this machine, for runs made elsewhere (default: $SONOVISION_DATA_ROOT, else the run's own)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sonovision-web", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    review = modes.add_parser("review", help="compare runs against the reference: layers, errors, scores, cohort")
    review.add_argument("runs", nargs="+", help="run directories, optionally LABEL=path")
    review.add_argument("--no-reference", action="store_true", help="do not load reference volumes")
    _server_arguments(review)
    learn = modes.add_parser("learn", help="one reconstruction with its labelled structures and input frames")
    learn.add_argument("run", help="run directory, optionally LABEL=path")
    learn.add_argument(
        "--labels",
        choices=("prediction", "reference"),
        default="prediction",
        help="show the predicted labels (default) or the expert reference labels",
    )
    _server_arguments(learn)
    return parser


def _use_headless_gpu(device: int) -> None:
    """Render through EGL on the chosen GPU; set before PyVista/VTK are imported."""
    if sys.platform.startswith("linux"):
        os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")
        os.environ["VTK_DEFAULT_EGL_DEVICE_INDEX"] = str(device)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.host not in LOOPBACK_HOSTS:
        raise SystemExit(
            f"sonovision-web listens on this machine only (one of {', '.join(LOOPBACK_HOSTS)}); "
            "reach it through VS Code port forwarding or an SSH tunnel"
        )
    if args.egl_device < 0:
        raise SystemExit("--egl-device must be a non-negative GPU index")
    specs = [_split_run(item) for item in (args.runs if args.mode == "review" else [args.run])]
    _use_headless_gpu(args.egl_device)
    try:
        from sonovision.viz.web import launch
    except ImportError as exc:
        raise SystemExit(f"the browser viewer needs the web extra: pip install -e '.[web]' ({exc})") from exc
    try:
        launch(
            specs,
            args.mode,
            subject=args.subject,
            with_references=not (args.mode == "review" and args.no_reference)
            and not (args.mode == "learn" and args.labels == "prediction"),
            data_root=args.data_root,
            label_source="prediction" if args.mode == "review" else args.labels,
            host=args.host,
            port=args.port,
            snapshot_dir=args.snapshot_dir,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:  # user errors: one line, not a traceback
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        raise SystemExit(f"sonovision-web: {message}") from exc


if __name__ == "__main__":
    main()
