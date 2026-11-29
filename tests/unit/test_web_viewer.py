"""Browser viewer: the controls drive the scene, the panes carry stored scores, the server is private."""

import base64
import uuid

import numpy as np
import pytest

pytest.importorskip("trame_pyvista")
iio = pytest.importorskip("imageio.v3")

from trame.app import get_server  # noqa: E402

from conftest import VIEWER_SUBJECT as SUBJECT  # noqa: E402
from sonovision.cli.web import main as web_main  # noqa: E402
from sonovision.viz.web import ViewerApp, ViewerSession, launch  # noqa: E402


def _app(specs, mode, tmp_path, **kwargs):
    session = ViewerSession(specs, mode, SUBJECT, with_references=kwargs.pop("with_references", True))
    server = get_server(f"test-{uuid.uuid4().hex}", client_type="vue3")
    app = ViewerApp(session, server, snapshot_dir=tmp_path / "shots", window_size=(320, 240), **kwargs)
    app.state.ready()
    return app


def _png(url):
    return iio.imread(base64.b64decode(url.split(",", 1)[1]), extension=".png")


@pytest.fixture
def review(viewer_runs, tmp_path):
    specs = [(viewer_runs["compounding"], "compounding"), (viewer_runs["idw"], "idw")]
    return _app(specs, "review", tmp_path)


def test_review_draws_prediction_reference_and_errors_and_follows_the_controls(review):
    app, s, scene = review, review.state, review.scene
    for name in ("volume", "predicted", "expert", "false-positive", "false-negative", "frame", "frame-edge"):
        assert name in scene.actors, name
    assert scene.is_visible("predicted") and scene.is_visible("expert")
    assert not scene.is_visible("false-positive") and not scene.is_visible("slice-0")
    with s:
        s.show_fp, s.show_pred, s.op_expert = True, False, 0.2
    assert scene.is_visible("false-positive") and not scene.is_visible("predicted")
    assert scene.actors["expert"].GetProperty().GetOpacity() == pytest.approx(0.2)
    with s:
        s.volume_source = "off"
    assert "volume" not in scene.actors
    with s:
        s.volume_source = "reference"
    shown = scene.actors["volume"].GetMapper().GetInput()
    reference = app.data.intensity["compounding"].reference
    np.testing.assert_allclose(shown.point_data["intensity"], reference.array.ravel())
    with s:
        s.clip_on = True
    assert scene.clipping and scene.actors["volume"].GetMapper().GetClippingPlanes().GetNumberOfItems() == 1
    assert "Dice" in s.overlay_note and "stored" in s.overlay_note


def test_review_panes_show_the_scored_plane_with_its_stored_scores(review):
    app, s = review, review.state
    run = app.run
    first = s.frame_scored
    assert "(stored)" in s.frame_caption and "Middle panel: the scored render." in s.frame_caption
    scores = run.frame_scores(0)
    assert f"PSNR {scores['psnr']:.2f} dB" in s.frame_caption
    bounds = app.scene.actors["frame"].GetBounds()
    with s:
        s.frame_index = run.withheld.n_frames - 1
    assert s.frame_scored != first and app.scene.actors["frame"].GetBounds() != bounds
    picks = run.frames_by_score("psnr")
    app.pick_frame("worst")
    assert s.frame_index == picks["worst"]
    for key in ("frame_measured", "frame_scored", "frame_error", "strip_ref", "strip_recon", "strip_diff"):
        assert _png(s[key]).ndim == 3, key
    headers, rows = s.metric_headers, {row["name"]: row["cells"] for row in s.metric_rows}
    assert headers == ["metric", "compounding", "idw"]
    stored = run.metric("withheld_psnr").value
    assert rows["withheld PSNR (dB)"][0] == f"{stored:.2f}"
    assert s.cohort_rows[0]["subject"] == SUBJECT and s.cohort_rows[-1]["subject"] == "mean ± sd"


def test_switching_method_redraws_for_that_run(review):
    app, s = review, review.state
    with s:
        s.method = "idw"
    assert app.run.label == "idw" and s.notice.startswith("idw: idw")
    assert "the scored render" in s.frame_caption


def test_screenshots_are_written_where_asked_and_are_not_blank(review, tmp_path):
    path = review.save_screenshot()
    assert path.parent == tmp_path / "shots" / SUBJECT and path.is_file()
    image = iio.imread(path)
    assert image.std() > 1.0
    assert str(path) in review.state.snapshot


def test_learn_shows_named_labels_and_input_frames_without_scores(viewer_runs, tmp_path):
    app = _app([(viewer_runs["compounding"], None)], "learn", tmp_path, label_source="reference")
    s, scene = app.state, app.scene
    assert [item["name"] for item in s.label_items] == ["organ", "vessel", "cyst"]
    assert [item["colour"] for item in s.label_items] == ["tomato", "royalblue", "gold"]
    assert s.label_title == "Expert reference labels"
    for name in ("expert", "false-positive", "false-negative", "predicted"):
        assert name not in scene.actors
    assert s.metric_rows == [] and s.frame_measured == ""
    assert s.show_slices and "slice-0" in scene.actors
    app.toggle_label(2, False)
    assert not scene.is_visible("label-2") and scene.is_visible("label-1")
    app.set_label_opacity(1, 0.3)
    assert scene.actors["label-1"].GetProperty().GetOpacity() == pytest.approx(0.3)
    assert s.probe_index == app.run.fitting.n_frames // 2
    bounds = scene.actors["frame"].GetBounds()
    with s:
        s.probe_index = s.probe_count - 1
    assert scene.actors["frame"].GetBounds() != bounds and "Input frame" in s.probe_caption
    assert _png(s.probe_frame).shape == _png(s.probe_recon).shape


def test_learn_with_predicted_labels_needs_no_reference(viewer_runs, tmp_path):
    app = _app([(viewer_runs["idw"], None)], "learn", tmp_path, with_references=False)
    assert [item["name"] for item in app.state.label_items] == ["organ"]
    with pytest.raises(ValueError, match="need references"):
        _app([(viewer_runs["idw"], None)], "learn", tmp_path, with_references=False, label_source="reference")
    with pytest.raises(ValueError, match="one run"):
        ViewerSession([(viewer_runs["idw"], "a"), (viewer_runs["compounding"], "b")], "learn")


def test_missing_references_are_reported_not_fatal(viewer_runs, tmp_path):
    def unavailable(run, data_root=None):
        raise FileNotFoundError("no data root on this machine")

    session = ViewerSession([(viewer_runs["idw"], None)], "review", references_loader=unavailable)
    assert session.current.notes == ["References unavailable: no data root on this machine"]
    server = get_server(f"test-{uuid.uuid4().hex}", client_type="vue3")
    app = ViewerApp(session, server, snapshot_dir=tmp_path, window_size=(320, 240))
    assert "expert" not in app.scene.actors and app.state.strip_ref == "" and not app.state.has_reference
    with pytest.raises(KeyError):
        session.load("nobody")


def test_launch_listens_on_loopback_with_a_private_key(viewer_runs, monkeypatch):
    from trame_server.core import Server

    started = {}

    def fake_start(self, **kwargs):
        started.update(kwargs, key=self.cli.get_default("authKey"))
        self._running_port = 43210
        self.controller.on_server_ready()

    monkeypatch.setattr(Server, "start", fake_start)
    messages = []
    launch([(viewer_runs["idw"], None)], "learn", with_references=False, announce=messages.append)
    assert started["host"] == "127.0.0.1" and started["port"] == 0 and started["timeout"] == 0
    assert started["open_browser"] is False
    key = started["key"]
    assert key != "wslink-secret" and len(key) >= 40
    assert f"http://127.0.0.1:43210/?secret={key}" in messages[0]


def test_cli_refuses_to_listen_beyond_this_machine(capsys):
    with pytest.raises(SystemExit, match="this machine only"):
        web_main(["review", "outputs/x", "--host", "0.0.0.0"])
    with pytest.raises(SystemExit, match="non-negative"):
        web_main(["learn", "outputs/x", "--egl-device", "-1"])
    with pytest.raises(SystemExit) as raised:
        web_main(["--help"])
    assert raised.value.code == 0 and "review" in capsys.readouterr().out


def test_cli_data_root_defaults_to_the_environment(monkeypatch):
    from sonovision.cli.web import build_parser

    monkeypatch.setenv("SONOVISION_DATA_ROOT", "/data/here")
    assert build_parser().parse_args(["learn", "outputs/x"]).data_root == "/data/here"
    assert build_parser().parse_args(["review", "outputs/x", "--data-root", "/d"]).data_root == "/d"
    monkeypatch.delenv("SONOVISION_DATA_ROOT")
    assert build_parser().parse_args(["review", "outputs/x"]).data_root is None


def test_one_subject_load_at_a_time(review, monkeypatch):
    from trame.app import asynchronous

    scheduled = []
    monkeypatch.setattr(asynchronous, "create_task", lambda coroutine: (scheduled.append(coroutine), coroutine.close()))
    assert review.request_subject("other") is True
    review.state.flush()  # the page's subject update must not schedule a second load
    assert len(scheduled) == 1 and review.state.busy
    assert review.request_subject("third") is False and len(scheduled) == 1
    assert review.request_subject(SUBJECT) is False


def test_slices_follow_the_shown_runs_grid(review):
    s, run = review.state, review.run
    s.slice_k = 10_000  # e.g. left over from a run on a larger grid
    review.update_method()
    assert s.slice_max == [n - 1 for n in run.volume.grid.shape_xyz] and s.slice_k == s.slice_max[2]
    s.slice_k, s.strip_axis = 10_000, 2
    review.update_strip()
    assert s.strip_recon.startswith("data:image/png")


def test_expert_surface_without_a_segmentation(viewer_runs, tmp_path):
    import shutil

    path = shutil.copytree(viewer_runs["compounding"], tmp_path / "unsegmented")
    for name in ("segmentation.nii.gz", "segmentation.nii.gz.json"):
        (path / SUBJECT / name).unlink()
    app = _app([(path, None)], "review", tmp_path)
    assert "expert" in app.scene.actors and "false-positive" not in app.scene.actors
    assert "no segmentation" in app.state.overlay_note


def test_screenshot_trigger_returns_nothing_and_never_overwrites(review):
    assert review.ctrl.save_screenshot() is None
    first, second = review.save_screenshot(), review.save_screenshot()
    assert first != second and first.is_file() and second.is_file()


def test_ipv6_loopback_gets_a_bracketed_url(viewer_runs, monkeypatch):
    from trame_server.core import Server

    def fake_start(self, **kwargs):
        self._running_port = 43210
        self.controller.on_server_ready()

    monkeypatch.setattr(Server, "start", fake_start)
    messages = []
    launch([(viewer_runs["idw"], None)], "learn", with_references=False, host="::1", announce=messages.append)
    assert "http://[::1]:43210/?secret=" in messages[0]


def test_cli_reports_user_errors_in_one_line(tmp_path, monkeypatch):
    # Keep this process's VTK on its usual window: main() would point it at EGL for a real launch.
    monkeypatch.setattr("sonovision.cli.web._use_headless_gpu", lambda device: None)
    with pytest.raises(SystemExit, match=r"^sonovision-web: "):
        web_main(["learn", str(tmp_path / "missing-run")])


def test_a_subject_that_fails_to_draw_leaves_the_page_usable(review, monkeypatch):
    import asyncio

    from trame.app import asynchronous

    scheduled = []
    monkeypatch.setattr(asynchronous, "create_task", scheduled.append)
    monkeypatch.setattr(review.session, "load", lambda subject: review.data)

    def broken(data):
        raise RuntimeError("bad mesh")

    monkeypatch.setattr(review, "show_subject", broken)
    assert review.request_subject("other")
    asyncio.run(scheduled[0])
    assert not review.state.busy and "Could not draw other: bad mesh" in review.state.status
    assert review._pending is None


def test_opacity_and_window_restyle_the_slices_without_re_slicing(viewer_runs, tmp_path):
    app = _app([(viewer_runs["compounding"], None)], "learn", tmp_path)
    s, scene = app.state, app.scene
    before = scene.actors["slice-0"]
    with s:
        s.opacity_scale = 2.0
    with s:
        s.window = [0.2, 0.6]
    assert scene.actors["slice-0"] is before
    assert scene.actors["slice-0"].GetMapper().GetScalarRange() == pytest.approx((0.2, 0.6))


def test_expert_outlines_are_green_in_learn_mode_too(viewer_runs, tmp_path):
    from sonovision.viz.web import EXPERT_RGB, PREDICTED_RGB

    app = _app([(viewer_runs["compounding"], None)], "learn", tmp_path, label_source="reference")
    pixels = _png(app.state.probe_frame).reshape(-1, 3).tolist()
    assert list(EXPERT_RGB) in pixels and list(PREDICTED_RGB) not in pixels


def test_screenshots_default_next_to_the_runs(viewer_runs):
    session = ViewerSession([(viewer_runs["idw"], None)], "learn", SUBJECT, with_references=False)
    app = ViewerApp(session, get_server(f"test-{uuid.uuid4().hex}", client_type="vue3"), window_size=(320, 240))
    assert app.snapshot_dir == viewer_runs["idw"].resolve().parent / "viewer"
