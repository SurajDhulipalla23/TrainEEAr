import json

import pytest

from traineear import synthetic
from traineear.cli import main
from traineear.evaluate import evaluate
from traineear.report import to_markdown, write_report
from traineear.session import Label, Session
from traineear.track import METHODS, build_tracker

N = 45


def small(name, **kw):
    return synthetic.session(synthetic.SyntheticConfig(name=name, n_frames=N, **kw))


@pytest.fixture(scope="module")
def result():
    return evaluate([small("bottom"), small("side", entry="left")])


def test_every_method_is_scored_on_every_labelled_frame(result):
    assert result.methods == list(METHODS)
    for method in METHODS:
        assert len(result.records[method]) == 2 * N


def test_original_heuristic_works_only_when_the_tool_points_up(result):
    per = result.per_session()
    assert per["bottom"]["topmost"]["accuracy"] == 1.0
    assert per["side"]["topmost"]["accuracy"] < 0.1


def test_shaft_detector_works_from_either_direction(result):
    per = result.per_session()
    for name in ("bottom", "side"):
        assert per[name]["shaft"]["accuracy"] == 1.0
        assert per[name]["shaft+kf"]["accuracy"] == 1.0
        assert per[name]["shaft"]["err_median"] < 3.0


def test_only_labelled_frames_are_scored():
    sess = small("sparse")
    sparse = Session(sess.name, sess.frames, {i: sess.labels[i] for i in (0, 10, 20)}, sess.meta)
    result = evaluate([sparse], ["shaft"])
    assert [r.frame for r in result.records["shaft"]] == [0, 10, 20]


def test_recorded_and_synthetic_sessions_are_reported_separately():
    synth = small("synth")
    recorded = Session("rec", synth.frames, synth.labels, meta={})
    result = evaluate([synth, recorded], ["shaft"])
    assert result.session_names("synthetic") == ["synth"]
    assert result.session_names("recorded") == ["rec"]
    assert result.overall("recorded")["shaft"]["n_labelled"] == N
    md = to_markdown(result)
    assert "## Recorded sessions" in md and "## Synthetic sessions" in md
    assert md.count("not performance on the device") == 1


def test_duplicate_session_names_are_rejected():
    with pytest.raises(ValueError):
        evaluate([small("a"), small("a")], ["shaft"])


def test_report_files(result, tmp_path):
    out = write_report(result, tmp_path / "results")
    data = json.loads((out / "results.json").read_text())
    assert set(data["overall"]) == {"synthetic"}
    assert data["per_session"]["side"]["shaft"]["accuracy"] == 1.0
    assert (out / "results.md").read_text().startswith("# Tooltip tracking evaluation")
    assert (out / "error_curve_synthetic.png").stat().st_size > 5000
    assert not (out / "error_curve_recorded.png").exists()


def test_unknown_method():
    with pytest.raises(ValueError):
        build_tracker("nope")


def test_cli_synth_then_eval_from_disk(tmp_path, capsys):
    data, out = tmp_path / "data", tmp_path / "results"
    assert main(["synth", "--out", str(data), "--frames", "20"]) == 0
    assert (data / "combined" / "video.mp4").exists()
    assert main(["eval", str(data), "--methods", "topmost", "shaft+kf", "--out", str(out)]) == 0
    assert "Synthetic sessions" in capsys.readouterr().out
    assert json.loads((out / "results.json").read_text())["methods"] == ["topmost", "shaft+kf"]


def test_cli_eval_with_no_sessions(tmp_path, capsys):
    assert main(["eval", str(tmp_path), "--out", str(tmp_path / "r")]) == 1


def test_cli_track_writes_an_annotated_video(tmp_path):
    cfg = synthetic.SyntheticConfig(name="v", n_frames=10)
    from traineear.session import write_session

    write_session(tmp_path / "v", synthetic.frames(cfg), synthetic.labels(cfg).values(), cfg.fps)
    out = tmp_path / "tracked.mp4"
    code = main(
        ["track", str(tmp_path / "v" / "video.mp4"), "--trail", "--no-display", "--save", str(out)]
    )
    assert code == 0
    assert out.stat().st_size > 0
