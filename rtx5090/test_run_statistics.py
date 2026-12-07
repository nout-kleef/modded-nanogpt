from pathlib import Path

import pytest

from run_statistics import (
    Run,
    expand_log_paths,
    format_report,
    main,
    parse_run,
    summarise,
    summarise_losses,
    summarise_times,
)

REAL_LOGS = sorted(
    (
        Path(__file__).parent.parent / "records/track_1_short/2026-08-30_ANVIL2/this_pr"
    ).glob("*.txt")
)
TRAINER_SOURCE_LINE = (
    'print0(f"step:{step}/{train_steps} val_loss:{val_loss:.4f} '
    "train_time:{training_time_ms:.0f}ms "
    'step_avg:{training_time_ms/max(step, 1):.2f}ms", console=True)'
)
# The record rule's own example: records/track_1_short/2025-01-04_SoftCap/README.md
SOFTCAP_LOSSES = [
    3.2798, 3.2804, 3.2837, 3.2808, 3.2782, 3.2801, 3.283, 3.2825, 3.2777, 3.2769, 3.2834, 3.2832, 3.2753,
    3.2809, 3.2778, 3.2801, 3.2799, 3.2804, 3.2765, 3.2792, 3.2786, 3.2792, 3.2801, 3.2762, 3.2803, 3.2784,
    3.2792, 3.2791, 3.2769, 3.279, 3.2784, 3.2775, 3.283, 3.2785, 3.2753, 3.2805, 3.2766, 3.2766, 3.2781,
    3.2819, 3.2754, 3.2827, 3.2803, 3.2784, 3.2802, 3.2794, 3.2765, 3.278, 3.2782, 3.278, 3.2816, 3.279,
    3.2771, 3.2791, 3.2768, 3.2781, 3.2794, 3.2798, 3.2785, 3.2804, 3.2777, 3.2765, 3.2796, 3.278, 3.2803,
    3.2793, 3.2793, 3.2788, 3.2797, 3.278, 3.2799, 3.2813, 3.2803, 3.2768, 3.2803, 3.2796, 3.28, 3.2796,
    3.2783, 3.278,
]  # fmt: skip
PASSING_LOSSES = [3.270, 3.272, 3.271, 3.273]
FAILING_LOSSES = [3.281, 3.283, 3.282, 3.284]
BORDERLINE_LOSSES = [3.276, 3.278, 3.279, 3.277]


def validation_line(
    step: int, total_steps: int, val_loss: float, train_time_ms: int
) -> str:
    return (
        f"step:{step}/{total_steps} val_loss:{val_loss:.4f} "
        f"train_time:{train_time_ms}ms step_avg:{train_time_ms / max(step, 1):.2f}ms"
    )


def log_text(*validation_lines: str) -> str:
    return "\n".join(
        (TRAINER_SOURCE_LINE, *validation_lines, "peak memory allocated: 1000 MiB")
    )


def run(val_loss: float, train_time_s: float = 40.0) -> Run:
    return Run(
        log=Path("run.txt"), steps=1194, val_loss=val_loss, train_time_s=train_time_s
    )


def write_logs(directory: Path, losses: list[float]) -> None:
    for index, loss in enumerate(losses):
        (directory / f"run{index}.txt").write_text(
            log_text(validation_line(1194, 1194, loss, 40000 + index))
        )


def test_parse_run_skips_source_text_and_intermediate_validations() -> None:
    text = log_text(
        validation_line(0, 1194, 10.8258, 0),
        validation_line(119, 1194, 4.5012, 4000),
        validation_line(1194, 1194, 3.2758, 40020),
    )

    assert parse_run(Path("logs/a.txt"), text) == Run(
        log=Path("logs/a.txt"), steps=1194, val_loss=3.2758, train_time_s=40.02
    )


def test_parse_run_rejects_a_log_without_a_final_validation() -> None:
    text = log_text(validation_line(119, 1194, 4.5012, 4000))

    with pytest.raises(ValueError, match=r"logs/a\.txt.*found 0"):
        parse_run(Path("logs/a.txt"), text)


def test_parse_run_rejects_a_log_with_two_final_validations() -> None:
    final = validation_line(1194, 1194, 3.2758, 40020)

    with pytest.raises(ValueError, match=r"logs/a\.txt.*found 2"):
        parse_run(Path("logs/a.txt"), log_text(final, final))


def test_real_logs_are_all_present() -> None:
    assert len(REAL_LOGS) == 17


@pytest.mark.parametrize("log", REAL_LOGS, ids=lambda log: log.name)
def test_parse_run_finds_one_plausible_final_validation_in_each_real_log(
    log: Path,
) -> None:
    assert 3.2 < parse_run(log, log.read_text(encoding="utf-8")).val_loss < 3.4


def test_summarise_losses_reproduces_the_softcap_readme_example() -> None:
    summary = summarise_losses(SOFTCAP_LOSSES, target=3.28, alpha=0.01)

    assert f"{summary.p_value:.4f}" == "0.0001"
    assert f"{summary.mean:.4f}" == "3.2791"
    assert f"{summary.stdev:.4f}" == "0.0019"
    assert summary.meets_target


@pytest.mark.parametrize(
    ("losses", "target", "alpha", "meets_target"),
    [
        (PASSING_LOSSES, 3.28, 0.01, True),
        (FAILING_LOSSES, 3.28, 0.01, False),
        (BORDERLINE_LOSSES, 3.28, 0.05, True),
        (BORDERLINE_LOSSES, 3.28, 0.01, False),
        (BORDERLINE_LOSSES, 3.29, 0.01, True),
        (PASSING_LOSSES, 3.27, 0.01, False),
    ],
)
def test_loss_verdict_follows_target_and_alpha(
    losses: list[float], target: float, alpha: float, meets_target: bool
) -> None:
    assert summarise_losses(losses, target, alpha).meets_target is meets_target


def test_summarise_times_gives_the_student_t_interval() -> None:
    summary = summarise_times([10.0, 12.0, 14.0], confidence=0.95)

    assert summary.mean == pytest.approx(12.0)
    assert summary.stdev == pytest.approx(2.0)
    assert summary.half_width == pytest.approx(4.968, abs=1e-3)


def test_summarise_times_widens_the_interval_with_confidence() -> None:
    times = [10.0, 12.0, 14.0]
    narrow, wide = (summarise_times(times, level) for level in (0.95, 0.99))

    assert wide.half_width > narrow.half_width


@pytest.mark.parametrize("runs", [[], [run(3.27)]])
def test_summarise_rejects_fewer_than_two_runs(runs: list[Run]) -> None:
    with pytest.raises(ValueError, match="at least 2 runs"):
        summarise(runs, target=3.28, alpha=0.01, confidence=0.95)


def test_format_report_lists_runs_then_loss_test_then_time_interval() -> None:
    runs = [run(3.27, 10.0), run(3.272, 12.0), run(3.271, 14.0)]

    assert format_report(
        summarise(runs, target=3.28, alpha=0.01, confidence=0.95)
    ).splitlines() == [
        "run.txt: steps=1194 val_loss=3.2700 train_time=10.000s",
        "run.txt: steps=1194 val_loss=3.2720 train_time=12.000s",
        "run.txt: steps=1194 val_loss=3.2710 train_time=14.000s",
        "runs: 3",
        "mean val loss: 3.271000 (sample std 0.001000)",
        "one-sided t-test, H1: mean val loss < 3.28: t=-15.5885 p=0.00204",
        "PASS: p < 0.01, the mean val loss is below 3.28",
        (
            "mean train time: 12.000s +/- 4.968s "
            "(95% CI 7.032s to 16.968s, sample std 2.000s)"
        ),
    ]


def test_expand_log_paths_replaces_a_directory_with_its_sorted_txt_files(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "logs"
    directory.mkdir()
    for name in ("b.txt", "a.txt", "statistics.md"):
        (directory / name).touch()
    single = tmp_path / "single.log"

    assert expand_log_paths([directory, single]) == (
        directory / "a.txt",
        directory / "b.txt",
        single,
    )


def test_main_exits_zero_and_reports_when_the_runs_meet_the_target(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_logs(tmp_path, PASSING_LOSSES)

    assert main([str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert "run0.txt: steps=1194 val_loss=3.2700 train_time=40.000s" in output
    assert "runs: 4" in output
    assert "PASS: p < 0.01" in output
    assert "mean train time: 40.002s" in output


def test_main_exits_one_when_the_runs_miss_the_target(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_logs(tmp_path, FAILING_LOSSES)

    assert main([str(tmp_path)]) == 1
    assert "FAIL: p is not below 0.01" in capsys.readouterr().out


def test_main_applies_the_target_alpha_and_confidence_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_logs(tmp_path, FAILING_LOSSES)

    options = ["--target", "3.3", "--alpha", "0.05", "--confidence", "0.9"]

    assert main([*options, str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert "PASS: p < 0.05, the mean val loss is below 3.3" in output
    assert "90% CI" in output


def test_main_raises_on_a_log_without_a_final_validation(tmp_path: Path) -> None:
    write_logs(tmp_path, PASSING_LOSSES)
    truncated = tmp_path / "truncated.txt"
    truncated.write_text(log_text(validation_line(119, 1194, 4.5012, 4000)))

    with pytest.raises(ValueError, match=r"truncated\.txt"):
        main([str(tmp_path)])
