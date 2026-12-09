import argparse
import math
import re
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from scipy import stats

# Every log opens with the trainer's source, which holds this line as an f-string;
# requiring digits keeps that source text from matching.
FINAL_VALIDATION = re.compile(
    r"step:(?P<steps>\d+)/(?P=steps) "
    r"val_loss:(?P<val_loss>\d+\.\d+) "
    r"train_time:(?P<train_time_ms>\d+)ms"
)
MINIMUM_RUNS = 2
VERDICTS = {
    True: "PASS: p < {alpha:g}, the mean val loss is below {target:g}",
    False: (
        "FAIL: p is not below {alpha:g}, "
        "the mean val loss is not shown to be below {target:g}"
    ),
}


@dataclass(frozen=True)
class Run:
    log: Path
    steps: int
    val_loss: float
    train_time_s: float


@dataclass(frozen=True)
class LossSummary:
    target: float
    alpha: float
    mean: float
    stdev: float
    t_statistic: float
    p_value: float

    @property
    def meets_target(self) -> bool:
        return self.p_value < self.alpha


@dataclass(frozen=True)
class TimeSummary:
    confidence: float
    mean: float
    stdev: float
    half_width: float


@dataclass(frozen=True)
class Report:
    runs: tuple[Run, ...]
    loss: LossSummary
    time: TimeSummary


def parse_run(log: Path, text: str) -> Run:
    final_lines = list(FINAL_VALIDATION.finditer(text))
    if len(final_lines) != 1:
        raise ValueError(
            f"{log}: expected one final validation line, found {len(final_lines)}"
        )
    final = final_lines[0]
    return Run(
        log=log,
        steps=int(final["steps"]),
        val_loss=float(final["val_loss"]),
        train_time_s=int(final["train_time_ms"]) / 1000,
    )


def summarise_losses(
    losses: Sequence[float], target: float, alpha: float
) -> LossSummary:
    test = stats.ttest_1samp(losses, target, alternative="less")
    return LossSummary(
        target=target,
        alpha=alpha,
        mean=statistics.fmean(losses),
        stdev=statistics.stdev(losses),
        t_statistic=float(test.statistic),
        p_value=float(test.pvalue),
    )


def summarise_times(times_s: Sequence[float], confidence: float) -> TimeSummary:
    stdev = statistics.stdev(times_s)
    critical_t = float(stats.t.ppf((1 + confidence) / 2, df=len(times_s) - 1))
    return TimeSummary(
        confidence=confidence,
        mean=statistics.fmean(times_s),
        stdev=stdev,
        half_width=critical_t * stdev / math.sqrt(len(times_s)),
    )


def summarise(
    runs: Sequence[Run], target: float, alpha: float, confidence: float
) -> Report:
    if len(runs) < MINIMUM_RUNS:
        raise ValueError(
            f"the t-test needs at least {MINIMUM_RUNS} runs, got {len(runs)}"
        )
    return Report(
        runs=tuple(runs),
        loss=summarise_losses([run.val_loss for run in runs], target, alpha),
        time=summarise_times([run.train_time_s for run in runs], confidence),
    )


def format_run(run: Run) -> str:
    return (
        f"{run.log.name}: steps={run.steps} "
        f"val_loss={run.val_loss:.4f} train_time={run.train_time_s:.3f}s"
    )


def format_loss(loss: LossSummary) -> tuple[str, ...]:
    return (
        f"mean val loss: {loss.mean:.6f} (sample std {loss.stdev:.6f})",
        (
            f"one-sided t-test, H1: mean val loss < {loss.target:g}: "
            f"t={loss.t_statistic:.4f} p={loss.p_value:.3g}"
        ),
        VERDICTS[loss.meets_target].format(alpha=loss.alpha, target=loss.target),
    )


def format_time(time: TimeSummary) -> str:
    lower, upper = time.mean - time.half_width, time.mean + time.half_width
    return (
        f"mean train time: {time.mean:.3f}s +/- {time.half_width:.3f}s "
        f"({100 * time.confidence:g}% CI {lower:.3f}s to {upper:.3f}s, "
        f"sample std {time.stdev:.3f}s)"
    )


def format_report(report: Report) -> str:
    return "\n".join(
        (
            *map(format_run, report.runs),
            f"runs: {len(report.runs)}",
            *format_loss(report.loss),
            format_time(report.time),
        )
    )


def expand_log_paths(arguments: Sequence[Path]) -> tuple[Path, ...]:
    return tuple(log for argument in arguments for log in logs_at(argument))


def logs_at(argument: Path) -> list[Path]:
    return sorted(argument.glob("*.txt")) if argument.is_dir() else [argument]


def read_run(log: Path) -> Run:
    return parse_run(log, log.read_text(encoding="utf-8"))


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test whether training runs meet the val loss target "
        "and report their mean training time."
    )
    parser.add_argument(
        "logs",
        metavar="LOG",
        nargs="+",
        type=Path,
        help="a log file or a directory of *.txt logs",
    )
    parser.add_argument(
        "--target", type=float, default=3.28, help="val loss the mean must be below"
    )
    parser.add_argument(
        "--alpha", type=float, default=0.01, help="significance level of the loss test"
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="level of the training time interval",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    runs = [read_run(log) for log in expand_log_paths(arguments.logs)]
    report = summarise(runs, arguments.target, arguments.alpha, arguments.confidence)
    print(format_report(report))
    return int(not report.loss.meets_target)


if __name__ == "__main__":
    sys.exit(main())
