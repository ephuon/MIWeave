from __future__ import annotations

from io import StringIO

import pytest

from mi.core.progress import ProgressReporter


def test_progress_reporter_emits_log_friendly_step_and_item_bars() -> None:
    stream = StringIO()
    reporter = ProgressReporter(
        stream=stream,
        update_interval=0,
        heartbeat_interval=0,
        width=10,
    )

    with reporter.step("attribute", 2, 4):
        assert list(reporter.track(range(3), label="records", unit="records")) == [0, 1, 2]

    output = stream.getvalue()
    assert "[MI-PROGRESS] overall [##--------] 1/4" in output
    assert "step=attribute task=records [##########] 3/3 records" in output
    assert "step=2/4:attribute status=completed" in output
    assert "\r" not in output


def test_progress_reporter_marks_failed_steps() -> None:
    stream = StringIO()
    reporter = ProgressReporter(stream=stream, heartbeat_interval=0)

    with pytest.raises(RuntimeError, match="broken"):
        with reporter.step("failing", 1, 1):
            raise RuntimeError("broken")

    assert "step=1/1:failing status=failed" in stream.getvalue()
