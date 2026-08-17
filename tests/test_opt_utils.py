import pytest

from dion.opt_utils import AsyncRuntime, AsyncTask


def _recording_task(events: list[str], name: str, yields: int):
    events.append(f"{name}:start")
    for index in range(yields):
        yield
        events.append(f"{name}:resume:{index}")
    events.append(f"{name}:done")


def test_async_task_does_not_allocate_or_run_before_admission() -> None:
    events: list[str] = []
    task = AsyncTask(_recording_task(events, "task", 1), workspace_bytes=8)

    assert events == []
    assert not task.started

    AsyncRuntime([task], max_concurrent_tasks=3, max_workspace_bytes=8).run()

    assert events == ["task:start", "task:resume:0", "task:done"]
    assert task.started


def test_workspace_budget_serializes_large_tasks() -> None:
    events: list[str] = []
    tasks = [
        AsyncTask(_recording_task(events, "first", 1), workspace_bytes=8),
        AsyncTask(_recording_task(events, "second", 1), workspace_bytes=8),
    ]

    AsyncRuntime(tasks, max_concurrent_tasks=3, max_workspace_bytes=8).run()

    assert events.index("first:done") < events.index("second:start")


def test_workspace_budget_still_allows_tasks_that_fit_together() -> None:
    events: list[str] = []
    tasks = [
        AsyncTask(_recording_task(events, "first", 2), workspace_bytes=4),
        AsyncTask(_recording_task(events, "second", 1), workspace_bytes=4),
    ]

    AsyncRuntime(tasks, max_concurrent_tasks=3, max_workspace_bytes=8).run()

    assert events.index("second:start") < events.index("first:done")


def test_workspace_budget_rejects_a_task_that_can_never_fit() -> None:
    task = AsyncTask(_recording_task([], "task", 1), workspace_bytes=9)

    with pytest.raises(ValueError, match="exceeds the runtime budget"):
        AsyncRuntime(
            [task],
            max_concurrent_tasks=3,
            max_workspace_bytes=8,
        ).run()

    assert not task.started
