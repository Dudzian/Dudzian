import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from bot_core.cloud import service as cloud
from bot_core.cloud.config import CloudServerConfig
from bot_core.runtime import pipeline
from bot_core.runtime.pipeline import MultiStrategyRuntime, StreamingStrategyFeed
from tests.test_runtime_pipeline_offline import (
    _StubMarketIntelAggregator,
    _offline_adapter_factory,
    _write_offline_pipeline_config,
)
from tests.test_runtime_bootstrap import _prepare_manager


def fake_server():
    return SimpleNamespace(address="inert:test", grpc_server=object(), start=Mock(), stop=Mock())


def fake_orchestrator():
    return SimpleNamespace(start=Mock(), stop=Mock(), health_snapshot=lambda: {})


def test_cloud_stop_completes_while_inert_context_builder_is_paused(monkeypatch):
    entered = Event()
    attempt_to_stop = Event()
    release = Event()
    stopped = Event()
    context = Mock()

    def build_context(**kwargs):
        entered.set()
        assert release.wait(10)
        return context

    runtime = cloud.CloudRuntimeService(CloudServerConfig(), context_builder=build_context)
    monkeypatch.setattr(cloud, "LocalRuntimeServer", lambda *args, **kwargs: fake_server())
    monkeypatch.setattr(cloud, "CloudOrchestrator", lambda *args, **kwargs: fake_orchestrator())

    def stop():
        attempt_to_stop.set()
        runtime.stop()
        stopped.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        started = pool.submit(runtime.start)
        try:
            assert entered.wait(5)
            stopping = pool.submit(stop)
            assert attempt_to_stop.wait(5)
            finished_while_builder_paused = stopped.wait(0.4)
        finally:
            release.set()
        started.result(timeout=5)
        stopping.result(timeout=5)
    assert runtime.health_snapshot["status"] == "stopped"
    assert finished_while_builder_paused, "stop waited on the paused context builder"


def test_cloud_canceled_generation_never_starts_its_pending_orchestrator(monkeypatch):
    first_context, next_context = Mock(), Mock()
    contexts = iter((first_context, next_context))
    first_orchestrator, next_orchestrator = fake_orchestrator(), fake_orchestrator()
    orchestrator_entered, release = Event(), Event()

    def build_orchestrator(context, **kwargs):
        if context is first_context:
            orchestrator_entered.set()
            assert release.wait(10)
            return first_orchestrator
        return next_orchestrator

    monkeypatch.setattr(cloud, "LocalRuntimeServer", lambda *args, **kwargs: fake_server())
    monkeypatch.setattr(cloud, "CloudOrchestrator", build_orchestrator)
    runtime = cloud.CloudRuntimeService(
        CloudServerConfig(), context_builder=lambda **kw: next(contexts)
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(runtime.start)
            try:
                assert orchestrator_entered.wait(5)
                runtime.stop()
                assert runtime.health_snapshot["status"] == "stopped"
                runtime.start()
                assert runtime.context is next_context
                assert runtime.health_snapshot["status"] == "ready"
            finally:
                release.set()
            first.result(timeout=5)
        assert runtime.context is next_context
        assert runtime.health_snapshot["status"] == "ready"
        first_orchestrator.stop.assert_called_once()
        next_orchestrator.stop.assert_not_called()
    finally:
        runtime.stop()
    first_orchestrator.start.assert_not_called()


def stream_runtime(events):
    ready = asyncio.Event()

    class InertStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            ready.set()
            try:
                await asyncio.Future()
            finally:
                events.append("stream finished")

    feed = StreamingStrategyFeed(history_feed=Mock(), stream_factory=InertStream, symbols_map={})
    bootstrap = SimpleNamespace(close=lambda: events.append("bootstrap closed"))
    return MultiStrategyRuntime(
        bootstrap=bootstrap,
        scheduler=Mock(),
        data_feed=feed,
        signal_sink=Mock(),
        strategies={},
        schedules=(),
        capital_policy=Mock(),
        stream_feed=feed,
    ), ready


@pytest.mark.parametrize("outside_loop", [False, True])
def test_pipeline_sync_shutdown_requires_owner_loop_while_stream_active(outside_loop):
    events = []

    async def run():
        runtime, ready = stream_runtime(events)
        task = runtime.start_stream_async()
        await asyncio.wait_for(ready.wait(), timeout=3)
        try:
            with pytest.raises(RuntimeError, match="shutdown_async"):
                if outside_loop:
                    await asyncio.to_thread(runtime.shutdown)
                else:
                    runtime.shutdown()
            assert runtime.stream_feed_task is task
            assert not task.done()
            assert events == []
        finally:
            await runtime.shutdown_async()

    asyncio.run(run())
    assert events == ["stream finished", "bootstrap closed"]


def test_pipeline_async_shutdown_waits_and_preserves_another_context():
    events, other_events = [], []

    async def run():
        runtime, ready = stream_runtime(events)
        other_runtime, other_ready = stream_runtime(other_events)
        task = runtime.start_stream_async()
        other_task = other_runtime.start_stream_async()
        try:
            await asyncio.wait_for(ready.wait(), timeout=3)
            await asyncio.wait_for(other_ready.wait(), timeout=3)
            await runtime.shutdown_async()
            assert task.done()
            assert not other_task.done()
            assert other_events == []
        finally:
            await other_runtime.shutdown_async()

    asyncio.run(run())
    assert events == ["stream finished", "bootstrap closed"]
    assert other_events == ["stream finished", "bootstrap closed"]


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_pipeline_compensates_resources_on_failed_stream_start(tmp_path, monkeypatch, failure):
    events = []

    def fail_start():
        events.append("stream starting")
        raise failure("inert initialization fault")

    stream = SimpleNamespace(start=fail_start, stop=lambda: events.append("stream stopped"))
    scheduler = SimpleNamespace(stop=lambda: events.append("scheduler stopped"))
    queue = SimpleNamespace(shutdown=lambda: events.append("queue stopped"))
    close_bootstrap = pipeline._close_bootstrap_context

    def stop_bootstrap(context):
        events.append("bootstrap closed")
        return close_bootstrap(context)

    def attach_optimization(runtime, **kwargs):
        runtime.optimization_scheduler = scheduler
        runtime.optimization_queue = queue
        return None

    monkeypatch.setattr(pipeline, "MarketIntelAggregator", _StubMarketIntelAggregator)
    monkeypatch.setattr(
        pipeline._DATA_SOURCE_BOOTSTRAPPER, "build_streaming_feed", lambda **kwargs: stream
    )
    monkeypatch.setattr(pipeline, "_configure_optimization_scheduler", attach_optimization)
    monkeypatch.setattr(pipeline, "_close_bootstrap_context", stop_bootstrap)
    _, secret_manager = _prepare_manager()
    config = _write_offline_pipeline_config(tmp_path)
    with pytest.raises(failure, match="inert initialization fault"):
        pipeline.build_multi_strategy_runtime(
            environment_name="coinbase_offline",
            scheduler_name=None,
            config_path=config,
            secret_manager=secret_manager,
            adapter_factories={"coinbase_spot": _offline_adapter_factory},
        )
    assert events == [
        "stream starting",
        "stream stopped",
        "scheduler stopped",
        "queue stopped",
        "bootstrap closed",
    ]


@pytest.mark.parametrize("component", ["context", "transport"])
def test_cloud_cancels_while_component_start_is_in_progress(monkeypatch, component):
    entered, release = Event(), Event()
    context = Mock()
    server = fake_server()
    orchestrator = fake_orchestrator()

    def slow_start():
        entered.set()
        assert release.wait(8)

    (context if component == "context" else server).start.side_effect = slow_start
    factory = Mock(return_value=orchestrator)
    monkeypatch.setattr(cloud, "LocalRuntimeServer", lambda *args, **kwargs: server)
    monkeypatch.setattr(cloud, "CloudOrchestrator", factory)
    phases = []
    runtime = cloud.CloudRuntimeService(
        CloudServerConfig(), context_builder=lambda **kwargs: context, ready_hook=phases.append
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        start = pool.submit(runtime.start)
        try:
            assert entered.wait(5)
            stop = pool.submit(runtime.stop)
            stop.result(timeout=2)
            assert runtime.health_snapshot["status"] == "stopped"
        finally:
            release.set()
        start.result(timeout=5)
    assert not phases
    assert runtime.address is None
    context.close.assert_called_once()
    if component == "context":
        factory.assert_not_called()
        server.start.assert_not_called()
    else:
        server.stop.assert_called_once()


def test_cli_signal_handler_defers_cleanup_to_supervisor(monkeypatch):
    import signal
    from threading import current_thread
    from unittest.mock import patch

    import bot_core.cloud as cloud_module
    from scripts import run_cloud_service

    registered = {}
    stopped = Event()
    caller = current_thread()
    cleanup_threads = []

    class InertService:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            registered[signal.SIGTERM](signal.SIGTERM, None)
            assert stopped.wait(3)
            assert cleanup_threads[0] is not caller

        def stop(self):
            cleanup_threads.append(current_thread())
            stopped.set()

        close = stop

        def wait(self):
            pass

    monkeypatch.setattr(run_cloud_service.signal, "signal", registered.__setitem__)
    monkeypatch.setattr(run_cloud_service, "validate_runtime_cloud_flag", lambda *_: None)
    monkeypatch.setattr(cloud_module, "load_cloud_server_config", lambda *_: CloudServerConfig())
    monkeypatch.setattr(cloud_module, "CloudRuntimeService", InertService)
    with patch.object(run_cloud_service, "_configure_logging"):
        assert run_cloud_service.main([]) == 0


def test_pipeline_shutdown_claims_lifecycle_while_start_is_paused(monkeypatch):
    entered, closing, release = Event(), Event(), Event()
    events = []
    wait_for_start = MultiStrategyRuntime._wait_for_stream_start

    def observe_shutdown(runtime):
        closing.set()
        wait_for_start(runtime)

    monkeypatch.setattr(MultiStrategyRuntime, "_wait_for_stream_start", observe_shutdown)

    def start():
        entered.set()
        assert release.wait(5)
        events.append("stream started")

    feed = SimpleNamespace(start=start, stop=lambda: events.append("stream closed"))
    runtime = MultiStrategyRuntime(
        bootstrap=SimpleNamespace(close=lambda: events.append("bootstrap closed")),
        scheduler=Mock(),
        data_feed=feed,
        signal_sink=Mock(),
        strategies={},
        schedules=(),
        capital_policy=Mock(),
        stream_feed=feed,
    )
    with ThreadPoolExecutor(max_workers=3) as pool:
        started = pool.submit(runtime.start_stream)
        try:
            assert entered.wait(5)
            first_shutdown = pool.submit(runtime.shutdown)
            assert closing.wait(5)
            second_shutdown = pool.submit(runtime.shutdown)
            with pytest.raises(RuntimeError, match="zamykany"):
                runtime.start_stream()
            assert not events
        finally:
            release.set()
        started.result(5)
        first_shutdown.result(5)
        second_shutdown.result(5)
    assert events == ["stream started", "stream closed", "bootstrap closed"]
    with pytest.raises(RuntimeError, match="zamknięty"):
        asyncio.run(request_stream_start(runtime))


async def request_stream_start(runtime):
    runtime.start_stream_async()


def test_pipeline_timeout_has_an_observable_single_finalizer(monkeypatch):
    entered, release = Event(), Event()
    events = []

    class Stream:
        def __iter__(self):
            return self

        def __next__(self):
            entered.set()
            assert release.wait(5)
            events.append("thread finished")
            raise StopIteration

    monkeypatch.setattr(pipeline, "_is_test_mode_enabled", lambda: False)
    feed = StreamingStrategyFeed(history_feed=Mock(), stream_factory=Stream, symbols_map={})
    bounded_stop = Mock(side_effect=lambda: stop(timeout=0))
    stop = feed.stop
    monkeypatch.setattr(feed, "stop", bounded_stop)
    runtime = MultiStrategyRuntime(
        bootstrap=SimpleNamespace(close=lambda: events.append("bootstrap closed")),
        scheduler=Mock(),
        data_feed=feed,
        signal_sink=Mock(),
        strategies={},
        schedules=(),
        capital_policy=Mock(),
        stream_feed=feed,
    )
    runtime.start_stream()
    try:
        assert entered.wait(5)
        with pytest.raises(TimeoutError, match="worker thread still alive"):
            runtime.shutdown()
        assert not events
        with pytest.raises(RuntimeError, match="zamykany"):
            runtime.start_stream()
    finally:
        release.set()
    asyncio.run(runtime.shutdown_async())
    runtime.shutdown()
    bounded_stop.assert_called_once_with()
    assert events == ["thread finished", "bootstrap closed"]


def test_pipeline_shutdown_leaves_naturally_started_async_finalizer_running():
    async def run():
        finalizing, release, observing = asyncio.Event(), asyncio.Event(), asyncio.Event()
        events = []

        class Stream:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

            async def aclose(self):
                finalizing.set()
                await release.wait()
                events.append("stream closed")

        feed = StreamingStrategyFeed(history_feed=Mock(), stream_factory=Stream, symbols_map={})
        runtime = MultiStrategyRuntime(
            bootstrap=SimpleNamespace(close=lambda: events.append("bootstrap closed")),
            scheduler=Mock(),
            data_feed=feed,
            signal_sink=Mock(),
            strategies={},
            schedules=(),
            capital_policy=Mock(),
            stream_feed=feed,
        )
        stop = feed.stop_async

        async def observe_stop():
            observing.set()
            await stop()

        feed.stop_async = observe_stop
        stream = runtime.start_stream_async()
        assert stream is not None
        await asyncio.wait_for(finalizing.wait(), 5)
        closing = asyncio.create_task(runtime.shutdown_async())
        await asyncio.wait_for(observing.wait(), 5)
        closing.cancel()
        observed = asyncio.create_task(runtime.shutdown_async())
        assert not events
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await closing
        await observed
        assert stream.done()
        assert events == ["stream closed", "bootstrap closed"]

    asyncio.run(run())


def test_pipeline_repeated_finalizer_cancellation_keeps_stream_owner_until_close():
    async def exercise():
        reading = asyncio.Event()
        finalizing = asyncio.Event()
        release = asyncio.Event()
        retry_waiting = asyncio.Event()
        events = []

        class Stream:
            def __aiter__(self):
                return self

            async def __anext__(self):
                reading.set()
                await asyncio.Future()

            async def aclose(self):
                finalizing.set()
                await release.wait()
                events.append("stream closed")

        feed = StreamingStrategyFeed(history_feed=Mock(), stream_factory=Stream, symbols_map={})
        runtime = MultiStrategyRuntime(
            bootstrap=SimpleNamespace(close=lambda: events.append("bootstrap closed")),
            scheduler=Mock(),
            data_feed=feed,
            signal_sink=Mock(),
            strategies={},
            schedules=(),
            capital_policy=Mock(),
            stream_feed=feed,
        )

        async def retry_shutdown():
            retry_waiting.set()
            await runtime.shutdown_async()

        stream = runtime.start_stream_async()
        assert stream is not None
        await asyncio.wait_for(reading.wait(), 5)
        caller = asyncio.create_task(runtime.shutdown_async())
        retry = None
        try:
            await asyncio.wait_for(finalizing.wait(), 5)
            finalizer = runtime._closing_task
            assert finalizer is not None
            for _ in range(3):
                assert finalizer.cancel()
                resumed = asyncio.Event()
                asyncio.get_running_loop().call_soon(resumed.set)
                await resumed.wait()
                assert runtime._owned_stream_task() is stream
                assert not events
            caller.cancel()
            retry = asyncio.create_task(retry_shutdown())
            await asyncio.wait_for(retry_waiting.wait(), 5)
            assert not retry.done()
            assert not events
        finally:
            release.set()
            await asyncio.gather(caller, stream, return_exceptions=True)

        with pytest.raises(asyncio.CancelledError):
            await caller
        assert retry is not None
        await retry
        await runtime.shutdown_async()
        assert events == ["stream closed", "bootstrap closed"]

    asyncio.run(exercise())


def test_pipeline_replaces_finalizer_cancelled_before_entry(monkeypatch):
    async def exercise():
        scheduled = []
        close = Mock()
        feed = SimpleNamespace()

        async def stop():
            with pytest.raises(RuntimeError, match="Finalizator pipeline'u"):
                await runtime.shutdown_async()

        feed.stop_async = Mock(side_effect=stop)
        runtime = MultiStrategyRuntime(
            bootstrap=SimpleNamespace(close=close),
            scheduler=Mock(),
            data_feed=feed,
            signal_sink=Mock(),
            strategies={},
            schedules=(),
            capital_policy=Mock(),
            stream_feed=feed,
        )
        schedule = MultiStrategyRuntime._schedule_async_finalizer

        def cancel_first(instance, loop):
            schedule(instance, loop)
            task = instance._closing_task
            assert task is not None
            scheduled.append(task)
            if len(scheduled) == 1:
                task.cancel()

        monkeypatch.setattr(MultiStrategyRuntime, "_schedule_async_finalizer", cancel_first)
        await asyncio.wait_for(runtime.shutdown_async(), 5)
        await runtime.shutdown_async()
        assert len(scheduled) == 2
        assert scheduled[0].cancelled()
        feed.stop_async.assert_called_once_with()
        close.assert_called_once_with()

    asyncio.run(exercise())


def test_pipeline_reports_stop_error_only_after_active_stream_finishes(monkeypatch):
    async def exercise():
        reading = asyncio.Event()
        release_read = asyncio.Event()
        failing = asyncio.Event()
        closing = asyncio.Event()
        release_close = asyncio.Event()
        events = []

        class Stream:
            def __aiter__(self):
                return self

            async def __anext__(self):
                reading.set()
                await release_read.wait()
                raise StopAsyncIteration

            async def aclose(self):
                closing.set()
                await release_close.wait()
                events.append("stream closed")

        feed = StreamingStrategyFeed(history_feed=Mock(), stream_factory=Stream, symbols_map={})

        async def stop_with_error():
            feed.request_stop()
            failing.set()
            raise RuntimeError("synthetic stop failure")

        monkeypatch.setattr(feed, "stop_async", stop_with_error)
        runtime = MultiStrategyRuntime(
            bootstrap=SimpleNamespace(close=lambda: events.append("bootstrap closed")),
            scheduler=Mock(),
            data_feed=feed,
            signal_sink=Mock(),
            strategies={},
            schedules=(),
            capital_policy=Mock(),
            stream_feed=feed,
        )

        stream = runtime.start_stream_async()
        assert stream is not None
        await asyncio.wait_for(reading.wait(), 5)
        shutdown = asyncio.create_task(runtime.shutdown_async())
        try:
            await asyncio.wait_for(failing.wait(), 5)
            release_read.set()
            await asyncio.wait_for(closing.wait(), 5)
            assert not shutdown.done()
            assert not events
        finally:
            release_read.set()
            release_close.set()
            await asyncio.gather(stream, shutdown, return_exceptions=True)

        with pytest.raises(RuntimeError, match="synthetic stop failure"):
            await shutdown
        with pytest.raises(RuntimeError, match="synthetic stop failure"):
            await runtime.shutdown_async()
        assert events == ["stream closed", "bootstrap closed"]

    asyncio.run(exercise())
