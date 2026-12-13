"""Session admission must remain valid at every streaming message boundary."""

from concurrent.futures import ThreadPoolExecutor
import threading

import grpc
import pytest

from bot_core.cloud.security import CloudAuthInterceptor, CloudAuthorizationError


class _Manager:
    requires_handshake = True

    def __init__(self):
        self.valid = True

    def require_session(self, metadata):
        assert ("authorization", "CloudSession synthetic-only") in tuple(metadata)
        if not self.valid:
            raise CloudAuthorizationError("Synthetic expired or revoked session")


class _Aborted(Exception):
    pass


class _Context:
    def invocation_metadata(self):
        return (("authorization", "CloudSession synthetic-only"),)

    def abort(self, code, details):
        assert code == grpc.StatusCode.UNAUTHENTICATED
        raise _Aborted(details)


def _wrap(manager, shape, behavior):
    builder = getattr(grpc, f"{shape}_rpc_method_handler")
    deserialize = lambda value: value
    serialize = lambda value: value
    original = builder(behavior, request_deserializer=deserialize, response_serializer=serialize)
    wrapped = CloudAuthInterceptor(manager)._wrap_handler(original)
    assert wrapped.request_deserializer is deserialize
    assert wrapped.response_serializer is serialize
    return getattr(wrapped, shape)


@pytest.mark.parametrize("shape", ["unary_stream", "stream_stream"])
def test_revocation_after_first_output_prevents_next_producer_advance(shape):
    manager, advanced = _Manager(), []

    def output(_request, _context):
        advanced.append(1)
        yield 1
        advanced.append(2)
        yield 2

    stream = _wrap(manager, shape, output)(iter((1, 2)), _Context())
    assert next(stream) == 1
    manager.valid = False
    with pytest.raises(_Aborted):
        next(stream)
    assert advanced == [1]


@pytest.mark.parametrize("shape", ["unary_stream", "stream_stream"])
def test_revocation_during_output_read_prevents_response_handoff(shape):
    manager, advanced = _Manager(), []

    def output(_request, _context):
        yield 1
        advanced.append(2)
        manager.valid = False  # represents revocation while next() was blocked
        yield 2

    stream = _wrap(manager, shape, output)(iter((1, 2)), _Context())
    assert next(stream) == 1
    with pytest.raises(_Aborted):
        next(stream)
    assert advanced == [2]


@pytest.mark.parametrize("shape", ["stream_unary", "stream_stream"])
@pytest.mark.parametrize("revoke_during_read", [False, True])
def test_revoked_input_never_reaches_privileged_handler(shape, revoke_during_read):
    manager, advanced, processed = _Manager(), [], []

    def source():
        advanced.append(1)
        yield 1
        advanced.append(2)
        if revoke_during_read:
            manager.valid = False
        yield 2

    def consume(requests, _context):
        for value in requests:
            processed.append(value)
            if not revoke_during_read:
                manager.valid = False
        return "complete"

    def duplex(requests, _context):
        for value in requests:
            processed.append(value)
            if not revoke_during_read:
                manager.valid = False
            yield value

    behavior = consume if shape == "stream_unary" else duplex
    call = _wrap(manager, shape, behavior)
    with pytest.raises(_Aborted):
        result = call(source(), _Context())
        if shape == "stream_stream":
            list(result)
    assert processed == [1]
    assert advanced == ([1, 2] if revoke_during_read else [1])


def test_stream_unary_revalidates_before_final_response():
    manager = _Manager()

    def consume(requests, _context):
        assert list(requests) == [1]
        manager.valid = False
        return "privileged response"

    with pytest.raises(_Aborted):
        _wrap(manager, "stream_unary", consume)(iter((1,)), _Context())


@pytest.mark.parametrize("shape", ["unary_stream", "stream_unary", "stream_stream"])
def test_authorized_streams_preserve_messages_and_normal_completion(shape):
    manager = _Manager()

    def output(_request, _context):
        yield from (10, 20)

    def consume(requests, _context):
        return sum(requests)

    def duplex(requests, _context):
        for value in requests:
            yield value * 10

    behaviors = {"unary_stream": output, "stream_unary": consume, "stream_stream": duplex}
    result = _wrap(manager, shape, behaviors[shape])(iter((1, 2)), _Context())
    assert (result if shape == "stream_unary" else list(result)) == (
        3 if shape == "stream_unary" else [10, 20]
    )


def test_real_grpc_revocation_during_blocked_output_ends_stream_unauthenticated():
    manager = _Manager()
    blocked, release = threading.Event(), threading.Event()

    def output(_request, _context):
        yield b"one"
        blocked.set()
        assert release.wait(5)
        yield b"two"

    server = grpc.server(
        ThreadPoolExecutor(max_workers=2), interceptors=[CloudAuthInterceptor(manager)]
    )
    server.add_generic_rpc_handlers(
        (
            grpc.method_handlers_generic_handler(
                "audit.Stream", {"Items": grpc.unary_stream_rpc_method_handler(output)}
            ),
        )
    )
    port = server.add_insecure_port("127.0.0.1:0")
    assert port
    server.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
            stream = channel.unary_stream("/audit.Stream/Items")(
                b"request", metadata=(("authorization", "CloudSession synthetic-only"),), timeout=5
            )
            assert next(stream) == b"one"
            assert blocked.wait(5)
            manager.valid = False
            release.set()
            with pytest.raises(grpc.RpcError) as denied:
                next(stream)
            assert denied.value.code() == grpc.StatusCode.UNAUTHENTICATED
    finally:
        release.set()
        server.stop(0).wait()
