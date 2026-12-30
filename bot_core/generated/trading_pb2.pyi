from google.protobuf import timestamp_pb2 as _timestamp_pb2
from google.protobuf import empty_pb2 as _empty_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class OrderSide(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ORDER_SIDE_UNSPECIFIED: _ClassVar[OrderSide]
    ORDER_SIDE_BUY: _ClassVar[OrderSide]
    ORDER_SIDE_SELL: _ClassVar[OrderSide]

class OrderType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ORDER_TYPE_UNSPECIFIED: _ClassVar[OrderType]
    ORDER_TYPE_MARKET: _ClassVar[OrderType]
    ORDER_TYPE_LIMIT: _ClassVar[OrderType]
    ORDER_TYPE_STOP_MARKET: _ClassVar[OrderType]
    ORDER_TYPE_STOP_LIMIT: _ClassVar[OrderType]

class TimeInForce(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    TIME_IN_FORCE_UNSPECIFIED: _ClassVar[TimeInForce]
    TIME_IN_FORCE_GTC: _ClassVar[TimeInForce]
    TIME_IN_FORCE_GTD: _ClassVar[TimeInForce]
    TIME_IN_FORCE_IOC: _ClassVar[TimeInForce]
    TIME_IN_FORCE_FOK: _ClassVar[TimeInForce]

class RiskProfile(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    RISK_PROFILE_UNSPECIFIED: _ClassVar[RiskProfile]
    RISK_PROFILE_CONSERVATIVE: _ClassVar[RiskProfile]
    RISK_PROFILE_BALANCED: _ClassVar[RiskProfile]
    RISK_PROFILE_AGGRESSIVE: _ClassVar[RiskProfile]
    RISK_PROFILE_MANUAL: _ClassVar[RiskProfile]

class OrderStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ORDER_STATUS_UNSPECIFIED: _ClassVar[OrderStatus]
    ORDER_STATUS_ACCEPTED: _ClassVar[OrderStatus]
    ORDER_STATUS_REJECTED: _ClassVar[OrderStatus]
    ORDER_STATUS_PENDING: _ClassVar[OrderStatus]
ORDER_SIDE_UNSPECIFIED: OrderSide
ORDER_SIDE_BUY: OrderSide
ORDER_SIDE_SELL: OrderSide
ORDER_TYPE_UNSPECIFIED: OrderType
ORDER_TYPE_MARKET: OrderType
ORDER_TYPE_LIMIT: OrderType
ORDER_TYPE_STOP_MARKET: OrderType
ORDER_TYPE_STOP_LIMIT: OrderType
TIME_IN_FORCE_UNSPECIFIED: TimeInForce
TIME_IN_FORCE_GTC: TimeInForce
TIME_IN_FORCE_GTD: TimeInForce
TIME_IN_FORCE_IOC: TimeInForce
TIME_IN_FORCE_FOK: TimeInForce
RISK_PROFILE_UNSPECIFIED: RiskProfile
RISK_PROFILE_CONSERVATIVE: RiskProfile
RISK_PROFILE_BALANCED: RiskProfile
RISK_PROFILE_AGGRESSIVE: RiskProfile
RISK_PROFILE_MANUAL: RiskProfile
ORDER_STATUS_UNSPECIFIED: OrderStatus
ORDER_STATUS_ACCEPTED: OrderStatus
ORDER_STATUS_REJECTED: OrderStatus
ORDER_STATUS_PENDING: OrderStatus

class Instrument(_message.Message):
    __slots__ = ("exchange", "symbol", "venue_symbol", "quote_currency", "base_currency")
    EXCHANGE_FIELD_NUMBER: _ClassVar[int]
    SYMBOL_FIELD_NUMBER: _ClassVar[int]
    VENUE_SYMBOL_FIELD_NUMBER: _ClassVar[int]
    QUOTE_CURRENCY_FIELD_NUMBER: _ClassVar[int]
    BASE_CURRENCY_FIELD_NUMBER: _ClassVar[int]
    exchange: str
    symbol: str
    venue_symbol: str
    quote_currency: str
    base_currency: str
    def __init__(self, exchange: _Optional[str] = ..., symbol: _Optional[str] = ..., venue_symbol: _Optional[str] = ..., quote_currency: _Optional[str] = ..., base_currency: _Optional[str] = ...) -> None: ...

class CandleGranularity(_message.Message):
    __slots__ = ("iso8601_duration",)
    ISO8601_DURATION_FIELD_NUMBER: _ClassVar[int]
    iso8601_duration: str
    def __init__(self, iso8601_duration: _Optional[str] = ...) -> None: ...

class OhlcvCandle(_message.Message):
    __slots__ = ("instrument", "open_time", "open", "high", "low", "close", "volume", "closed", "granularity", "sequence")
    INSTRUMENT_FIELD_NUMBER: _ClassVar[int]
    OPEN_TIME_FIELD_NUMBER: _ClassVar[int]
    OPEN_FIELD_NUMBER: _ClassVar[int]
    HIGH_FIELD_NUMBER: _ClassVar[int]
    LOW_FIELD_NUMBER: _ClassVar[int]
    CLOSE_FIELD_NUMBER: _ClassVar[int]
    VOLUME_FIELD_NUMBER: _ClassVar[int]
    CLOSED_FIELD_NUMBER: _ClassVar[int]
    GRANULARITY_FIELD_NUMBER: _ClassVar[int]
    SEQUENCE_FIELD_NUMBER: _ClassVar[int]
    instrument: Instrument
    open_time: _timestamp_pb2.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float
    closed: bool
    granularity: CandleGranularity
    sequence: int
    def __init__(self, instrument: _Optional[_Union[Instrument, _Mapping]] = ..., open_time: _Optional[_Union[_timestamp_pb2.Timestamp, _Mapping]] = ..., open: _Optional[float] = ..., high: _Optional[float] = ..., low: _Optional[float] = ..., close: _Optional[float] = ..., volume: _Optional[float] = ..., closed: bool = ..., granularity: _Optional[_Union[CandleGranularity, _Mapping]] = ..., sequence: _Optional[int] = ...) -> None: ...

class GetOhlcvHistoryRequest(_message.Message):
    __slots__ = ("instrument", "granularity", "start_time", "end_time", "limit")
    INSTRUMENT_FIELD_NUMBER: _ClassVar[int]
    GRANULARITY_FIELD_NUMBER: _ClassVar[int]
    START_TIME_FIELD_NUMBER: _ClassVar[int]
    END_TIME_FIELD_NUMBER: _ClassVar[int]
    LIMIT_FIELD_NUMBER: _ClassVar[int]
    instrument: Instrument
    granularity: CandleGranularity
    start_time: _timestamp_pb2.Timestamp
    end_time: _timestamp_pb2.Timestamp
    limit: int
    def __init__(self, instrument: _Optional[_Union[Instrument, _Mapping]] = ..., granularity: _Optional[_Union[CandleGranularity, _Mapping]] = ..., start_time: _Optional[_Union[_timestamp_pb2.Timestamp, _Mapping]] = ..., end_time: _Optional[_Union[_timestamp_pb2.Timestamp, _Mapping]] = ..., limit: _Optional[int] = ...) -> None: ...

class GetOhlcvHistoryResponse(_message.Message):
    __slots__ = ("candles", "has_more", "next_start_time")
    CANDLES_FIELD_NUMBER: _ClassVar[int]
    HAS_MORE_FIELD_NUMBER: _ClassVar[int]
    NEXT_START_TIME_FIELD_NUMBER: _ClassVar[int]
    candles: _containers.RepeatedCompositeFieldContainer[OhlcvCandle]
    has_more: bool
    next_start_time: _timestamp_pb2.Timestamp
    def __init__(self, candles: _Optional[_Iterable[_Union[OhlcvCandle, _Mapping]]] = ..., has_more: bool = ..., next_start_time: _Optional[_Union[_timestamp_pb2.Timestamp, _Mapping]] = ...) -> None: ...

class StreamOhlcvRequest(_message.Message):
    __slots__ = ("instrument", "granularity", "deliver_snapshots")
    INSTRUMENT_FIELD_NUMBER: _ClassVar[int]
    GRANULARITY_FIELD_NUMBER: _ClassVar[int]
    DELIVER_SNAPSHOTS_FIELD_NUMBER: _ClassVar[int]
    instrument: Instrument
    granularity: CandleGranularity
    deliver_snapshots: bool
    def __init__(self, instrument: _Optional[_Union[Instrument, _Mapping]] = ..., granularity: _Optional[_Union[CandleGranularity, _Mapping]] = ..., deliver_snapshots: bool = ...) -> None: ...

class StreamOhlcvUpdate(_message.Message):
    __slots__ = ("snapshot", "increment")
    SNAPSHOT_FIELD_NUMBER: _ClassVar[int]
    INCREMENT_FIELD_NUMBER: _ClassVar[int]
    snapshot: StreamOhlcvSnapshot
    increment: StreamOhlcvIncrement
    def __init__(self, snapshot: _Optional[_Union[StreamOhlcvSnapshot, _Mapping]] = ..., increment: _Optional[_Union[StreamOhlcvIncrement, _Mapping]] = ...) -> None: ...

class StreamOhlcvSnapshot(_message.Message):
    __slots__ = ("candles",)
    CANDLES_FIELD_NUMBER: _ClassVar[int]
    candles: _containers.RepeatedCompositeFieldContainer[OhlcvCandle]
    def __init__(self, candles: _Optional[_Iterable[_Union[OhlcvCandle, _Mapping]]] = ...) -> None: ...

class StreamOhlcvIncrement(_message.Message):
    __slots__ = ("candle",)
    CANDLE_FIELD_NUMBER: _ClassVar[int]
    candle: OhlcvCandle
    def __init__(self, candle: _Optional[_Union[OhlcvCandle, _Mapping]] = ...) -> None: ...

class ListTradableInstrumentsRequest(_message.Message):
    __slots__ = ("exchange",)
    EXCHANGE_FIELD_NUMBER: _ClassVar[int]
    exchange: str
    def __init__(self, exchange: _Optional[str] = ...) -> None: ...

class TradableInstrumentMetadata(_message.Message):
    __slots__ = ("instrument", "price_step", "amount_step", "min_notional", "min_amount", "max_amount", "min_price", "max_price")
    INSTRUMENT_FIELD_NUMBER: _ClassVar[int]
    PRICE_STEP_FIELD_NUMBER: _ClassVar[int]
    AMOUNT_STEP_FIELD_NUMBER: _ClassVar[int]
    MIN_NOTIONAL_FIELD_NUMBER: _ClassVar[int]
    MIN_AMOUNT_FIELD_NUMBER: _ClassVar[int]
    MAX_AMOUNT_FIELD_NUMBER: _ClassVar[int]
    MIN_PRICE_FIELD_NUMBER: _ClassVar[int]
    MAX_PRICE_FIELD_NUMBER: _ClassVar[int]
    instrument: Instrument
    price_step: float
    amount_step: float
    min_notional: float
    min_amount: float
    max_amount: float
    min_price: float
    max_price: float
    def __init__(self, instrument: _Optional[_Union[Instrument, _Mapping]] = ..., price_step: _Optional[float] = ..., amount_step: _Optional[float] = ..., min_notional: _Optional[float] = ..., min_amount: _Optional[float] = ..., max_amount: _Optional[float] = ..., min_price: _Optional[float] = ..., max_price: _Optional[float] = ...) -> None: ...

class ListTradableInstrumentsResponse(_message.Message):
    __slots__ = ("instruments",)
    INSTRUMENTS_FIELD_NUMBER: _ClassVar[int]
    instruments: _containers.RepeatedCompositeFieldContainer[TradableInstrumentMetadata]
    def __init__(self, instruments: _Optional[_Iterable[_Union[TradableInstrumentMetadata, _Mapping]]] = ...) -> None: ...

class SubmitOrderRequest(_message.Message):
    __slots__ = ("instrument", "side", "type", "quantity", "price", "time_in_force", "client_order_id", "max_slippage_bps", "expiry_time")
    INSTRUMENT_FIELD_NUMBER: _ClassVar[int]
    SIDE_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    QUANTITY_FIELD_NUMBER: _ClassVar[int]
    PRICE_FIELD_NUMBER: _ClassVar[int]
    TIME_IN_FORCE_FIELD_NUMBER: _ClassVar[int]
    CLIENT_ORDER_ID_FIELD_NUMBER: _ClassVar[int]
    MAX_SLIPPAGE_BPS_FIELD_NUMBER: _ClassVar[int]
    EXPIRY_TIME_FIELD_NUMBER: _ClassVar[int]
    instrument: Instrument
    side: OrderSide
    type: OrderType
    quantity: float
    price: float
    time_in_force: TimeInForce
    client_order_id: str
    max_slippage_bps: float
    expiry_time: _timestamp_pb2.Timestamp
    def __init__(self, instrument: _Optional[_Union[Instrument, _Mapping]] = ..., side: _Optional[_Union[OrderSide, str]] = ..., type: _Optional[_Union[OrderType, str]] = ..., quantity: _Optional[float] = ..., price: _Optional[float] = ..., time_in_force: _Optional[_Union[TimeInForce, str]] = ..., client_order_id: _Optional[str] = ..., max_slippage_bps: _Optional[float] = ..., expiry_time: _Optional[_Union[_timestamp_pb2.Timestamp, _Mapping]] = ...) -> None: ...

class SubmitOrderResponse(_message.Message):
    __slots__ = ("order_id", "external_order_id", "status", "violations")
    ORDER_ID_FIELD_NUMBER: _ClassVar[int]
    EXTERNAL_ORDER_ID_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    VIOLATIONS_FIELD_NUMBER: _ClassVar[int]
    order_id: str
    external_order_id: str
    status: OrderStatus
    violations: _containers.RepeatedCompositeFieldContainer[OrderConstraintViolation]
    def __init__(self, order_id: _Optional[str] = ..., external_order_id: _Optional[str] = ..., status: _Optional[_Union[OrderStatus, str]] = ..., violations: _Optional[_Iterable[_Union[OrderConstraintViolation, _Mapping]]] = ...) -> None: ...

class OrderConstraintViolation(_message.Message):
    __slots__ = ("code", "message")
    CODE_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    code: str
    message: str
    def __init__(self, code: _Optional[str] = ..., message: _Optional[str] = ...) -> None: ...

class CancelOrderRequest(_message.Message):
    __slots__ = ("instrument", "order_id", "client_order_id")
    INSTRUMENT_FIELD_NUMBER: _ClassVar[int]
    ORDER_ID_FIELD_NUMBER: _ClassVar[int]
    CLIENT_ORDER_ID_FIELD_NUMBER: _ClassVar[int]
    instrument: Instrument
    order_id: str
    client_order_id: str
    def __init__(self, instrument: _Optional[_Union[Instrument, _Mapping]] = ..., order_id: _Optional[str] = ..., client_order_id: _Optional[str] = ...) -> None: ...

class CancelOrderResponse(_message.Message):
    __slots__ = ("status", "message")
    STATUS_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    status: OrderStatus
    message: str
    def __init__(self, status: _Optional[_Union[OrderStatus, str]] = ..., message: _Optional[str] = ...) -> None: ...

class RiskStateRequest(_message.Message):
    __slots__ = ("instrument",)
    INSTRUMENT_FIELD_NUMBER: _ClassVar[int]
    instrument: Instrument
    def __init__(self, instrument: _Optional[_Union[Instrument, _Mapping]] = ...) -> None: ...

class ExposureLimit(_message.Message):
    __slots__ = ("code", "max_value", "current_value", "threshold_value")
    CODE_FIELD_NUMBER: _ClassVar[int]
    MAX_VALUE_FIELD_NUMBER: _ClassVar[int]
    CURRENT_VALUE_FIELD_NUMBER: _ClassVar[int]
    THRESHOLD_VALUE_FIELD_NUMBER: _ClassVar[int]
    code: str
    max_value: float
    current_value: float
    threshold_value: float
    def __init__(self, code: _Optional[str] = ..., max_value: _Optional[float] = ..., current_value: _Optional[float] = ..., threshold_value: _Optional[float] = ...) -> None: ...

class RiskState(_message.Message):
    __slots__ = ("profile", "portfolio_value", "current_drawdown", "max_daily_loss", "used_leverage", "limits", "generated_at")
    PROFILE_FIELD_NUMBER: _ClassVar[int]
    PORTFOLIO_VALUE_FIELD_NUMBER: _ClassVar[int]
    CURRENT_DRAWDOWN_FIELD_NUMBER: _ClassVar[int]
    MAX_DAILY_LOSS_FIELD_NUMBER: _ClassVar[int]
    USED_LEVERAGE_FIELD_NUMBER: _ClassVar[int]
    LIMITS_FIELD_NUMBER: _ClassVar[int]
    GENERATED_AT_FIELD_NUMBER: _ClassVar[int]
    profile: RiskProfile
    portfolio_value: float
    current_drawdown: float
    max_daily_loss: float
    used_leverage: float
    limits: _containers.RepeatedCompositeFieldContainer[ExposureLimit]
    generated_at: _timestamp_pb2.Timestamp
    def __init__(self, profile: _Optional[_Union[RiskProfile, str]] = ..., portfolio_value: _Optional[float] = ..., current_drawdown: _Optional[float] = ..., max_daily_loss: _Optional[float] = ..., used_leverage: _Optional[float] = ..., limits: _Optional[_Iterable[_Union[ExposureLimit, _Mapping]]] = ..., generated_at: _Optional[_Union[_timestamp_pb2.Timestamp, _Mapping]] = ...) -> None: ...

class MetricsRequest(_message.Message):
    __slots__ = ("include_ui_metrics",)
    INCLUDE_UI_METRICS_FIELD_NUMBER: _ClassVar[int]
    include_ui_metrics: bool
    def __init__(self, include_ui_metrics: bool = ...) -> None: ...

class MetricsSnapshot(_message.Message):
    __slots__ = ("generated_at", "event_to_frame_p95_ms", "fps", "cpu_utilization", "gpu_utilization", "ram_megabytes", "dropped_frames", "processed_messages_per_second", "notes")
    GENERATED_AT_FIELD_NUMBER: _ClassVar[int]
    EVENT_TO_FRAME_P95_MS_FIELD_NUMBER: _ClassVar[int]
    FPS_FIELD_NUMBER: _ClassVar[int]
    CPU_UTILIZATION_FIELD_NUMBER: _ClassVar[int]
    GPU_UTILIZATION_FIELD_NUMBER: _ClassVar[int]
    RAM_MEGABYTES_FIELD_NUMBER: _ClassVar[int]
    DROPPED_FRAMES_FIELD_NUMBER: _ClassVar[int]
    PROCESSED_MESSAGES_PER_SECOND_FIELD_NUMBER: _ClassVar[int]
    NOTES_FIELD_NUMBER: _ClassVar[int]
    generated_at: _timestamp_pb2.Timestamp
    event_to_frame_p95_ms: float
    fps: float
    cpu_utilization: float
    gpu_utilization: float
    ram_megabytes: float
    dropped_frames: int
    processed_messages_per_second: int
    notes: str
    def __init__(self, generated_at: _Optional[_Union[_timestamp_pb2.Timestamp, _Mapping]] = ..., event_to_frame_p95_ms: _Optional[float] = ..., fps: _Optional[float] = ..., cpu_utilization: _Optional[float] = ..., gpu_utilization: _Optional[float] = ..., ram_megabytes: _Optional[float] = ..., dropped_frames: _Optional[int] = ..., processed_messages_per_second: _Optional[int] = ..., notes: _Optional[str] = ...) -> None: ...

class MetricsAck(_message.Message):
    __slots__ = ("accepted",)
    ACCEPTED_FIELD_NUMBER: _ClassVar[int]
    accepted: bool
    def __init__(self, accepted: bool = ...) -> None: ...

class DecisionRecordEntry(_message.Message):
    __slots__ = ("fields",)
    class FieldsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    FIELDS_FIELD_NUMBER: _ClassVar[int]
    fields: _containers.ScalarMap[str, str]
    def __init__(self, fields: _Optional[_Mapping[str, str]] = ...) -> None: ...

class DecisionJournalFilters(_message.Message):
    __slots__ = ("events", "strategies", "symbols", "statuses", "sides", "environments", "portfolios", "risk_profiles", "since", "until")
    EVENTS_FIELD_NUMBER: _ClassVar[int]
    STRATEGIES_FIELD_NUMBER: _ClassVar[int]
    SYMBOLS_FIELD_NUMBER: _ClassVar[int]
    STATUSES_FIELD_NUMBER: _ClassVar[int]
    SIDES_FIELD_NUMBER: _ClassVar[int]
    ENVIRONMENTS_FIELD_NUMBER: _ClassVar[int]
    PORTFOLIOS_FIELD_NUMBER: _ClassVar[int]
    RISK_PROFILES_FIELD_NUMBER: _ClassVar[int]
    SINCE_FIELD_NUMBER: _ClassVar[int]
    UNTIL_FIELD_NUMBER: _ClassVar[int]
    events: _containers.RepeatedScalarFieldContainer[str]
    strategies: _containers.RepeatedScalarFieldContainer[str]
    symbols: _containers.RepeatedScalarFieldContainer[str]
    statuses: _containers.RepeatedScalarFieldContainer[str]
    sides: _containers.RepeatedScalarFieldContainer[str]
    environments: _containers.RepeatedScalarFieldContainer[str]
    portfolios: _containers.RepeatedScalarFieldContainer[str]
    risk_profiles: _containers.RepeatedScalarFieldContainer[str]
    since: _timestamp_pb2.Timestamp
    until: _timestamp_pb2.Timestamp
    def __init__(self, events: _Optional[_Iterable[str]] = ..., strategies: _Optional[_Iterable[str]] = ..., symbols: _Optional[_Iterable[str]] = ..., statuses: _Optional[_Iterable[str]] = ..., sides: _Optional[_Iterable[str]] = ..., environments: _Optional[_Iterable[str]] = ..., portfolios: _Optional[_Iterable[str]] = ..., risk_profiles: _Optional[_Iterable[str]] = ..., since: _Optional[_Union[_timestamp_pb2.Timestamp, _Mapping]] = ..., until: _Optional[_Union[_timestamp_pb2.Timestamp, _Mapping]] = ...) -> None: ...

class DecisionCycleMetrics(_message.Message):
    __slots__ = ("values", "cycle_latency_p50_ms", "cycle_latency_p95_ms")
    class ValuesEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    VALUES_FIELD_NUMBER: _ClassVar[int]
    CYCLE_LATENCY_P50_MS_FIELD_NUMBER: _ClassVar[int]
    CYCLE_LATENCY_P95_MS_FIELD_NUMBER: _ClassVar[int]
    values: _containers.ScalarMap[str, float]
    cycle_latency_p50_ms: float
    cycle_latency_p95_ms: float
    def __init__(self, values: _Optional[_Mapping[str, float]] = ..., cycle_latency_p50_ms: _Optional[float] = ..., cycle_latency_p95_ms: _Optional[float] = ...) -> None: ...

class ListDecisionsRequest(_message.Message):
    __slots__ = ("limit", "cursor", "filters")
    LIMIT_FIELD_NUMBER: _ClassVar[int]
    CURSOR_FIELD_NUMBER: _ClassVar[int]
    FILTERS_FIELD_NUMBER: _ClassVar[int]
    limit: int
    cursor: int
    filters: DecisionJournalFilters
    def __init__(self, limit: _Optional[int] = ..., cursor: _Optional[int] = ..., filters: _Optional[_Union[DecisionJournalFilters, _Mapping]] = ...) -> None: ...

class ListDecisionsResponse(_message.Message):
    __slots__ = ("records", "cursor", "total", "has_more", "cycle_metrics")
    RECORDS_FIELD_NUMBER: _ClassVar[int]
    CURSOR_FIELD_NUMBER: _ClassVar[int]
    TOTAL_FIELD_NUMBER: _ClassVar[int]
    HAS_MORE_FIELD_NUMBER: _ClassVar[int]
    CYCLE_METRICS_FIELD_NUMBER: _ClassVar[int]
    records: _containers.RepeatedCompositeFieldContainer[DecisionRecordEntry]
    cursor: int
    total: int
    has_more: bool
    cycle_metrics: DecisionCycleMetrics
    def __init__(self, records: _Optional[_Iterable[_Union[DecisionRecordEntry, _Mapping]]] = ..., cursor: _Optional[int] = ..., total: _Optional[int] = ..., has_more: bool = ..., cycle_metrics: _Optional[_Union[DecisionCycleMetrics, _Mapping]] = ...) -> None: ...

class StreamDecisionsRequest(_message.Message):
    __slots__ = ("limit", "skip_snapshot", "poll_interval_seconds")
    LIMIT_FIELD_NUMBER: _ClassVar[int]
    SKIP_SNAPSHOT_FIELD_NUMBER: _ClassVar[int]
    POLL_INTERVAL_SECONDS_FIELD_NUMBER: _ClassVar[int]
    limit: int
    skip_snapshot: bool
    poll_interval_seconds: float
    def __init__(self, limit: _Optional[int] = ..., skip_snapshot: bool = ..., poll_interval_seconds: _Optional[float] = ...) -> None: ...

class StreamDecisionsSnapshot(_message.Message):
    __slots__ = ("records",)
    RECORDS_FIELD_NUMBER: _ClassVar[int]
    records: _containers.RepeatedCompositeFieldContainer[DecisionRecordEntry]
    def __init__(self, records: _Optional[_Iterable[_Union[DecisionRecordEntry, _Mapping]]] = ...) -> None: ...

class StreamDecisionsIncrement(_message.Message):
    __slots__ = ("record",)
    RECORD_FIELD_NUMBER: _ClassVar[int]
    record: DecisionRecordEntry
    def __init__(self, record: _Optional[_Union[DecisionRecordEntry, _Mapping]] = ...) -> None: ...

class StreamDecisionsUpdate(_message.Message):
    __slots__ = ("snapshot", "increment", "cycle_metrics")
    SNAPSHOT_FIELD_NUMBER: _ClassVar[int]
    INCREMENT_FIELD_NUMBER: _ClassVar[int]
    CYCLE_METRICS_FIELD_NUMBER: _ClassVar[int]
    snapshot: StreamDecisionsSnapshot
    increment: StreamDecisionsIncrement
    cycle_metrics: DecisionCycleMetrics
    def __init__(self, snapshot: _Optional[_Union[StreamDecisionsSnapshot, _Mapping]] = ..., increment: _Optional[_Union[StreamDecisionsIncrement, _Mapping]] = ..., cycle_metrics: _Optional[_Union[DecisionCycleMetrics, _Mapping]] = ...) -> None: ...

class HealthCheckRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class HealthCheckResponse(_message.Message):
    __slots__ = ("version", "git_commit", "started_at", "cloud_health")
    VERSION_FIELD_NUMBER: _ClassVar[int]
    GIT_COMMIT_FIELD_NUMBER: _ClassVar[int]
    STARTED_AT_FIELD_NUMBER: _ClassVar[int]
    CLOUD_HEALTH_FIELD_NUMBER: _ClassVar[int]
    version: str
    git_commit: str
    started_at: _timestamp_pb2.Timestamp
    cloud_health: CloudHealthSnapshot
    def __init__(self, version: _Optional[str] = ..., git_commit: _Optional[str] = ..., started_at: _Optional[_Union[_timestamp_pb2.Timestamp, _Mapping]] = ..., cloud_health: _Optional[_Union[CloudHealthSnapshot, _Mapping]] = ...) -> None: ...

class CloudWorkerHealth(_message.Message):
    __slots__ = ("name", "enabled", "last_run_at", "last_error", "interval_seconds")
    NAME_FIELD_NUMBER: _ClassVar[int]
    ENABLED_FIELD_NUMBER: _ClassVar[int]
    LAST_RUN_AT_FIELD_NUMBER: _ClassVar[int]
    LAST_ERROR_FIELD_NUMBER: _ClassVar[int]
    INTERVAL_SECONDS_FIELD_NUMBER: _ClassVar[int]
    name: str
    enabled: bool
    last_run_at: str
    last_error: str
    interval_seconds: int
    def __init__(self, name: _Optional[str] = ..., enabled: bool = ..., last_run_at: _Optional[str] = ..., last_error: _Optional[str] = ..., interval_seconds: _Optional[int] = ...) -> None: ...

class CloudHealthSnapshot(_message.Message):
    __slots__ = ("status", "updated_at", "workers")
    STATUS_FIELD_NUMBER: _ClassVar[int]
    UPDATED_AT_FIELD_NUMBER: _ClassVar[int]
    WORKERS_FIELD_NUMBER: _ClassVar[int]
    status: str
    updated_at: str
    workers: _containers.RepeatedCompositeFieldContainer[CloudWorkerHealth]
    def __init__(self, status: _Optional[str] = ..., updated_at: _Optional[str] = ..., workers: _Optional[_Iterable[_Union[CloudWorkerHealth, _Mapping]]] = ...) -> None: ...

class MarketplacePresetSummary(_message.Message):
    __slots__ = ("preset_id", "name", "version", "profile", "tags", "signature_verified", "source_path", "issues")
    PRESET_ID_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    PROFILE_FIELD_NUMBER: _ClassVar[int]
    TAGS_FIELD_NUMBER: _ClassVar[int]
    SIGNATURE_VERIFIED_FIELD_NUMBER: _ClassVar[int]
    SOURCE_PATH_FIELD_NUMBER: _ClassVar[int]
    ISSUES_FIELD_NUMBER: _ClassVar[int]
    preset_id: str
    name: str
    version: str
    profile: str
    tags: _containers.RepeatedScalarFieldContainer[str]
    signature_verified: bool
    source_path: str
    issues: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, preset_id: _Optional[str] = ..., name: _Optional[str] = ..., version: _Optional[str] = ..., profile: _Optional[str] = ..., tags: _Optional[_Iterable[str]] = ..., signature_verified: bool = ..., source_path: _Optional[str] = ..., issues: _Optional[_Iterable[str]] = ...) -> None: ...

class ListMarketplacePresetsRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class ListMarketplacePresetsResponse(_message.Message):
    __slots__ = ("presets",)
    PRESETS_FIELD_NUMBER: _ClassVar[int]
    presets: _containers.RepeatedCompositeFieldContainer[MarketplacePresetSummary]
    def __init__(self, presets: _Optional[_Iterable[_Union[MarketplacePresetSummary, _Mapping]]] = ...) -> None: ...

class ImportMarketplacePresetRequest(_message.Message):
    __slots__ = ("payload", "filename")
    PAYLOAD_FIELD_NUMBER: _ClassVar[int]
    FILENAME_FIELD_NUMBER: _ClassVar[int]
    payload: bytes
    filename: str
    def __init__(self, payload: _Optional[bytes] = ..., filename: _Optional[str] = ...) -> None: ...

class ImportMarketplacePresetResponse(_message.Message):
    __slots__ = ("preset",)
    PRESET_FIELD_NUMBER: _ClassVar[int]
    preset: MarketplacePresetSummary
    def __init__(self, preset: _Optional[_Union[MarketplacePresetSummary, _Mapping]] = ...) -> None: ...

class ExportMarketplacePresetRequest(_message.Message):
    __slots__ = ("preset_id", "format")
    PRESET_ID_FIELD_NUMBER: _ClassVar[int]
    FORMAT_FIELD_NUMBER: _ClassVar[int]
    preset_id: str
    format: str
    def __init__(self, preset_id: _Optional[str] = ..., format: _Optional[str] = ...) -> None: ...

class ExportMarketplacePresetResponse(_message.Message):
    __slots__ = ("payload", "filename", "preset", "format")
    PAYLOAD_FIELD_NUMBER: _ClassVar[int]
    FILENAME_FIELD_NUMBER: _ClassVar[int]
    PRESET_FIELD_NUMBER: _ClassVar[int]
    FORMAT_FIELD_NUMBER: _ClassVar[int]
    payload: bytes
    filename: str
    preset: MarketplacePresetSummary
    format: str
    def __init__(self, payload: _Optional[bytes] = ..., filename: _Optional[str] = ..., preset: _Optional[_Union[MarketplacePresetSummary, _Mapping]] = ..., format: _Optional[str] = ...) -> None: ...

class RemoveMarketplacePresetRequest(_message.Message):
    __slots__ = ("preset_id",)
    PRESET_ID_FIELD_NUMBER: _ClassVar[int]
    preset_id: str
    def __init__(self, preset_id: _Optional[str] = ...) -> None: ...

class RemoveMarketplacePresetResponse(_message.Message):
    __slots__ = ("removed",)
    REMOVED_FIELD_NUMBER: _ClassVar[int]
    removed: bool
    def __init__(self, removed: bool = ...) -> None: ...

class ActivateMarketplacePresetRequest(_message.Message):
    __slots__ = ("preset_id",)
    PRESET_ID_FIELD_NUMBER: _ClassVar[int]
    preset_id: str
    def __init__(self, preset_id: _Optional[str] = ...) -> None: ...

class ActivateMarketplacePresetResponse(_message.Message):
    __slots__ = ("preset",)
    PRESET_FIELD_NUMBER: _ClassVar[int]
    preset: MarketplacePresetSummary
    def __init__(self, preset: _Optional[_Union[MarketplacePresetSummary, _Mapping]] = ...) -> None: ...

class CloudAuthSignature(_message.Message):
    __slots__ = ("algorithm", "value", "key_id")
    ALGORITHM_FIELD_NUMBER: _ClassVar[int]
    VALUE_FIELD_NUMBER: _ClassVar[int]
    KEY_ID_FIELD_NUMBER: _ClassVar[int]
    algorithm: str
    value: str
    key_id: str
    def __init__(self, algorithm: _Optional[str] = ..., value: _Optional[str] = ..., key_id: _Optional[str] = ...) -> None: ...

class CloudChallengeRequest(_message.Message):
    __slots__ = ("fingerprint", "license_id")
    FINGERPRINT_FIELD_NUMBER: _ClassVar[int]
    LICENSE_ID_FIELD_NUMBER: _ClassVar[int]
    fingerprint: str
    license_id: str
    def __init__(self, fingerprint: _Optional[str] = ..., license_id: _Optional[str] = ...) -> None: ...

class CloudChallengeResponse(_message.Message):
    __slots__ = ("nonce", "ttl_seconds")
    NONCE_FIELD_NUMBER: _ClassVar[int]
    TTL_SECONDS_FIELD_NUMBER: _ClassVar[int]
    nonce: str
    ttl_seconds: int
    def __init__(self, nonce: _Optional[str] = ..., ttl_seconds: _Optional[int] = ...) -> None: ...

class CloudAuthRequest(_message.Message):
    __slots__ = ("fingerprint", "license_id", "nonce", "signature")
    FINGERPRINT_FIELD_NUMBER: _ClassVar[int]
    LICENSE_ID_FIELD_NUMBER: _ClassVar[int]
    NONCE_FIELD_NUMBER: _ClassVar[int]
    SIGNATURE_FIELD_NUMBER: _ClassVar[int]
    fingerprint: str
    license_id: str
    nonce: str
    signature: CloudAuthSignature
    def __init__(self, fingerprint: _Optional[str] = ..., license_id: _Optional[str] = ..., nonce: _Optional[str] = ..., signature: _Optional[_Union[CloudAuthSignature, _Mapping]] = ...) -> None: ...

class CloudAuthResponse(_message.Message):
    __slots__ = ("authorized", "session_token", "expires_at", "message")
    AUTHORIZED_FIELD_NUMBER: _ClassVar[int]
    SESSION_TOKEN_FIELD_NUMBER: _ClassVar[int]
    EXPIRES_AT_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    authorized: bool
    session_token: str
    expires_at: _timestamp_pb2.Timestamp
    message: str
    def __init__(self, authorized: bool = ..., session_token: _Optional[str] = ..., expires_at: _Optional[_Union[_timestamp_pb2.Timestamp, _Mapping]] = ..., message: _Optional[str] = ...) -> None: ...
