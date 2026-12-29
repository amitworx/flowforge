"""Regression tests for settlement retries, fail-closed settings reads, reservation expiry,

per-request token limits, and concurrent idempotent reservations.
"""

import concurrent.futures
import datetime
import threading

import pytest
from django.db import DatabaseError, connection, transaction

from flowforge.ai.governance.db.models import AIBudgetSettingsModel, AIReservationModel
from flowforge.ai.governance.db.repository import PostgreSQLBudgetRepository
from flowforge.ai.governance.exceptions import (
    AIBudgetExhaustedError,
    AIDuplicateSettlementError,
    AIGovernanceError,
    AIInvalidReservationStateError,
)
from flowforge.ai.governance.memory_repository import InMemoryBudgetRepository
from flowforge.ai.governance.models import (
    BudgetScope,
    BudgetScopeType,
    BudgetSettings,
    DispatchStatus,
    OverrunMarker,
    ReservationStatus,
)
from flowforge.ai.governance.policy import AIBudgetPolicyService

pytestmark = pytest.mark.django_db(transaction=True)

T0 = datetime.datetime(2026, 12, 1, 12, 0, 0, tzinfo=datetime.UTC)
GLOBAL = BudgetScope(scope_type=BudgetScopeType.GLOBAL)
TENANT = BudgetScope(scope_type=BudgetScopeType.TENANT, tenant_id="t-fix")


def _workflow(name):
    return BudgetScope(scope_type=BudgetScopeType.WORKFLOW, tenant_id="t-fix", workflow_id=name)


def _run(workflow, name):
    return BudgetScope(
        scope_type=BudgetScopeType.RUN, tenant_id="t-fix", workflow_id=workflow, run_id=name
    )


class Clock:
    def __init__(self):
        self.now = T0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += datetime.timedelta(seconds=seconds)


@pytest.fixture(params=["in_memory", "postgres"])
def repo(request):
    return InMemoryBudgetRepository() if request.param == "in_memory" else _pg()


def _pg():
    return PostgreSQLBudgetRepository()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def service(repo, clock):
    return AIBudgetPolicyService(repo, clock=clock)


def _reserve(service, scope=TENANT, prompt=30, completion=30, **kwargs):
    return service.reserve(
        scope=scope,
        provider="mock",
        model="m1",
        estimated_prompt_tokens=prompt,
        estimated_completion_tokens=completion,
        estimated_cost_micros=kwargs.pop("cost", 0),
        **kwargs,
    )


def _snapshot(repo, *scopes):
    return [
        (repo.get_aggregate_usage(s), repo.get_active_reserved_usage(s), repo.get_ledger_entries(s))
        for s in scopes
    ]


# --- 1. Settlement retries -------------------------------------------------------------------


def test_identical_settlement_retry_returns_original(repo, service, clock):
    repo.set_budget_settings(BudgetSettings(scope=TENANT, max_total_tokens=100))
    res = _reserve(service)
    settle = {
        "reservation_id": res.reservation_id,
        "scope": TENANT,
        "actual_prompt_tokens": 30,
        "actual_completion_tokens": 30,
    }
    first = service.settle(**settle)
    before = _snapshot(repo, TENANT, GLOBAL)

    clock.advance(5)
    assert service.settle(**settle) == first
    assert first.overrun_marker == OverrunMarker.NONE
    assert _snapshot(repo, TENANT, GLOBAL) == before

    with pytest.raises(AIDuplicateSettlementError):
        service.settle(**{**settle, "actual_prompt_tokens": 29, "actual_completion_tokens": 31})
    assert _snapshot(repo, TENANT, GLOBAL) == before


def test_overrun_settlement_retry_raises_overrun_again(repo, service):
    repo.set_budget_settings(BudgetSettings(scope=TENANT, max_total_tokens=100))
    res = _reserve(service)
    settle = {
        "reservation_id": res.reservation_id,
        "scope": TENANT,
        "actual_prompt_tokens": 70,
        "actual_completion_tokens": 80,
    }
    with pytest.raises(AIBudgetExhaustedError) as first:
        service.settle(**settle)
    before = _snapshot(repo, TENANT)

    with pytest.raises(AIBudgetExhaustedError) as retry:
        service.settle(**settle)
    assert retry.value.details == first.value.details
    assert str(retry.value) == str(first.value)
    assert _snapshot(repo, TENANT) == before

    # The retry reports the original outcome even if the policy has since been relaxed.
    repo.set_budget_settings(
        BudgetSettings(scope=TENANT, max_total_tokens=100, allow_overrun=True, version=2)
    )
    with pytest.raises(AIBudgetExhaustedError):
        service.settle(**settle)

    with pytest.raises(AIDuplicateSettlementError):
        service.settle(**{**settle, "actual_completion_tokens": 81})


def test_allowed_overrun_settlement_retry_returns_original(repo, service):
    repo.set_budget_settings(BudgetSettings(scope=TENANT, max_total_tokens=100, allow_overrun=True))
    res = _reserve(service)
    settle = {
        "reservation_id": res.reservation_id,
        "scope": TENANT,
        "actual_prompt_tokens": 70,
        "actual_completion_tokens": 80,
    }
    first = service.settle(**settle)
    assert (first.overrun_marker, first.overrun_tokens) == (OverrunMarker.TOKENS_OVERRUN, 50)
    assert service.settle(**settle) == first


@pytest.mark.parametrize("identical", [True, False])
def test_postgres_concurrent_settlements_of_one_reservation(identical):
    repo = _pg()
    service = AIBudgetPolicyService(repo)
    repo.set_budget_settings(BudgetSettings(scope=TENANT, max_total_tokens=100))
    res = _reserve(service)

    def settle(i):
        extra = 0 if identical else i
        return service.settle(
            reservation_id=res.reservation_id,
            scope=TENANT,
            actual_prompt_tokens=30 + extra,
            actual_completion_tokens=30,
        )

    results, errors = _run_threads(settle, 6)
    assert len({r.settlement_id for r in results}) == 1
    if identical:
        assert len(results) == 6
    else:
        assert len(results) == 1
        assert {type(e) for e in errors} == {AIDuplicateSettlementError}
    assert repo.get_aggregate_usage(TENANT)[:2] == (1, results[0].actual_total_tokens)
    assert repo.get_active_reserved_usage(TENANT) == (0, 0, 0)


# --- 2. Settings reads fail closed -----------------------------------------------------------


@pytest.mark.parametrize("error", [DatabaseError, RuntimeError])
def test_settings_read_failure_fails_closed(monkeypatch, error):
    repo = _pg()
    service = AIBudgetPolicyService(repo)
    repo.set_budget_settings(BudgetSettings(scope=TENANT, denied_providers=("mock",)))

    def fail(*_args, **_kwargs):
        raise error("password=hunter2")

    with monkeypatch.context() as m:
        m.setattr(AIBudgetSettingsModel.objects, "filter", fail)
        with pytest.raises(AIGovernanceError) as exc:
            _reserve(service)
    assert "hunter2" not in f"{exc.value!s}{exc.value!r}{exc.value.details}"
    assert exc.value.__suppress_context__
    assert not AIReservationModel.objects.exists()


def test_corrupt_settings_row_fails_closed():
    repo = _pg()
    repo.set_budget_settings(BudgetSettings(scope=TENANT, denied_providers=("mock",)))
    AIBudgetSettingsModel.objects.update(allowed_providers=7)
    with pytest.raises(AIGovernanceError):
        _reserve(AIBudgetPolicyService(repo))


# --- 3. Expired reservations free capacity ---------------------------------------------------


def test_expired_undispatched_reservation_is_reclaimed_at_every_level(repo, service, clock):
    repo.set_budget_settings(BudgetSettings(scope=TENANT, max_calls=1))
    old_scope, new_scope = _run("wf-a", "run-a"), _run("wf-b", "run-b")
    old = _reserve(service, old_scope, cost=9, ttl_seconds=60)

    clock.advance(60)  # exactly at the deadline: not yet past it
    with pytest.raises(AIBudgetExhaustedError):
        _reserve(service, new_scope)

    clock.advance(1)
    new = _reserve(service, new_scope, prompt=1, completion=2, cost=4)
    assert new.status == ReservationStatus.PENDING

    expired = repo.get_reservation_by_id(old.reservation_id, scope=old_scope)
    assert expired.status == ReservationStatus.EXPIRED
    for s in (old_scope, _workflow("wf-a")):
        assert repo.get_active_reserved_usage(s) == (0, 0, 0)
    for s in (GLOBAL, TENANT, _workflow("wf-b"), new_scope):
        assert repo.get_active_reserved_usage(s) == (1, 3, 4)

    events = [e for e in repo.get_ledger_entries(old_scope) if e.event_type == "expiration"]
    assert len(events) == 1
    assert events[0].idempotency_key == old.idempotency_key
    assert events[0].timestamp == clock.now
    assert (events[0].calls_delta, events[0].tokens_delta, events[0].cost_micros_delta) == (0, 0, 0)

    with pytest.raises(AIInvalidReservationStateError):
        service.settle(
            reservation_id=old.reservation_id,
            scope=old_scope,
            actual_prompt_tokens=1,
            actual_completion_tokens=1,
        )


@pytest.mark.parametrize(
    "path",
    [
        [DispatchStatus.DISPATCH_STARTED],
        [DispatchStatus.DISPATCH_STARTED, DispatchStatus.RESPONSE_RECEIVED],
        [DispatchStatus.DISPATCH_STARTED, DispatchStatus.RESPONSE_LOST],
        [DispatchStatus.DISPATCH_STARTED, DispatchStatus.BILLING_UNCERTAIN],
    ],
)
def test_expired_but_dispatched_reservation_stays_reserved(repo, service, clock, path):
    repo.set_budget_settings(BudgetSettings(scope=TENANT, max_calls=1))
    res = _reserve(service, ttl_seconds=60)
    current = DispatchStatus.NOT_DISPATCHED
    for target in path:
        repo.transition_dispatch_status(
            reservation_id=res.reservation_id,
            scope=TENANT,
            from_status=current,
            to_status=target,
            attempt_number=1,
        )
        current = target

    clock.advance(3600)
    with pytest.raises(AIBudgetExhaustedError):
        _reserve(service)
    kept = repo.get_reservation_by_id(res.reservation_id, scope=TENANT)
    assert kept.status == ReservationStatus.PENDING
    assert repo.get_active_reserved_usage(TENANT) == (1, 60, 0)


def test_refused_reservation_leaves_expired_state_untouched(repo, service, clock):
    repo.set_budget_settings(BudgetSettings(scope=TENANT, max_total_tokens=100))
    res = _reserve(service, ttl_seconds=60)
    before = _snapshot(repo, TENANT, GLOBAL)
    clock.advance(61)
    with pytest.raises(AIBudgetExhaustedError):
        _reserve(service, prompt=101, completion=0)
    assert _snapshot(repo, TENANT, GLOBAL) == before
    kept = repo.get_reservation_by_id(res.reservation_id, scope=TENANT)
    assert kept.status == ReservationStatus.PENDING


def test_reservations_without_ttl_never_expire(repo, service, clock):
    repo.set_budget_settings(BudgetSettings(scope=TENANT, max_calls=1))
    _reserve(service)
    clock.advance(10**8)
    with pytest.raises(AIBudgetExhaustedError):
        _reserve(service)


def test_postgres_reclaim_does_not_wait_for_a_locked_reservation():
    """Settle/release lock a reservation before the counters, so reclaiming must skip it."""
    clock = Clock()
    repo = _pg()
    service = AIBudgetPolicyService(repo, clock=clock)
    old = _reserve(service, ttl_seconds=60)
    clock.advance(61)

    def reserve(_i):
        with connection.cursor() as cursor:
            cursor.execute("SET lock_timeout = '3s'")
        return _reserve(service)

    with transaction.atomic():
        AIReservationModel.objects.select_for_update().get(reservation_id=old.reservation_id)
        results, errors = _run_threads(reserve, 1)
    assert not errors
    assert len(results) == 1
    assert (
        AIReservationModel.objects.get(reservation_id=old.reservation_id).status
        == ReservationStatus.PENDING.value
    )
    assert repo.get_active_reserved_usage(TENANT)[0] == 2


def test_postgres_reclaim_races_release_without_losing_counts():
    clock = Clock()
    repo = _pg()
    service = AIBudgetPolicyService(repo, clock=clock)
    old = [_reserve(service, _run("wf", f"r{i}"), ttl_seconds=60) for i in range(8)]
    clock.advance(61)

    def work(i):
        if i % 2:
            return _reserve(service, _run("wf-new", f"n{i}"))
        return service.release(reservation_id=old[i // 2].reservation_id, scope=old[i // 2].scope)

    results, errors = _run_threads(work, 16)
    # A release may lose the race to expiry, which is reported as an invalid state.
    assert {type(e) for e in errors} <= {AIInvalidReservationStateError}
    assert sum(r.status == ReservationStatus.PENDING for r in results) == 8

    _reserve(service, _run("wf-new", "last"))
    assert repo.get_active_reserved_usage(TENANT) == (9, 9 * 60, 0)
    assert repo.get_active_reserved_usage(GLOBAL) == (9, 9 * 60, 0)
    assert repo.get_active_reserved_usage(_workflow("wf")) == (0, 0, 0)


# --- 4. Per-request prompt and completion limits ---------------------------------------------


@pytest.mark.parametrize("limited", [GLOBAL, TENANT, _workflow("wf"), _run("wf", "run")])
@pytest.mark.parametrize("name", ["max_prompt_tokens", "max_completion_tokens"])
def test_per_request_token_limits_at_every_level(repo, service, limited, name):
    repo.set_budget_settings(BudgetSettings(scope=limited, **{name: 10}))
    scope = _run("wf", "run")
    field = name.removeprefix("max_").removesuffix("_tokens")
    sizes = {"prompt": 50, "completion": 50}

    with pytest.raises(AIBudgetExhaustedError) as exc:
        _reserve(service, scope, **{**sizes, field: 11})
    assert exc.value.details == {
        "limit_name": name,
        "requested_value": 11,
        "current_value": 0,
        "limit_value": 10,
    }
    assert str(exc.value) != "AI budget limit exhausted"
    assert repo.get_active_reserved_usage(scope) == (0, 0, 0)

    # The limit applies to each request, not to the running total.
    for _ in range(3):
        _reserve(service, scope, **{**sizes, field: 10})


# --- 5. Concurrent reservations with one idempotency key -------------------------------------


@pytest.mark.parametrize("identical", [True, False])
def test_postgres_concurrent_reservations_with_same_key(identical):
    repo = _pg()
    service = AIBudgetPolicyService(repo)
    repo.set_budget_settings(BudgetSettings(scope=TENANT, max_calls=1))

    def reserve(i):
        return _reserve(service, prompt=30 if identical else 30 + i, idempotency_key="same-key")

    results, errors = _run_threads(reserve, 10)
    assert len({r.reservation_id for r in results}) == 1
    if identical:
        assert not errors
        assert len(results) == 10
    else:
        assert len(results) == 1
        assert {type(e) for e in errors} == {AIDuplicateSettlementError}
    assert repo.get_active_reserved_usage(TENANT)[0] == 1
    assert [e.event_type for e in repo.get_ledger_entries(TENANT)] == ["reservation"]


def _run_threads(work, count):
    """Run work(i) on `count` threads released together; return (results, errors)."""
    barrier = threading.Barrier(count)
    results, errors = [], []

    def target(i):
        try:
            connection.ensure_connection()
            barrier.wait(timeout=30)
            results.append(work(i))
        except Exception as exc:
            errors.append(exc)
        finally:
            connection.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
        futures = [pool.submit(target, i) for i in range(count)]
        concurrent.futures.wait(futures)
    return results, errors
