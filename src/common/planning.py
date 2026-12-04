"""Solve sealed-unit and station assignments for task authoring and evaluation. Run worldleague generate --help."""

from collections.abc import Mapping
from itertools import product
import math
from numbers import Real


_EPS = 1e-8


def _map(value):
    return value if isinstance(value, Mapping) else {}


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def enumerate_allocations(quantities, orders):
    """Return every exact sealed-unit assignment, including interchangeable subsets.

    Each returned mapping assigns every unit to an order name or ``stock``.
    Quantities are positive integers; demands are nonnegative integers. This
    deliberately small exhaustive reference is bounded to ten units/four orders.
    """
    if not isinstance(quantities, Mapping) or not isinstance(orders, Mapping):
        raise ValueError("quantities and orders must be mappings")
    if len(quantities) > 10 or len(orders) > 4 or "stock" in orders:
        raise ValueError("enumeration supports at most ten units/four orders and reserves stock")
    if any(type(q) is not int or q <= 0 for q in quantities.values()):
        raise ValueError("sealed-unit quantities must be positive integers")
    if any(type(q) is not int or q < 0 for q in orders.values()):
        raise ValueError("order quantities must be nonnegative integers")
    names, destinations = list(quantities), [*orders, "stock"]
    results = []
    for assignment in product(destinations, repeat=len(names)):
        totals = {region: 0 for region in orders}
        for name, region in zip(names, assignment):
            if region != "stock":
                totals[region] += quantities[name]
        if totals == dict(orders):
            results.append(dict(zip(names, assignment)))
    return results


def enumerate_schedules(jobs, handling_s):
    """Enumerate all optimal earliest-operation schedules in a small abstract model.

    One robot performs sequential ``load`` and ``unload_deliver`` operations,
    each costing ``handling_s`` simulation seconds. A station is reserved from
    load start through unload/delivery end. Processing starts at load end and
    may overlap robot handling on another station. Unloading starts only after
    processing. At most five jobs are accepted so the enumeration is bounded.
    These witnesses are lower-bound planning references, not motor guarantees.
    """
    handling = _number(handling_s)
    if not isinstance(jobs, Mapping) or not jobs or len(jobs) > 5 or handling is None or handling <= 0:
        raise ValueError("schedules require one to five jobs and positive finite handling_s")
    normalized = {}
    for name, spec in jobs.items():
        spec = _map(spec)
        duration, station = _number(spec.get("duration_s")), spec.get("station")
        if duration is None or duration < 0 or not isinstance(station, str) or not station:
            raise ValueError("every job needs a station and nonnegative finite duration_s")
        normalized[name] = (station, duration)
    best, witnesses = math.inf, []
    examined = 0

    def visit(now, unloaded, active, delivered, operations):
        nonlocal best, witnesses, examined
        examined += 1
        if now > best + _EPS:
            return
        if len(delivered) == len(normalized):
            if now < best - _EPS:
                best, witnesses = now, []
            witnesses.append(operations)
            return
        for name, (station, duration) in normalized.items():
            if name in unloaded and station not in active:
                end = now + handling
                operation = {"operation": "load", "job": name, "station": station,
                             "start_s": now, "end_s": end, "processing_complete_s": end + duration}
                visit(end, unloaded - {name}, {**active, station: (name, end + duration)},
                      delivered, [*operations, operation])
            elif station in active and active[station][0] == name:
                start = max(now, active[station][1])
                end = start + handling
                operation = {"operation": "unload_deliver", "job": name, "station": station,
                             "start_s": start, "end_s": end}
                remaining = {key: value for key, value in active.items() if key != station}
                visit(end, unloaded, remaining, delivered | {name}, [*operations, operation])

    visit(0., set(normalized), {}, set(), [])
    return {"model": "abstract_single_robot_handling_v1", "optimal_makespan_s": best,
            "witnesses": witnesses, "search_nodes": examined, "enumeration_complete": True,
            "native_motor_timing_certified": False}
