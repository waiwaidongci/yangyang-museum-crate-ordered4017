"""Vehicle provisioning, sealing, late measurements and read-back.

A vehicle is provisioned from an approved run.  Every unsealed crate in that
release brings its approved three-tier vector; the operator also enters the
measured number of crates in each tier, because the loading ledger recorded the
counts but lost the crate-number cross-reference.  Those vectors are treated as
independent estimates and conditioned on the whole-vehicle tier counts, which
yields each crate's posterior probability of thin, standard and thick.

One pad set was stocked per crate, so the surplus still available by thickness
is the measured count per tier minus the pads already sealed into crates.
Sealed pads travel with their crate and are never tier evidence; surplus sets
are assigned to unsealed crates so the expected number of crates wearing the
correct thickness is maximal.

A late measurement is truth even when it disagrees with the pad already issued:
it replaces that crate's estimate, the whole-vehicle probabilities are
recomputed and the surplus sets reassigned.  Seals and measurements lock the
vehicle row, so they are settled in confirmation order.  A retried seal or
measurement identified by its idempotency key returns the original confirmation
and never deducts another set.
"""

from psycopg.errors import UniqueViolation

from src.database import pool
from src.domain import vehicle as joint
from src.domain.numeric import number
from src.enums import Verdict
from src.errors import Problem
from src.models import audit, runs, vehicles


TIERS = (1, 2, 3)
PAD_MM = {1: 12, 2: 20, 3: 32}
TIER_MM = {12: 1, 20: 2, 32: 3}


def _present(record):
    return {key: record[key] for key in (
        "id", "name", "run_id", "dataset_id", "thin_count", "standard_count", "thick_count",
        "sequence", "created_at",
    )}


def _event(record, created=True):
    return {
        "id": record["id"], "kind": record["kind"], "crate_id": record["crate_id"],
        "detail": record["detail"], "created": created, "confirmed_at": record["confirmed_at"],
    }


def _approved_run(conn, run_id):
    run = runs.require_run(conn, run_id, lock=True)
    review = runs.fetch_review(conn, run_id)
    if run["state"] != "succeeded":
        raise Problem(409, "run_not_complete", "A vehicle requires a successful run.")
    if review is None or review["verdict"] != Verdict.APPROVE:
        raise Problem(409, "release_not_approved", "A vehicle requires reviewer approval.")
    return run


def _candidates(report):
    """Crates awaiting their pad in the approved release.

    A crate flagged for fixture recheck keeps its detection result but is not
    issued a pad from this release, so it does not travel on the vehicle and
    does not enter the per-tier counts.
    """
    return [row for row in report["artifact"]["records"] if not row["review"]]


def _release_prior(row):
    return [row["thin_probability"], row["standard_probability"], row["thick_probability"]]


def _stored_prior(row):
    return [row["approved_thin_probability"], row["approved_standard_probability"],
            row["approved_thick_probability"]]


def _counts(record):
    return [record["thin_count"], record["standard_count"], record["thick_count"]]


def _residual_counts(record, crates):
    """Tier counts the vehicle still has to place on crates without a measurement.

    Confirmed measurements are truth and are taken off the stocked counts.  If
    measurements overrun the loading ledger the residual cannot be negative or
    exceed the unmeasured crates, because the joint conditioning needs three
    counts that sum to the number of crates still undecided.  The shortfall or
    excess is absorbed by the bucket with the most ledger support.
    """
    counts = _counts(record)
    measured = [0, 0, 0]
    unmeasured = 0
    for row in crates:
        if row["measured_tier"] is None:
            unmeasured += 1
        else:
            measured[row["measured_tier"] - 1] += 1
    residual = [max(0, count - used) for count, used in zip(counts, measured)]
    difference = sum(residual) - unmeasured
    if difference:
        index = max(range(3), key=lambda item: residual[item])
        residual[index] = max(0, residual[index] - difference) if difference > 0 else (
            residual[index] - difference)
    return residual


def _stock(record, crates):
    """Surplus pad sets by tier: stocked count per tier minus pads already sealed."""
    stock = _counts(record)
    for row in crates:
        if row["sealed_mm"] is not None:
            stock[TIER_MM[row["sealed_mm"]] - 1] -= 1
    return [max(0, value) for value in stock]


def _layout(record, crates):
    """Posterior marginals for every crate and surplus pads for unsealed crates.

    Measured crates are truth and carry a degenerate vector.  The remaining
    crates are conditioned jointly on the counts the vehicle still has to place.
    Every surplus set stays available to any unsealed crate, and sealed pads
    travel with their crate, so allocation is over the full remaining stock.
    """
    marginals = []
    for row in crates:
        if row["measured_tier"] is None:
            marginals.append(None)
        else:
            vector = [0.0, 0.0, 0.0]
            vector[row["measured_tier"] - 1] = 1.0
            marginals.append(vector)
    unknown = [index for index, row in enumerate(crates) if row["measured_tier"] is None]
    if unknown:
        try:
            posts = joint.posterior([_stored_prior(crates[index]) for index in unknown],
                                    _residual_counts(record, crates))
        except ValueError as error:
            raise Problem(409, "tier_counts_inconsistent", str(error)) from None
        for index, probabilities in zip(unknown, posts):
            marginals[index] = probabilities
    unsealed = [index for index, row in enumerate(crates) if row["sealed_mm"] is None]
    pads = [0] * len(crates)
    if unsealed:
        picks = joint.allocate([marginals[index] for index in unsealed],
                               _stock(record, crates))
        for index, tier in zip(unsealed, picks):
            pads[index] = tier
    return marginals, pads


def _expected(record, crates, marginals, pads):
    total = 0.0
    for index, row in enumerate(crates):
        tier = TIER_MM[row["sealed_mm"]] if row["sealed_mm"] is not None else pads[index]
        if tier:
            total += marginals[index][tier - 1]
    return total


def readback(conn, record, events=None):
    crates = vehicles.crates(conn, record["id"])
    marginals, pads = _layout(record, crates)
    rows = []
    for index, row in enumerate(crates):
        probabilities = marginals[index]
        best = max(range(3), key=lambda item: probabilities[item]) + 1
        pad_mm = row["sealed_mm"] if row["sealed_mm"] is not None else (
            PAD_MM[pads[index]] if pads[index] else None)
        known = row["measured_tier"] is not None
        rows.append({
            "crate_id": row["crate_id"], "position": row["position"],
            "approved_thin_probability": number(row["approved_thin_probability"]),
            "approved_standard_probability": number(row["approved_standard_probability"]),
            "approved_thick_probability": number(row["approved_thick_probability"]),
            "measured": known,
            "thin_probability": number(probabilities[0]),
            "standard_probability": number(probabilities[1]),
            "thick_probability": number(probabilities[2]),
            "expected_tier": number(probabilities[0] + 2 * probabilities[1] + 3 * probabilities[2]),
            "recommended_mm": PAD_MM[best],
            "measured_tier": row["measured_tier"],
            "sealed": row["sealed_mm"] is not None,
            "sealed_mm": row["sealed_mm"],
            "pad_mm": pad_mm,
        })
    counts = _counts(record)
    thickness = {f"{mm}mm": sum(1 for row in rows if row["pad_mm"] == mm) for mm in (12, 20, 32)}
    if events is None:
        events = vehicles.events(conn, record["id"], 100, 0)
    return {
        **_present(record), "crates": rows, "sets_by_pad_thickness": thickness,
        "expected_correct_crates": number(_expected(record, crates, marginals, pads)),
        "unsealed_crates": sum(1 for row in crates if row["sealed_mm"] is None),
        "measured_crates": sum(1 for row in crates if row["measured_tier"] is not None),
        "stocked_sets": {"12mm": counts[0], "20mm": counts[1], "32mm": counts[2]},
        "events": [_event(item) for item in events],
    }


def provision(run_id, data, actor_id, key):
    with pool.connection() as conn:
        run = _approved_run(conn, run_id)
        if key is not None:
            prior = vehicles.by_key(conn, actor_id, key)
            if prior is not None:
                if (prior["run_id"] != run_id or prior["name"] != data.name
                        or _counts(prior) != [data.thin_count, data.standard_count, data.thick_count]):
                    raise Problem(409, "request_key_conflict",
                                  "Use a different idempotency key for this vehicle.")
                return {"created": False, "vehicle": readback(conn, prior)}
        if vehicles.by_name(conn, data.name) is not None:
            raise Problem(409, "vehicle_name_conflict",
                          "That name already identifies a provisioned vehicle.")
        candidates = _candidates(run["report"])
        counts = [data.thin_count, data.standard_count, data.thick_count]
        if sum(counts) != len(candidates):
            raise Problem(422, "tier_count_mismatch",
                          f"The three tier counts must sum to the {len(candidates)} crates "
                          "in the approved release.")
        try:
            record, created = vehicles.insert_vehicle(
                conn, data.name, run_id, run["dataset_id"], counts, actor_id, key,
            )
        except UniqueViolation:
            raise Problem(409, "vehicle_name_conflict",
                          "That name already identifies a provisioned vehicle.") from None
        if not created:
            if record is None:
                raise Problem(409, "vehicle_request_in_progress",
                              "The same provisioning request is still being confirmed. Retry shortly.")
            return {"created": False, "vehicle": readback(conn, record)}
        for position, row in enumerate(candidates):
            vehicles.insert_crate(conn, record["id"], row["id"], position, _release_prior(row))
        audit.record(conn, actor_id, "vehicle.provisioned", record["id"],
                     {"run_id": str(run_id), "crates": len(candidates), "counts": counts})
        return {"created": True, "vehicle": readback(conn, record)}


def _loaded(conn, record, crate_id):
    row = vehicles.crate(conn, record["id"], crate_id)
    if row is None:
        raise Problem(422, "crate_unknown", "That crate number is not loaded on this vehicle.")
    return row


def seal(vehicle_id, data, actor_id, key):
    with pool.connection() as conn:
        record = vehicles.require(conn, vehicle_id, lock=True)
        if key is not None:
            prior = vehicles.event_by_key(conn, vehicle_id, key)
            if prior is not None:
                if prior["kind"] != "seal" or prior["crate_id"] != data.crate_id:
                    raise Problem(409, "request_key_conflict",
                                  "Use a different idempotency key for this seal.")
                if data.pad_mm is not None and data.pad_mm != prior["detail"].get("pad_mm"):
                    raise Problem(409, "request_key_conflict",
                                  "That idempotency key already confirmed a different pad thickness.")
                return {"created": False, "event": _event(prior, False),
                        "vehicle": readback(conn, record)}
        row = _loaded(conn, record, data.crate_id)
        if row["sealed_mm"] is not None:
            if data.pad_mm is not None and data.pad_mm != row["sealed_mm"]:
                raise Problem(409, "crate_already_sealed",
                              f"That crate is already sealed with {row['sealed_mm']} mm.")
            prior = vehicles.event_for_crate(conn, vehicle_id, "seal", data.crate_id)
            return {"created": False, "event": _event(prior, False),
                    "vehicle": readback(conn, record)}
        crates = vehicles.crates(conn, vehicle_id)
        marginals, pads = _layout(record, crates)
        index = [item["crate_id"] for item in crates].index(data.crate_id)
        planned = pads[index]
        chosen = data.pad_mm if data.pad_mm is not None else (PAD_MM[planned] if planned else None)
        if chosen is None:
            raise Problem(409, "no_surplus_pad",
                          "No surplus pad set is earmarked for this crate.")
        if chosen not in TIER_MM:
            raise Problem(422, "invalid_pad_thickness",
                          "A pad set is 12 mm, 20 mm or 32 mm.")
        tier = TIER_MM[chosen]
        available = _stock(record, crates)
        if available[tier - 1] <= 0:
            raise Problem(409, "pad_out_of_stock", f"No {chosen} mm surplus set remains.")
        sequence = vehicles.next_sequence(conn, vehicle_id)
        vehicles.set_sealed(conn, vehicle_id, data.crate_id, chosen, sequence)
        detail = {"pad_mm": chosen, "planned_mm": PAD_MM[planned] if planned else None,
                  "crate_position": row["position"]}
        event = vehicles.insert_event(conn, vehicle_id, sequence, "seal", data.crate_id,
                                      detail, actor_id, key)
        audit.record(conn, actor_id, "vehicle.sealed", vehicle_id,
                     {"crate_id": data.crate_id, "pad_mm": chosen, "sequence": sequence})
        return {"created": True, "event": _event(event), "vehicle": readback(conn, record)}


def measure(vehicle_id, data, actor_id, key):
    with pool.connection() as conn:
        record = vehicles.require(conn, vehicle_id, lock=True)
        if key is not None:
            prior = vehicles.event_by_key(conn, vehicle_id, key)
            if prior is not None:
                if prior["kind"] != "measurement" or prior["crate_id"] != data.crate_id:
                    raise Problem(409, "request_key_conflict",
                                  "Use a different idempotency key for this measurement.")
                return {"created": False, "event": _event(prior, False),
                        "vehicle": readback(conn, record)}
        row = _loaded(conn, record, data.crate_id)
        if row["measured_tier"] is not None:
            if row["measured_tier"] != data.measured_tier:
                raise Problem(409, "crate_already_measured",
                              "A crate records one confirmed measurement per crate.")
            prior = vehicles.event_for_crate(conn, vehicle_id, "measurement", data.crate_id)
            return {"created": False, "event": _event(prior, False),
                    "vehicle": readback(conn, record)}
        sequence = vehicles.next_sequence(conn, vehicle_id)
        vehicles.set_measured(conn, vehicle_id, data.crate_id, data.measured_tier, sequence)
        detail = {"measured_tier": data.measured_tier,
                  "measured_mm": PAD_MM[data.measured_tier],
                  "sealed_mm": row["sealed_mm"], "crate_position": row["position"],
                  "pad_differed": row["sealed_mm"] is not None
                  and row["sealed_mm"] != PAD_MM[data.measured_tier]}
        event = vehicles.insert_event(conn, vehicle_id, sequence, "measurement", data.crate_id,
                                      detail, actor_id, key)
        audit.record(conn, actor_id, "vehicle.measured", vehicle_id,
                     {"crate_id": data.crate_id, "measured_tier": data.measured_tier,
                      "sealed_mm": row["sealed_mm"], "sequence": sequence})
        return {"created": True, "event": _event(event), "vehicle": readback(conn, record)}


def list_vehicles(limit, offset):
    with pool.connection() as conn:
        return [_present(record) for record in vehicles.list_vehicles(conn, limit, offset)]


def detail(vehicle_id):
    with pool.connection() as conn:
        return readback(conn, vehicles.require(conn, vehicle_id))


def events(vehicle_id, limit, offset):
    with pool.connection() as conn:
        record = vehicles.require(conn, vehicle_id)
        return [_event(item) for item in vehicles.events(conn, record["id"], limit, offset)]
