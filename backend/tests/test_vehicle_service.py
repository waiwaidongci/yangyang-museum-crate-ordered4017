"""End-to-end vehicle provisioning, sealing, late measurement and read-back.

Requires PostgreSQL and Redis through DATABASE_URL / REDIS_URL; tests are
skipped when either is absent so the repository stays runnable without Compose.
"""

import os
import uuid

import pytest

pytest.importorskip("psycopg")
pytest.importorskip("psycopg_pool")
fakeredis = pytest.importorskip("fakeredis")

DATABASE_URL = os.getenv("DATABASE_URL", "")
REDIS_URL = os.getenv("REDIS_URL", "")
pytestmark = pytest.mark.skipif(not DATABASE_URL or not REDIS_URL,
                                reason="PostgreSQL and Redis are required for service tests.")


@pytest.fixture(scope="module")
def context():
    import importlib

    import src.cache as cache
    cache.client = fakeredis.FakeRedis()
    cache.write_allowed = lambda *args, **kwargs: True
    for module in ("src.routes.auth", "src.routes.datasets", "src.routes.runs", "src.routes.vehicles"):
        importlib.import_module(module).write_allowed = lambda *args, **kwargs: True
    from fastapi.testclient import TestClient
    from src.app import app
    from src.database import pool
    from src.domain.fixture import sample_rows
    from src.models import runs, users
    from src.routes.reviews import ReviewInput
    from src.schemas.datasets import DatasetInput
    from src.schemas.runs import RunInput
    from src.security import password_digest
    from src.services import compute, publication
    from src.services.datasets import ingest

    with TestClient(app) as client:
        with pool.connection() as conn:
            for role in ("analyst", "reviewer", "reader"):
                users.insert(conn, role, role, password_digest("Local-museum-2026!"))
        item = ingest(DatasetInput(name=f"C42-vehicle-test-{uuid.uuid4()}", rows=sample_rows()), None)
        with pool.connection() as conn:
            analyst = users.by_username(conn, "analyst")["id"]
        run, _ = runs.submit(RunInput(dataset_id=item["id"]), analyst, None)
        compute.process_one()
        with pool.connection() as conn:
            record = runs.require_run(conn, run["id"])
            reviewer = users.by_username(conn, "reviewer")["id"]
        assert record["report"]["handoff"]["eligible"]
        publication.decide(run["id"], reviewer, ReviewInput(
            verdict="approve", note="local approval for the vehicle test"))
        with pool.connection() as conn:
            report = runs.require_run(conn, run["id"])["report"]
        yield {"client": client, "run_id": run["id"], "report": report}


def login(client, role):
    response = client.post("/api/auth/login", json={"username": role, "password": "Local-museum-2026!"})
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def provision(context, name):
    by_mm = {12: 0, 20: 0, 32: 0}
    for row in context["report"]["artifact"]["records"]:
        if not row["review"]:
            by_mm[row["recommended_liner_mm"]] += 1
    analyst = login(context["client"], "analyst")
    response = context["client"].post(
        f"/api/runs/{context['run_id']}/vehicles",
        headers={**analyst, "Idempotency-Key": f"{name}-{uuid.uuid4()}"},
        json={"name": name, "thin_count": by_mm[12], "standard_count": by_mm[20], "thick_count": by_mm[32]},
    )
    assert response.status_code == 201, response.text
    return response.json()["vehicle"]


def test_provision_conditions_probabilities(context):
    vehicle = provision(context, f"C42-car-{uuid.uuid4()}")
    assert vehicle["crates"]
    for crate in vehicle["crates"]:
        total = crate["thin_probability"] + crate["standard_probability"] + crate["thick_probability"]
        assert total == pytest.approx(1, abs=2e-6)
    assert sum(1 for crate in vehicle["crates"] if crate["pad_mm"]) == len(vehicle["crates"])


def test_pad_stock_is_exactly_one_set_per_crate(context):
    vehicle = provision(context, f"C42-stock-{uuid.uuid4()}")
    assert vehicle["stocked_sets"] == vehicle["sets_by_pad_thickness"]
    assert all(crate["pad_mm"] in (12, 20, 32) for crate in vehicle["crates"])


def test_seal_is_idempotent_and_deducts_once(context):
    vehicle = provision(context, f"C42-seal-{uuid.uuid4()}")
    client = context["client"]
    analyst = login(client, "analyst")
    crate = vehicle["crates"][0]["crate_id"]
    key = f"seal-{uuid.uuid4()}"
    first = client.post(f"/api/vehicles/{vehicle['id']}/seal",
                        headers={**analyst, "Idempotency-Key": key}, json={"crate_id": crate})
    assert first.status_code == 200
    again = client.post(f"/api/vehicles/{vehicle['id']}/seal",
                        headers={**analyst, "Idempotency-Key": key}, json={"crate_id": crate})
    assert again.status_code == 200
    assert again.json()["created"] is False
    assert again.json()["vehicle"]["sets_by_pad_thickness"] == first.json()["vehicle"]["sets_by_pad_thickness"]
    assert again.json()["vehicle"]["stocked_sets"] == first.json()["vehicle"]["stocked_sets"]


def test_late_measurement_updates_even_when_it_differs(context):
    vehicle = provision(context, f"C42-late-{uuid.uuid4()}")
    client = context["client"]
    analyst = login(client, "analyst")
    crate = vehicle["crates"][0]
    sealed = client.post(f"/api/vehicles/{vehicle['id']}/seal",
                         headers={**analyst, "Idempotency-Key": f"seal-{uuid.uuid4()}"},
                         json={"crate_id": crate["crate_id"]}).json()
    sealed_mm = sealed["event"]["detail"]["pad_mm"]
    target = 3 if sealed_mm != 32 else 1
    response = client.post(f"/api/vehicles/{vehicle['id']}/measurements",
                           headers={**analyst, "Idempotency-Key": f"measure-{uuid.uuid4()}"},
                           json={"crate_id": crate["crate_id"], "measured_tier": target})
    assert response.status_code == 200
    detail = response.json()
    assert detail["event"]["detail"]["pad_differed"] is True
    row = [item for item in detail["vehicle"]["crates"] if item["crate_id"] == crate["crate_id"]][0]
    assert row["measured"] is True
    assert [row["thin_probability"], row["standard_probability"], row["thick_probability"]][target - 1] == 1.0
    assert row["pad_mm"] == sealed_mm
    assert row["sealed_mm"] == sealed_mm
    assert detail["vehicle"]["sets_by_pad_thickness"] == detail["vehicle"]["stocked_sets"]


def test_readback_lists_every_crate_and_events(context):
    vehicle = provision(context, f"C42-read-{uuid.uuid4()}")
    response = context["client"].get(f"/api/vehicles/{vehicle['id']}", headers=login(context["client"], "reader"))
    assert response.status_code == 200
    detail = response.json()
    assert len(detail["crates"]) == len(vehicle["crates"])
    assert detail["sets_by_pad_thickness"]
    events = context["client"].get(f"/api/vehicles/{vehicle['id']}/events",
                                   headers=login(context["client"], "reader"))
    assert events.status_code == 200
