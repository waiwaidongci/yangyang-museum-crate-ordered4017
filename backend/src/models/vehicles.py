"""Persistence for touring vehicles, their crates and confirmable events."""

from uuid import uuid4

from psycopg.types.json import Jsonb

from src.errors import Problem


VEHICLE = ("id, name, run_id, dataset_id, thin_count, standard_count, thick_count, "
           "sequence, request_key, created_at")
CRATE = ("vehicle_id, crate_id, position, approved_thin_probability, "
         "approved_standard_probability, approved_thick_probability, measured_tier, "
         "measured_sequence, measured_at, sealed_mm, sealed_sequence, sealed_at")
EVENT = ("id, vehicle_id, sequence, kind, crate_id, detail, request_key, actor_id, confirmed_at")


def insert_vehicle(conn, name, run_id, dataset_id, counts, actor_id, key):
    created = conn.execute(
        f"""INSERT INTO vehicles(id,name,run_id,dataset_id,thin_count,standard_count,thick_count,
        created_by,request_key)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(created_by,request_key) DO NOTHING
        RETURNING {VEHICLE}""",
        (uuid4(), name, run_id, dataset_id, *counts, actor_id, key),
    ).fetchone()
    if created is not None:
        return created, True
    return by_key(conn, actor_id, key), False


def by_key(conn, actor_id, key):
    return conn.execute(
        f"SELECT {VEHICLE} FROM vehicles WHERE created_by=%s AND request_key=%s",
        (actor_id, key),
    ).fetchone()


def by_name(conn, name):
    return conn.execute(f"SELECT {VEHICLE} FROM vehicles WHERE name=%s", (name,)).fetchone()


def require(conn, vehicle_id, *, lock=False):
    statement = f"SELECT {VEHICLE} FROM vehicles WHERE id=%s"
    if lock:
        statement += " FOR UPDATE"
    record = conn.execute(statement, (vehicle_id,)).fetchone()
    if record is None:
        raise Problem(404, "vehicle_missing", "Vehicle was not found.")
    return record


def list_vehicles(conn, limit, offset):
    return conn.execute(
        f"SELECT {VEHICLE} FROM vehicles ORDER BY created_at DESC, id DESC LIMIT %s OFFSET %s",
        (limit, offset),
    ).fetchall()


def insert_crate(conn, vehicle_id, crate_id, position, probabilities):
    conn.execute(
        """INSERT INTO vehicle_crates(vehicle_id,crate_id,position,approved_thin_probability,
        approved_standard_probability,approved_thick_probability)
        VALUES (%s,%s,%s,%s,%s,%s)""",
        (vehicle_id, crate_id, position, *probabilities),
    )


def crates(conn, vehicle_id):
    return conn.execute(
        f"SELECT {CRATE} FROM vehicle_crates WHERE vehicle_id=%s ORDER BY position",
        (vehicle_id,),
    ).fetchall()


def crate(conn, vehicle_id, crate_id):
    return conn.execute(
        f"SELECT {CRATE} FROM vehicle_crates WHERE vehicle_id=%s AND crate_id=%s",
        (vehicle_id, crate_id),
    ).fetchone()


def set_measured(conn, vehicle_id, crate_id, tier, sequence):
    return conn.execute(
        """UPDATE vehicle_crates SET measured_tier=%s, measured_sequence=%s, measured_at=now(),
        updated_at=now() WHERE vehicle_id=%s AND crate_id=%s RETURNING crate_id""",
        (tier, sequence, vehicle_id, crate_id),
    ).fetchone()


def set_sealed(conn, vehicle_id, crate_id, tier, sequence):
    return conn.execute(
        """UPDATE vehicle_crates SET sealed_mm=%s, sealed_sequence=%s, sealed_at=now(),
        updated_at=now() WHERE vehicle_id=%s AND crate_id=%s RETURNING crate_id""",
        (tier, sequence, vehicle_id, crate_id),
    ).fetchone()


def next_sequence(conn, vehicle_id):
    return conn.execute(
        "UPDATE vehicles SET sequence=sequence+1 WHERE id=%s RETURNING sequence",
        (vehicle_id,),
    ).fetchone()["sequence"]


def event_by_key(conn, vehicle_id, key):
    return conn.execute(
        f"SELECT {EVENT} FROM vehicle_events WHERE vehicle_id=%s AND request_key=%s",
        (vehicle_id, key),
    ).fetchone()


def event_for_crate(conn, vehicle_id, kind, crate_id):
    return conn.execute(
        f"""SELECT {EVENT} FROM vehicle_events
        WHERE vehicle_id=%s AND kind=%s AND crate_id=%s ORDER BY id DESC LIMIT 1""",
        (vehicle_id, kind, crate_id),
    ).fetchone()


def insert_event(conn, vehicle_id, sequence, kind, crate_id, detail, actor_id, key):
    return conn.execute(
        f"""INSERT INTO vehicle_events(vehicle_id,sequence,kind,crate_id,detail,actor_id,request_key)
        VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING {EVENT}""",
        (vehicle_id, sequence, kind, crate_id, Jsonb(detail), actor_id, key),
    ).fetchone()


def events(conn, vehicle_id, limit, offset):
    return conn.execute(
        f"SELECT {EVENT} FROM vehicle_events WHERE vehicle_id=%s ORDER BY id LIMIT %s OFFSET %s",
        (vehicle_id, limit, offset),
    ).fetchall()
