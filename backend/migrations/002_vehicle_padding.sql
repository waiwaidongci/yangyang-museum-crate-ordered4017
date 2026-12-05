CREATE TABLE vehicles (
    id uuid PRIMARY KEY,
    name text NOT NULL UNIQUE,
    run_id uuid NOT NULL REFERENCES runs(id),
    dataset_id uuid NOT NULL REFERENCES datasets(id),
    thin_count integer NOT NULL CHECK (thin_count >= 0),
    standard_count integer NOT NULL CHECK (standard_count >= 0),
    thick_count integer NOT NULL CHECK (thick_count >= 0),
    sequence integer NOT NULL DEFAULT 0 CHECK (sequence >= 0),
    request_key text,
    created_by uuid NOT NULL REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (created_by, request_key)
);
CREATE TABLE vehicle_crates (
    vehicle_id uuid NOT NULL REFERENCES vehicles(id) ON DELETE CASCADE,
    crate_id text NOT NULL,
    position integer NOT NULL CHECK (position >= 0),
    approved_thin_probability double precision NOT NULL CHECK (approved_thin_probability BETWEEN 0 AND 1),
    approved_standard_probability double precision NOT NULL CHECK (approved_standard_probability BETWEEN 0 AND 1),
    approved_thick_probability double precision NOT NULL CHECK (approved_thick_probability BETWEEN 0 AND 1),
    measured_tier integer CHECK (measured_tier BETWEEN 1 AND 3),
    measured_sequence integer CHECK (measured_sequence >= 0),
    measured_at timestamptz,
    sealed_mm integer CHECK (sealed_mm IN (12, 20, 32)),
    sealed_sequence integer CHECK (sealed_sequence >= 0),
    sealed_at timestamptz,
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (vehicle_id, crate_id),
    UNIQUE (vehicle_id, position),
    CHECK ((measured_tier IS NULL) = (measured_sequence IS NULL)),
    CHECK ((measured_tier IS NULL) = (measured_at IS NULL)),
    CHECK ((sealed_mm IS NULL) = (sealed_sequence IS NULL)),
    CHECK ((sealed_mm IS NULL) = (sealed_at IS NULL))
);
CREATE TABLE vehicle_events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    vehicle_id uuid NOT NULL REFERENCES vehicles(id) ON DELETE CASCADE,
    sequence integer NOT NULL CHECK (sequence >= 0),
    kind text NOT NULL CHECK (kind IN ('seal','measurement')),
    crate_id text NOT NULL,
    detail jsonb NOT NULL,
    request_key text,
    actor_id uuid REFERENCES users(id),
    confirmed_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (vehicle_id, sequence),
    UNIQUE (vehicle_id, request_key)
);
CREATE INDEX vehicles_run ON vehicles (run_id, name);
CREATE INDEX vehicle_crates_state ON vehicle_crates (vehicle_id, sealed_mm, measured_tier);
CREATE INDEX vehicle_events_kind ON vehicle_events (vehicle_id, kind, crate_id, id DESC);
