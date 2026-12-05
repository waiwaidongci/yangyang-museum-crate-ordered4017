from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query

from src.cache import write_allowed
from src.enums import Role
from src.errors import Problem
from src.schemas.vehicles import (
    MeasurementInput,
    SealInput,
    VehicleEventItem,
    VehicleInput,
    VehicleItem,
    VehicleMutation,
    VehicleProvisionResult,
    VehicleReadback,
)
from src.security import current_user, require
from src.services import vehicles


runs_router = APIRouter(prefix="/runs/{run_id}", tags=["Vehicle padding"])
vehicles_router = APIRouter(prefix="/vehicles", tags=["Vehicle padding"])


@runs_router.post("/vehicles", response_model=VehicleProvisionResult, status_code=201)
def provision(
    run_id: UUID,
    data: VehicleInput,
    key: Annotated[str | None, Header(alias="Idempotency-Key", min_length=1, max_length=96)] = None,
    user=Depends(require(Role.ANALYST)),
):
    if not write_allowed(f"vehicle-provision:{user['id']}", 20):
        raise Problem(429, "vehicle_limited", "Vehicle provisioning quota reached.")
    return vehicles.provision(run_id, data, user["id"], key)


@vehicles_router.get("", response_model=list[VehicleItem])
def list_vehicles(
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    offset: Annotated[int, Query(ge=0)] = 0,
    _user=Depends(current_user),
):
    return vehicles.list_vehicles(limit, offset)


@vehicles_router.get("/{vehicle_id}", response_model=VehicleReadback)
def readback(vehicle_id: UUID, _user=Depends(current_user)):
    return vehicles.detail(vehicle_id)


@vehicles_router.post("/{vehicle_id}/seal", response_model=VehicleMutation)
def seal(
    vehicle_id: UUID,
    data: SealInput,
    key: Annotated[str | None, Header(alias="Idempotency-Key", min_length=1, max_length=96)] = None,
    user=Depends(require(Role.ANALYST)),
):
    if not write_allowed(f"vehicle-seal:{user['id']}", 60):
        raise Problem(429, "vehicle_limited", "Seal confirmation quota reached.")
    return vehicles.seal(vehicle_id, data, user["id"], key)


@vehicles_router.post("/{vehicle_id}/measurements", response_model=VehicleMutation)
def measure(
    vehicle_id: UUID,
    data: MeasurementInput,
    key: Annotated[str | None, Header(alias="Idempotency-Key", min_length=1, max_length=96)] = None,
    user=Depends(require(Role.ANALYST)),
):
    if not write_allowed(f"vehicle-measure:{user['id']}", 60):
        raise Problem(429, "vehicle_limited", "Measurement quota reached.")
    return vehicles.measure(vehicle_id, data, user["id"], key)


@vehicles_router.get("/{vehicle_id}/events", response_model=list[VehicleEventItem])
def events(
    vehicle_id: UUID,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    offset: Annotated[int, Query(ge=0)] = 0,
    _user=Depends(current_user),
):
    return vehicles.events(vehicle_id, limit, offset)
