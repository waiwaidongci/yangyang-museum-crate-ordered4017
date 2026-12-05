from datetime import datetime
from typing import Annotated, Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.enums import VehicleEventKind


class VehicleInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=3, max_length=120, pattern=r"^[^/\\]+$")
    thin_count: int = Field(ge=0, le=500)
    standard_count: int = Field(ge=0, le=500)
    thick_count: int = Field(ge=0, le=500)


class SealInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    crate_id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    pad_mm: Annotated[int, Field(strict=True)] | None = Field(default=None)


class MeasurementInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    crate_id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    measured_tier: int = Field(ge=1, le=3)


class VehicleEventItem(BaseModel):
    id: int
    kind: VehicleEventKind
    crate_id: str
    detail: dict[str, Any]
    created: bool = True
    confirmed_at: datetime


class VehicleItem(BaseModel):
    id: UUID
    name: str
    run_id: UUID
    dataset_id: UUID
    thin_count: int
    standard_count: int
    thick_count: int
    sequence: int
    created_at: datetime


class CrateReadback(BaseModel):
    crate_id: str
    position: int
    approved_thin_probability: float
    approved_standard_probability: float
    approved_thick_probability: float
    measured: bool
    thin_probability: float
    standard_probability: float
    thick_probability: float
    expected_tier: float
    recommended_mm: int
    measured_tier: int | None
    sealed: bool
    sealed_mm: int | None
    pad_mm: int | None


class VehicleReadback(VehicleItem):
    crates: list[CrateReadback]
    sets_by_pad_thickness: dict[str, int]
    stocked_sets: dict[str, int]
    expected_correct_crates: float
    unsealed_crates: int
    measured_crates: int
    events: list[VehicleEventItem]


class VehicleMutation(BaseModel):
    created: bool
    event: VehicleEventItem
    vehicle: VehicleReadback


class VehicleProvisionResult(BaseModel):
    created: bool
    vehicle: VehicleReadback
