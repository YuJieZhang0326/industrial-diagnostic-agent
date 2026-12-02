
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)


class SOHFeatures(BaseModel):
    """Validated input features for SOH estimation."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )

    cycle: int = Field(gt=0)

    ambient_temperature: float

    mean_voltage: float = Field(ge=0)

    min_voltage: float = Field(ge=0)

    max_voltage: float = Field(ge=0)

    mean_current: float

    mean_temperature: float

    max_temperature: float

    discharge_time: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_physical_ranges(self):

        if not (
            self.min_voltage
            <= self.mean_voltage
            <= self.max_voltage
        ):
            raise ValueError(
                "Invalid voltage range"
            )

        if (
            self.mean_temperature
            > self.max_temperature
        ):
            raise ValueError(
                "Invalid temperature range"
            )

        return self


class SOHEstimate(BaseModel):
    """Validated model inference output."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )

    model_name: str

    predicted_soh: float

    unit: str = "percent"

    estimation_type: str = "post_discharge"


if __name__ == "__main__":

    from services.model_service import predict_soh

    sample = SOHFeatures(
        cycle=50,
        ambient_temperature=24.0,
        mean_voltage=3.5,
        min_voltage=2.6,
        max_voltage=4.2,
        mean_current=-1.8,
        mean_temperature=32.0,
        max_temperature=38.0,
        discharge_time=3000.0
    )

    print("===== VALIDATED INPUT =====")
    print(sample.model_dump_json(indent=4))

    prediction = predict_soh(
        sample.model_dump()
    )

    result = SOHEstimate(
        model_name="xgboost_soh_model",
        predicted_soh=prediction
    )

    print("\n===== VALIDATED OUTPUT =====")
    print(result.model_dump_json(indent=4))

    print("\n===== PYDANTIC VALIDATION SUCCESS =====")

