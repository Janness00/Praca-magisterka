from dataclasses import dataclass

@dataclass
class TurbineSpecs:
    TURBINE_RADIUS_M: float
    TURBINE_Cp: float
    CUT_IN_SPEED_MS: float
    RATED_SPEED_MS: float
    CUT_OUT_SPEED_MS: float
    RATED_POWER_MW: float
