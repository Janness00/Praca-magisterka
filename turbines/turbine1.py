from turbines.trubine_specs import TurbineSpecs

vestas_v_164_8 = TurbineSpecs(
    TURBINE_RADIUS_M=82,
    TURBINE_Cp=0.593, # ideal Betz limit
    CUT_IN_SPEED_MS=4,
    CUT_OUT_SPEED_MS=25.0,
    RATED_SPEED_MS=13.0,
    RATED_POWER_MW=8.5
)