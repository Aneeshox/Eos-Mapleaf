import datetime
import time
import matplotlib.pyplot as plt
import typing
from rocketpy import Environment, Flight, Rocket, AirBrakes, Function
from rocketpy.motors import CylindricalTank, Fluid, HybridMotor
from rocketpy.motors.tank import MassFlowRateBasedTank
from rocketpy.sensors import Sensor
from rocketpy.plots.compare import CompareFlights

INCLUDE_AIRBRAKES = False

# Currently ~150m off of mapleaf; these improvements would make this closer:
# - Grain geometry/masses; Adjust density to ensure proper mass from motor file
# - Airbrakes CDs

# plt.style.use("seaborn-v0_8-colorblind")
tomorrow = datetime.date(2023, 10, 13) + datetime.timedelta(days=1)

# ── Environment ──────────────────────────────────────────────────────────────
# elevation = 871.603032 m (Midland Texas average)
# Atmosphere: US Standard Atmosphere (matches MAPLEAF USStandardAtmosphere)
# Wind: constant (3, 0, 0) m/s (matches MAPLEAF ConstantMeanWind)
Env = Environment(
    latitude=49,
    longitude=81,
    elevation=871.603032,
)
Env.set_date((tomorrow.year, tomorrow.month, tomorrow.day, 12))
Env.set_atmospheric_model(
    type="custom_atmosphere",
    pressure=None,        # falls back to standard atmosphere pressure
    temperature=None,     # falls back to standard atmosphere temperature
    wind_u=3,             # constant 3 m/s eastward — MAPLEAF ConstantMeanWind (3 0 0)
    wind_v=0,             # no north/south wind component
)
# Env.max_expected_height = 11000
# Env.info()

# ── Oxidizer Tank ─────────────────────────────────────────────────────────────
fuel = Fluid(name="paraffin_s", density=900)
oxidizer_liq = Fluid(name="N2O_l", density=1220)
oxidizer_gas = Fluid(name="N2O_g", density=1.0)

tank_shape = CylindricalTank(0.167 / 2, 0.813)

pv = MassFlowRateBasedTank(
    name="oxidizer_tank",
    geometry=tank_shape,
    flux_time=5.476,
    liquid=oxidizer_liq,
    gas=oxidizer_gas,
    initial_liquid_mass=12.9398,
    initial_gas_mass=0.0,
    liquid_mass_flow_rate_in=0,
    liquid_mass_flow_rate_out=1.449926953981008,
    gas_mass_flow_rate_in=0.0,
    gas_mass_flow_rate_out=0.0,
)

# ── Hybrid Motor ──────────────────────────────────────────────────────────────
hybrid_motor = HybridMotor(
    # wrote lil py script to convert Aegis.csv (or Aegis67 on github) to convert to a rocketpy friendly format
    thrust_source=r"rocketpy\aegis_rocketpy\Aegis_rpy.csv",
    dry_mass=20.7388,
    
    # UpperPlumbing = 0.68
    # UpperPVCasing = 0.419
    # UpperPVBulkhead = 0.449
    # PressureVessel = 5.7007
    # LowerPVCasing = 0.419
    # LowerPVBulkhead = 0.4846
    # LowerPlumbingTube = 0.745
    # FinCan+CC+MoterLiner = 6.5
    # LowerPlumbing = 2.765
    # LowerInjectorBulkhead = 0.3585
    # Mixingplate = 0.263
    # Nozzle+Houseing = 1.955
    
    
    dry_inertia=(5.841, 5.841, 0.190), #sum of mois from above
    center_of_dry_mass_position=0.8011518001456213, # sum of component mass * component cgs / sum of masses
    
    # Currently adjusts height to ensure the proper mass is used. In the future, change the density instead
    grain_number=1,
    grain_separation=0,
    grain_outer_radius=0.167 / 2,
    grain_initial_inner_radius=0.10 / 2,
    grain_initial_height=0.09514129342981771,
    grain_density=900,
    nozzle_radius=0.167 / 2,
    throat_radius=0.05715,
    grains_center_of_mass_position=0.2516013400000001,
    coordinate_system_orientation="nozzle_to_combustion_chamber",
)

hybrid_motor.add_tank(tank=pv, position=1.3233)
# hybrid_motor.info()

# ── Rocket ────────────────────────────────────────────────────────────────────
# aegis = Rocket(
#     radius=0.167 / 2,
#     mass=19.8910, # rocket without motor: 
#     inertia=(12.393, 12.393, 0.030),
#     center_of_mass_without_motor=-1.3149727671449398,
    
#     # most consequential values; created a python script to  solve for off drag, but on is just an estimate
#     power_off_drag=0.5, # check out cd_calculations.py
#     power_on_drag=0.4,# idk, estimate?
    
    
#     coordinate_system_orientation="tail_to_nose",
# )

# # Motor nozzle exit = tip of AegisPenis = −3.814845 − 0.03675634 = −3.8516 m from nose
# aegis.add_motor(hybrid_motor, position=-3.8516)

# # Nosecone: Von Karman, aspectRatio=3, baseDiameter=0.167 → length = 3 × 0.167 = 0.501 m
# NoseCone = aegis.add_nose(length=0.501, kind="vonKarman", position=0)

# # Fins: all geometry from MAPLEAF FinSet block
# #   MAPLEAF position (0 0 −3.429) = leading-edge root chord, 3.429 m aft of nose tip
# FinSet = aegis.add_trapezoidal_fins(
#     n=3,
#     span=0.14,
#     root_chord=0.36,
#     tip_chord=0.119,
#     position=-3.429,      
#     sweep_angle=40.7,
# )

def clamp(value: float, min_value: float, max_value: float):
    return max(min_value, min(value, max_value))

target_apogee = 3500
def controller_function(time: float, sampling_rate: float | None, state: list, state_history: list, observed_variables: list, ref_air_brakes: AirBrakes, sensors: list[Sensor], ref_environment: Environment) -> tuple[float, float]:
    def set_target_deployment_level(level: float) -> float:
        air_brakes_max_speed = 0.4
        current = ref_air_brakes.deployment_level
        if sampling_rate is None: # Do nothing for continuous controllers
            return current
        max_change = air_brakes_max_speed / sampling_rate
        result = clamp(level, max(current - max_change, 0), min(current + max_change, 1)) # Make sure the resulting level is not faster than its speed and is between 0 and 1
        ref_air_brakes.deployment_level = result
        return result
    x_index, y_index, z_index, vx_index, vy_index, vz_index, wx_index, wy_index, wz_index = 0, 1, 2, 3, 4, 5, 10, 11, 12
    altitude_agl = state[z_index] - ref_environment.elevation
    if time < hybrid_motor.burn_out_time or state[vz_index] < 0 or len(state_history) < 2:
        return (time, ref_air_brakes.deployment_level)

    acceleration_z = (state[vz_index] - state_history[-2][vz_index + 1]) / (time - state_history[-2][0])
    predicted_time_left_to_apogee = -state[vz_index] / acceleration_z
    predicted_displacement = state[vz_index] * predicted_time_left_to_apogee + 0.5 * acceleration_z * (predicted_time_left_to_apogee ** 2)
    predicted_apogee = altitude_agl + predicted_displacement
    if predicted_apogee <= target_apogee + 10:
        set_target_deployment_level(0)
    else:
        set_target_deployment_level(1)
    return (time, ref_air_brakes.deployment_level)
    

# if INCLUDE_AIRBRAKES:
#     air_brakes = aegis.add_air_brakes(
#         drag_coefficient_curve=r"rocketpy\aegis_rocketpy\airbrakes_cd.csv",
#         controller_function=controller_function,
#         sampling_rate=30,
#         reference_area=None,
#         clamp=True,
#         initial_observed_variables=(0, 0),
#         override_rocket_drag=False,
#         name="Aegis Air Brakes",
#     )

def run_sim(include_airbrakes: bool, overshoot: bool) -> Flight:
    rocket = Rocket(
        radius=0.167 / 2,
        mass=19.8910, # rocket without motor: 
        inertia=(12.393, 12.393, 0.030),
        center_of_mass_without_motor=-1.3149727671449398,
        
        # most consequential values; created a python script to  solve for off drag, but on is just an estimate
        power_off_drag=0.5, # check out cd_calculations.py
        power_on_drag=0.4,# idk, estimate?
        
        
        coordinate_system_orientation="tail_to_nose",
    )

    # Motor nozzle exit = tip of AegisPenis = −3.814845 − 0.03675634 = −3.8516 m from nose
    rocket.add_motor(hybrid_motor, position=-3.8516)

    # Nosecone: Von Karman, aspectRatio=3, baseDiameter=0.167 → length = 3 × 0.167 = 0.501 m
    rocket.add_nose(length=0.501, kind="vonKarman", position=0)

    # Fins: all geometry from MAPLEAF FinSet block
    #   MAPLEAF position (0 0 −3.429) = leading-edge root chord, 3.429 m aft of nose tip
    rocket.add_trapezoidal_fins(
        n=3,
        span=0.14,
        root_chord=0.36,
        tip_chord=0.119,
        position=-3.429,      
        sweep_angle=40.7,
    )
    if include_airbrakes:
        air_brakes = typing.cast(AirBrakes, rocket.add_air_brakes(
            drag_coefficient_curve=Function(r"rocketpy\aegis_rocketpy\airbrakes_cd.csv"),
            controller_function=controller_function,
            sampling_rate=30,
            reference_area=None,
            clamp=True,
            initial_observed_variables=(0, 0),
            override_rocket_drag=False,
            name="Aegis Air Brakes",
        ))
        # air_brakes.plots.drag_coefficient_curve()
        del air_brakes

    flight = Flight(
        rocket=rocket,
        environment=Env,
        rail_length=12.192,
        inclination=90,
        heading=0,
        terminate_on_apogee=True,
        time_overshoot=overshoot,
        name = f"{include_airbrakes=},{overshoot=}",
    )
    # if include_airbrakes:
    #     observed_variables = flight.get_controller_observed_variables()
    #     times = [step[0] for step in observed_variables]
    #     deployment_levels = [step[1] for step in observed_variables]
    #     plt.figure(figsize=(8, 4))
    #     plt.plot(times, deployment_levels, label="Deployment Level")
    #     plt.xlabel("Time (s)")
    #     plt.ylabel("Deployment Level (0 to 1)")
    #     plt.title("Air Brakes Deployment Level Through Flight")
    #     plt.ylim(-0.05, 1.05)
    #     plt.grid(True)
    #     plt.show()
    #     del observed_variables, times, deployment_levels
    return flight


if __name__ == "__main__":
    # inputs = [
    #     (False,),
    #     (True,),
    # ]
    # start = time.perf_counter()
    # with Pool(processes=2) as pool:
    #     flight_no_ab, flight_with_ab = pool.starmap(run_sim, inputs)
    # with_multiprocessing = time.perf_counter() - start
    durations = []
    start = time.perf_counter()
    flight_no_ab_no_overshoot = run_sim(False, False)
    durations.append(time.perf_counter() - start)
    start = time.perf_counter()
    flight_no_ab_with_overshoot = run_sim(False, True)
    durations.append(time.perf_counter() - start)
    start = time.perf_counter()
    flight_with_ab_no_overshoot = run_sim(True, False)
    durations.append(time.perf_counter() - start)
    start = time.perf_counter()
    flight_with_ab_with_overshoot = run_sim(True, True)
    durations.append(time.perf_counter() - start)

    print(f"Apogee without airbrakes without overshoot: {(flight_no_ab_no_overshoot.apogee - typing.cast(float, Env.elevation)):.2f} m AGL ({durations[0]:.2f} seconds)")
    print(f"Apogee without airbrakes with overshoot: {(flight_no_ab_with_overshoot.apogee - typing.cast(float, Env.elevation)):.2f} m AGL ({durations[1]:.2f} seconds)")
    print(f"Apogee with airbrakes without overshoot: {(flight_with_ab_no_overshoot.apogee - typing.cast(float, Env.elevation)):.2f} m AGL ({durations[2]:.2f} seconds)")
    print(f"Apogee with airbrakes with overshoot: {(flight_with_ab_with_overshoot.apogee - typing.cast(float, Env.elevation)):.2f} m AGL ({durations[3]:.2f} seconds)")

    comparison = CompareFlights([flight_no_ab_no_overshoot, flight_no_ab_with_overshoot, flight_with_ab_no_overshoot, flight_with_ab_with_overshoot])
    comparison.trajectories_3d(legend=True)
    # comparison.positions(legend=True)
    # comparison.trajectories_2d(plane="xy", legend=True)
    # comparison.velocities(legend=True)