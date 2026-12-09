"""meltprint: the fluid mechanics and heat transfer of 3D printing with molten plastic, learned by computing."""
from .rheology import PowerLaw, CarreauYasuda, CrossWLF, arrhenius_shift
from .nozzle import (Nozzle, rate_function, tube_flux, wall_stress, capillary_drop, cone_drop, velocity,
                     wall_shear_rate_power_law, wall_stress_power_law, capillary_drop_power_law,
                     cone_drop_power_law, velocity_power_law, simpson_weights)
from .heating import Rod, melting_limit, cup_temperature, bessel_j, bessel_zeros, rod_eigenvalues
from .contact import core_state, film_thickness, film_pressure, contact_force, slit_flux, slit_gradient
from .speed import Filament, HotEnd, Drive, Limits, euler_load, push_force, flow_limits, print_speed
from .road import road_area, road_width, road_regime, radial_pressure, squeeze_pressure, back_pressure, face_force
from .strand import tanner_swell, recoverable_shear, swell_ratio, integrate_strand, draw_strand
from .cooling import effusivity, contact_temperature, layer_profile, layer_interface, lumped_cooling, time_above
from .welding import wlf_shift, reptation_time, healing_isothermal, healing_integral, healing
from .warping import misfit_strain, bilayer_curvature, layered_curvature, warp_deflection, holding_moment

__version__ = "1.0.0"
__all__ = ["PowerLaw", "CarreauYasuda", "CrossWLF", "arrhenius_shift", "Nozzle", "rate_function", "tube_flux",
           "wall_stress", "capillary_drop", "cone_drop", "velocity", "wall_shear_rate_power_law",
           "wall_stress_power_law", "capillary_drop_power_law", "cone_drop_power_law",
           "velocity_power_law", "simpson_weights", "Rod", "melting_limit", "cup_temperature",
           "bessel_j", "bessel_zeros", "rod_eigenvalues", "core_state", "film_thickness", "film_pressure",
           "contact_force", "slit_flux", "slit_gradient", "Filament", "HotEnd", "Drive", "Limits",
           "euler_load", "push_force", "flow_limits", "print_speed", "road_area", "road_width",
           "road_regime", "radial_pressure", "squeeze_pressure", "back_pressure", "face_force", "tanner_swell",
           "recoverable_shear", "swell_ratio", "integrate_strand", "draw_strand", "effusivity",
           "contact_temperature", "layer_profile", "layer_interface", "lumped_cooling", "time_above", "wlf_shift",
           "reptation_time", "healing_isothermal", "healing_integral", "healing", "misfit_strain",
           "bilayer_curvature", "layered_curvature", "warp_deflection", "holding_moment"]
