"""
    OmegaConstants

Physical constants used by the milestone-3 physics ported from Omega
(`components/omega/src/ocn/GlobalConstants.h`, which takes most values from the
E3SM Physical Constants Dictionary `share/util_cxx/pcd_const.h`). They are kept
in one place, with Omega's names, so the EOS, vertical coordinate, pressure
gradient and vertical mixing modules all use bit-identical values.

These are compile-time `const`s: kernels inline them as literals, so they never
appear as (possibly active) kernel arguments.
"""
module OmegaConstants

export Gravity, RhoSw, RhoFw, Pa2Db, Db2Pa, SS0, Psu2Gpkg, Sfac, Cp0Sw, TkFrz, FillValueReal

const Gravity  = 9.80665           # pcd::standard_acceleration_of_gravity [m s-2]
const RhoSw    = 1026.0            # pcd::seawater_density_reference [kg m-3]
const RhoFw    = 1000.0            # pcd::pure_water_density_reference [kg m-3]
const Pa2Db    = 1.0e-4            # Pascal to decibar
const Db2Pa    = 1.0e4             # decibar to Pascal
const SS0      = 35.16504          # standard ocean reference salinity [g/kg]
const Psu2Gpkg = SS0 / 35.0        # psu -> g/kg
const Sfac     = 0.0248826675584615 # 1 / (40 * Psu2Gpkg)
const Cp0Sw    = 3991.86795711963  # TEOS-10 specific heat [J kg-1 K-1]
const TkFrz    = 273.15            # pcd::pure_water_freezing_temperature_reference [K]
# base/FillValues.h FillValueReal = NC_FILL_DOUBLE. Omega's Field::attachData
# fills every array attached to an IO field with it; entries a kernel never
# writes (e.g. below a column's MaxLayerCell) keep it.
const FillValueReal = 9.969209968386869e36

end # module OmegaConstants
