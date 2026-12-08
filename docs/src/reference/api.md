```@meta
CurrentModule = UnstructuredOceans
```

# API

The public API of UnstructuredOceans, grouped by role. All symbols listed here are exported.

```@contents
Pages = ["api.md"]
Depth = 2
```

## Architectures

```@docs
CPU
GPU
AbstractArchitecture
AbstractSerialArchitecture
device
architecture
array_type
on_architecture
set_ad_device_heap!
ensure_ad_device_heap!
ad_device_heap
AD_DEVICE_HEAP_BYTES
DEFAULT_NTHREADS
UnstructuredOceans.control_array
```

## Mesh

```@docs
Mesh
HorzMesh
VerticalMesh
Constants
ForcingVars
read_horz_mesh
Cell
Edge
Vertex
```

## Operators

```@docs
DivergenceOnCell!
GradientOnEdge!
CurlOnVertex!
ZeroOutVector!
```

## Model state

```@docs
PrognosticVars
DiagnosticVars
```

## Time management

```@docs
Clock
AbstractAlarm
OneTimeAlarm
PeriodicAlarm
advance!
is_ringing
change_time_step!
reset!
```

## Time integration

```@docs
RungeKutta4
ForwardEuler
parse_integrator
ocn_timestep
```

## Initialization

```@docs
ocn_init
ocn_init_alarms
ocn_init_shadows
```

## Tendencies

```@docs
UnstructuredOceans.NormalVelocity.compute_normal_velocity_tendency!
```

## Run loop and automatic differentiation

```@docs
ocn_run_loop
ocn_run_loop_fwd!
ocn_run_loop_checkpointed!
ocn_loss
OceanModel
ocn_step!
AbstractLoss
SshSquared
WeightedSum
Misfit
RegionTracerContent
TimeIntegrated
ocn_loss!
ocn_loss_value
ocn_checkpoint_copy
layered_params
layered_carry
layered_carry_paths
layered_param_paths
layered_static_paths
ocn_build_model
ocn_expose_controls
ocn_controls
```

## Input / output

```@docs
io_initialize
io_write_timestep
io_finalize
write_netcdf
```
