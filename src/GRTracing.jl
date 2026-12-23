module GRTracing

using Colors
using FileIO
using LinearAlgebra
using OrdinaryDiffEqTsit5: Tsit5
using SciMLBase: ODEProblem, solve, ContinuousCallback, CallbackSet, terminate!
using ThreadsX
using ForwardDiff
using StaticArrays

include("metrics.jl")
include("lagrangian.jl")
include("metric_accel.jl")
# include("ode.jl")
include("direction_setting.jl")
include("coordinate_change.jl")
include("rendering.jl")
include("gpu.jl")
include("tests.jl")
include("line_element.jl")
include("cli.jl")
include("explorer.jl")

# Keep the library usable on Julia 1.10, before the app entry-point macro.
@static if VERSION >= v"1.11"
    @eval @main
end

end # module GRTracing
