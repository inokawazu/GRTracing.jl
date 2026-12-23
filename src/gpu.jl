# Spatial rays in the static isotropic metric -A²dt² + B²dx² obey
# d(direction)/ds = ∇log(B/A) perpendicular to direction, for Euclidean
# arclength s. With initial dt/dλ=1, dλ/ds=A*B/A(camera)².
using KernelAbstractions: @kernel, @index

function optical_rhs(state, rs, energy)
    position = state[SA[1,2,3]]
    direction = state[SA[4,5,6]]
    r = sqrt(dot(position, position))
    q = rs/r
    gradient = (-q/r^2 * (3f0/(1f0+q) + 1f0/(1f0-q))) * position
    bend = gradient - dot(direction, gradient)*direction
    return SA[direction[1], direction[2], direction[3], bend[1], bend[2], bend[3], (1f0-q^2)/energy]
end

function optical_step(state, h, rs, energy)
    k1 = optical_rhs(state, rs, energy)
    k2 = optical_rhs(state + (h/2)*k1, rs, energy)
    k3 = optical_rhs(state + (h/2)*k2, rs, energy)
    k4 = optical_rhs(state + h*k3, rs, energy)
    return state + (h/6) * (k1 + 2k2 + 2k3 + k4)
end

@inline optical_radius(s) = sqrt(s[1]^2 + s[2]^2 + s[3]^2)
@inline optical_result(s, status) = SA[s[4], s[5], s[6], status]

function optical_trace(position, direction, rs, escape, limit)
    state = SA[position[1], position[2], position[3], direction[1], direction[2], direction[3], 0f0]
    if iszero(rs)
        # Positive root of |position + s*direction|² = escape².
        b = dot(position, direction)
        distance = sqrt(b^2 + escape^2 - dot(position, position)) - b
        return optical_result(state, distance <= limit ? 1f0 : 0f0)
    end
    r0 = optical_radius(state)
    energy = ((r0-rs)/(r0+rs))^2
    capture = 1.001f0*rs
    for _ in 1:16000
        r = optical_radius(state)
        # Bound each step by local curvature scale and distance to the
        # coordinate singularity, including intermediate RK stages.
        h = 0.04f0*(r-rs)
        next = optical_step(state, h, rs, energy)
        radius = optical_radius(next)
        isfinite(radius) || break
        if radius >= escape || radius <= capture || next[7] >= limit
            # Locate the first event along the step (including affine timeout).
            low, high = 0f0, h
            hit = next
            for _ in 1:16
                mid = (low+high)/2
                trial = optical_step(state, mid, rs, energy)
                trial_r = optical_radius(trial)
                if trial_r >= escape || trial_r <= capture || trial[7] >= limit
                    high, hit = mid, trial
                else
                    low = mid
                end
            end
            r_hit = optical_radius(hit)
            return optical_result(hit, r_hit >= escape ? 1f0 : r_hit <= capture ? -1f0 : 0f0)
        end
        d = next[SA[4,5,6]]
        d /= sqrt(dot(d,d))
        state = SA[next[1], next[2], next[3], d[1], d[2], d[3], next[7]]
    end
    return optical_result(state, 0f0)
end

include("gpu_stationary.jl")

device_trace(position, heading, rs::Real, escape, limit) = optical_trace(position, heading, rs, escape, limit)

@kernel function trace_kernel!(results, initial, position, model, escape, limit)
    i = @index(Global, Linear)
    @inbounds results[i] = device_trace(position, initial[i], model, escape, limit)
end

function gpu_headings(camera, size)
    coords = size == 1 ? (0.5:1.0:0.5) : range(0., 1., length=size)
    return [pixel_coord_to_heading((u,v); cam_matrix=camera.cam_matrix) for v in coords, u in coords]
end

function intel_trace(initial, position, model, escape, limit)
    @eval import oneAPI
    return Base.invokelatest(launch_trace_kernel, initial, position, model, escape, limit)
end

function launch_trace_kernel(initial, position, model, escape, limit)
    oneAPI.functional() || error("Intel GPU backend unavailable: no functional oneAPI Level Zero device")
    inputs = oneAPI.oneArray(map(v -> Float32.(v), initial))
    results = similar(inputs, SVector{4,Float32})
    trace_kernel!(oneAPI.oneAPIBackend(), 32)(results, inputs, SVector{3,Float32}(position),
        model isa Real ? Float32(model) : model, Float32(escape), Float32(limit); ndrange=length(results))
    return Array(results)
end

function gpu_momenta(camera, headings)
    g = camera.metf(initial_ray_position(camera.position))
    return map(headings) do d
        g * initial_ray_velocity(vcat(0.,d), SA[1.,0.,0.,0.], g)
    end
end

function render_gpu(camera, size, sky, model; escape_radius=norm(camera.position)+100, time_final=1000)
    position = SVector{3,Float32}(camera.position)
    r = sqrt(dot(position,position))
    escape, limit = Float32(escape_radius), Float32(time_final)
    isfinite(escape^2) && escape > r ||
        throw(ArgumentError("GPU escape sphere must enclose the camera in Float32 coordinates"))
    isfinite(limit) && limit > 0 || throw(ArgumentError("GPU affine limit must be positive and finite"))
    if model isa NamedTuple
        all(v -> !(v isa Real) || isfinite(v), values(model)) &&
            last(tracking_surface(model.kind,model,position)) > 0 ||
            throw(ArgumentError("invalid Float32 metric or camera inside GPU capture surface"))
    elseif !iszero(model)
        Float32(model) > 0 && r > 1.001f0*Float32(model) ||
            throw(ArgumentError("GPU camera must be outside the Float32 Schwarzschild capture surface"))
    end
    headings = gpu_headings(camera, size)
    initial = model isa NamedTuple ? gpu_momenta(camera, headings) : headings
    rays = intel_trace(initial, position, model, escape, limit)
    return map(rays, headings) do ray, initial
        ray[4] == 1f0 || return zero(eltype(sky))
        # Preserve exact flat-space sky coordinates even at a texel boundary.
        sample_sky(sky, model isa Real && iszero(model) ? initial : ray[SA[1,2,3]])
    end
end
