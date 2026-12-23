struct LagrangianRender{F, G, T, V}
    lagf::F
    metf::G
    position::T
    cam_matrix::V
end

function LagrangianRender(metf::Function, camera_direction, cam_position)
    lagf = vp -> lagrangian(metf, vp)
    camera_direction = normalize(camera_direction)
    cam_matrix = [camera_direction nullspace(camera_direction*camera_direction')]
    
    if det(cam_matrix) < 0
        Base.swapcols!(cam_matrix, 2, 3)
    end

    cam_matrix = SMatrix{size(cam_matrix)...}(cam_matrix)
    return LagrangianRender(lagf, metf, cam_position, cam_matrix)
end

"""
    trace_pixel(renderer, pixel; escape_radius, capture_surface=nothing, time_final=1000, ...)

Trace to an origin-centered sky sphere outside the camera. `capture_surface(x)`
is an optional signed function of spacetime position, positive outside the
absorber. Place it outside any coordinate singularity. Returns `outcome`
(`:escaped`, `:captured`, or `:incomplete`), final `position` and `heading`.
An affine-time limit or solver failure is not evidence of escape.
"""
function trace_pixel(
        met_renderer::LagrangianRender, pixel_coord;
        time_final = 1000, escape_radius = norm(met_renderer.position) + 100,
        capture_surface = nothing, abstol = 1e-9, reltol = 1e-7
    )

    (;position, cam_matrix, lagf, metf) = met_renderer

    initial_heading = pixel_coord_to_heading(pixel_coord; cam_matrix=cam_matrix)

    escape_radius > norm(position) || throw(ArgumentError("escape_radius must enclose the camera"))
    u0 = initial_ray_position(SVector{3}(position))
    if !isnothing(capture_surface) && capture_surface(u0) <= 0
        throw(ArgumentError("camera must be outside the capture surface"))
    end
    du0 = initial_ray_velocity(vcat(0, initial_heading), SA[1.0, 0, 0, 0], metf(u0))

    function ode_func(state, _, _)
        velocity, pos = state[SA[1,2,3,4]], state[SA[5,6,7,8]]
        vcat(lagrangian_accel(lagf, velocity, pos), velocity)
    end
    outcome = Ref(:incomplete)
    function stop_with!(integrator, reason)
        outcome[] = reason
        terminate!(integrator)
    end
    escape = ContinuousCallback((s, _, _) -> norm(s[SA[6,7,8]]) - escape_radius,
                                i -> stop_with!(i, :escaped), nothing)
    callback = if isnothing(capture_surface)
        escape
    else
        capture = ContinuousCallback((s, _, _) -> capture_surface(s[SA[5,6,7,8]]),
                                     nothing, i -> stop_with!(i, :captured))
        CallbackSet(escape, capture)
    end
    prob = ODEProblem(ode_func, vcat(du0, u0), (0.0, float(time_final)))
    sol = solve(prob, Tsit5(); callback, abstol, reltol, save_everystep=false)
    last_state = sol.u[end]
    return (; outcome=outcome[], position=last_state[SA[5,6,7,8]], heading=last_state[SA[1,2,3,4]])
end


render_pixel2heading(renderer::LagrangianRender, pixel; kwargs...) =
    trace_pixel(renderer, pixel; kwargs...).heading

function sample_sky(sky, heading)
    u, v = sphere_to_uv(cart_to_sphere(heading))
    i = min(floor(Int, v * size(sky, 1)) + 1, size(sky, 1))
    j = min(floor(Int, u * size(sky, 2)) + 1, size(sky, 2))
    return sky[i, j]
end

function render_sky(mrend::LagrangianRender, view_size::Integer; sky_image = load_test_image("test_sky_1.png"), kwargs...)
    us = view_size == 1 ? (0.5:1.0:0.5) : range(0.0, 1.0, length=view_size)
    vs = us

    black = zero(eltype(sky_image))

    ThreadsX.map(Iterators.product(vs, us)) do (v, u)
        ray = trace_pixel(mrend, (u, v); kwargs...)
        if ray.outcome != :escaped
            return black
        end

        sample_sky(sky_image, ray.heading[2:end])
    end
end

function render_pixels2headings(
        met_renderer::LagrangianRender, pixel_coords::AbstractArray;
        kwargs...
    )

    ThreadsX.map(vec(pixel_coords)) do pixel
        render_pixel2heading(met_renderer, pixel; kwargs...)
    end
end

# struct MetricRenderer{F <: Function, G <: Function, T, V}
#     metric_function::F
#     ode_function::G
#     position::T
#     # camera_direction::T
#     cam_matrix::V
# end

# function MetricRenderer(metric_function::Function, position, camera_direction, dim = 4)
#     ode_function = geodesic_acceleration_func(metric_function, dim)
#     camera_direction = normalize(camera_direction)
#     cam_matrix = [camera_direction nullspace(camera_direction*camera_direction')]
#     return MetricRenderer(
#                           metric_function, ode_function,
#                           position, cam_matrix
#                          )
# end

# """
#     render_pixel2heading(
#         met_renderer::MetricRenderer, pixel_coord, position, camera_direction;
#         time_final = 300
#     )

# Render renders pixel with spacetime.

# pixel_coord -> sphere_point (initial heading) -> translated heading

# If the translated heading is not at infinity, the returned pixel is black.

# Else, it's mapped to a point on the celestial sphere -> pixel_coord.
# """
# function render_pixel2heading(
#         met_renderer::MetricRenderer, pixel_coord;
#         time_final = 300
#     )

#     (;position, cam_matrix) = met_renderer

#     # camera_direction = normalize(camera_direction)

#     (θ, ϕ) = uv_to_spherical(pixel_coord)

#     x = sin(ϕ) * cos(θ)
#     y = sin(ϕ) * sin(θ)
#     z = cos(ϕ)

#     initial_heading = cam_matrix * [x, y, z]

#     trace = run_ode_trace(met_renderer.ode_function, met_renderer.metric_function,
#                   initial_heading, position, time_final)

#     trace.u[end][1:end÷2]
# end
