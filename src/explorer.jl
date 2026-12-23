# Interactive spacetime explorer — the `grfly` app (see [apps] in Project.toml).
# Renders the view through the GRTracing GPU/CPU tracers every frame and lets
# the user fly through any named metric with raylib. Uses Raylib_jll (the
# official raylib binary) with a minimal C binding: the registered Raylib.jl
# wrapper requires CEnum 0.4, which conflicts with this package's oneAPI
# dependency.

module Explorer

import ..GRTracing as GRT
using Raylib_jll
using StaticArrays: SVector, SA
using LinearAlgebra
using ThreadsX
using Colors: RGB, HSV

round2(x) = round(x; digits = 2)
round3(x) = round(x; sigdigits = 3)

const libraylib = Raylib_jll.libraylib

# --- raylib 6.0 C API slice (the core API has been stable for years) ---

struct RLImage data::Ptr{Cvoid}; width::Cint; height::Cint; mipmaps::Cint; format::Cint end
struct RLTexture id::Cuint; width::Cint; height::Cint; mipmaps::Cint; format::Cint end
struct RLColor r::UInt8; g::UInt8; b::UInt8; a::UInt8 end
struct RLRectangle x::Cfloat; y::Cfloat; width::Cfloat; height::Cfloat end
struct RLVector2 x::Cfloat; y::Cfloat end

init_window(w, h, title) =
    ccall((:InitWindow, libraylib), Cvoid, (Cint, Cint, Cstring), w, h, title)
close_window() = ccall((:CloseWindow, libraylib), Cvoid, ())
window_should_close() = ccall((:WindowShouldClose, libraylib), Bool, ())
set_target_fps(fps) = ccall((:SetTargetFPS, libraylib), Cvoid, (Cint,), fps)
set_exit_key(key) = ccall((:SetExitKey, libraylib), Cvoid, (Cint,), key)
begin_drawing() = ccall((:BeginDrawing, libraylib), Cvoid, ())
end_drawing() = ccall((:EndDrawing, libraylib), Cvoid, ())
clear_background(c) = ccall((:ClearBackground, libraylib), Cvoid, (RLColor,), c)
draw_text(text, x, y, size, c) =
    ccall((:DrawText, libraylib), Cvoid, (Cstring, Cint, Cint, Cint, RLColor), text, x, y, size, c)
draw_texture_pro(tex, source, dest, tint) =
    ccall((:DrawTexturePro, libraylib), Cvoid,
          (RLTexture, RLRectangle, RLRectangle, RLVector2, Cfloat, RLColor),
          tex, source, dest, RLVector2(0f0, 0f0), 0f0, tint)
update_texture(tex, pixels) =
    ccall((:UpdateTexture, libraylib), Cvoid, (RLTexture, Ptr{Cvoid}), tex, pixels)
gen_image_color(w, h, c) =
    ccall((:GenImageColor, libraylib), RLImage, (Cint, Cint, RLColor), w, h, c)
load_texture_from_image(img) =
    ccall((:LoadTextureFromImage, libraylib), RLTexture, (RLImage,), img)
unload_image(img) = ccall((:UnloadImage, libraylib), Cvoid, (RLImage,), img)
unload_texture(tex) = ccall((:UnloadTexture, libraylib), Cvoid, (RLTexture,), tex)
set_texture_filter(tex, filter) =
    ccall((:SetTextureFilter, libraylib), Cvoid, (RLTexture, Cint), tex, filter)
get_frame_time() = ccall((:GetFrameTime, libraylib), Cfloat, ())
get_fps() = ccall((:GetFPS, libraylib), Cint, ())
get_screen_width() = ccall((:GetScreenWidth, libraylib), Cint, ())
get_screen_height() = ccall((:GetScreenHeight, libraylib), Cint, ())
is_key_down(key) = ccall((:IsKeyDown, libraylib), Bool, (Cint,), key)
is_key_pressed(key) = ccall((:IsKeyPressed, libraylib), Bool, (Cint,), key)
is_mouse_button_pressed(button) =
    ccall((:IsMouseButtonPressed, libraylib), Bool, (Cint,), button)
get_mouse_delta() = ccall((:GetMouseDelta, libraylib), RLVector2, ())
get_mouse_wheel_move() = ccall((:GetMouseWheelMove, libraylib), Cfloat, ())
disable_cursor() = ccall((:DisableCursor, libraylib), Cvoid, ())
enable_cursor() = ccall((:EnableCursor, libraylib), Cvoid, ())
is_cursor_hidden() = ccall((:IsCursorHidden, libraylib), Bool, ())

const KEY_NULL, KEY_A, KEY_D, KEY_MINUS, KEY_EQUAL = 0, 65, 68, 45, 61
const KEY_ESCAPE, KEY_LEFT_BRACKET, KEY_RIGHT_BRACKET, KEY_S, KEY_SPACE = 256, 91, 93, 83, 32
const KEY_W, KEY_LEFT_SHIFT = 87, 340
const KEY_LEFT, KEY_RIGHT, KEY_DOWN, KEY_UP = 263, 262, 264, 265
const MOUSE_BUTTON_LEFT, TEXTURE_FILTER_POINT = 0, 0

const MOUSE_SENSITIVITY = 0.0025   # radians per pixel
const ARROW_TURN_RATE = 1.5         # radians per second
const PITCH_LIMIT = 1.5533          # just under 90 degrees

# --- command line ---

const EXPLORER_KEYS = ("--metric", "--rs", "--re", "--a", "--mass", "--charge",
    "--separation", "--radius", "--position", "--direction", "--background",
    "--backend", "--size", "--window", "--fov", "--frames")

const EXPLORER_HELP = """
Usage: grfly [options]

Fly through a named spacetime. Look with the mouse or the arrow keys,
move with W/A/S/D, move vertically with Space/Left-Shift, change speed
with the mouse wheel or -/=. Change render resolution with [ and ].
Esc releases the mouse; Esc again or the window button quits. Hovering
is blocked where a stationary observer cannot exist (horizons and
ergospheres); motion is treated in coordinate space.

  --metric NAME        minkowski (default), schwarzschild, soft-lump, kerr,
                       reissner-nordstrom, binary-black-hole,
                       constant-density-star
  --rs R, --re R, --a A, --mass M, --charge Q, --separation D, --radius R
                       metric parameters, as in grtrace
  --position X,Y,Z     starting camera position (default -20,0,0)
  --direction X,Y,Z    starting view direction (default 1,0,0)
  --background PATH    equirectangular sky image (default: colored
                       navigation grid — hue is longitude, stripes are latitude)
  --backend NAME       gpu (default; falls back to cpu with a warning) or cpu
  --size N             render width in pixels (default 128 on gpu, 48 on cpu)
  --window WxH         window size (default 1280x720)
  --fov DEG            horizontal field of view, 30 to 150 (default 90)
  --frames N           quit after N rendered frames (for smoke tests)
  -h, --help           show this help
"""

function explorer_options(args)
    options = Dict{String,String}()
    i = 1
    while i <= length(args)
        arg = args[i]
        startswith(arg, "--") || throw(ArgumentError("unexpected argument $arg"))
        parts = split(arg, '='; limit=2)
        key = first(parts)
        key in EXPLORER_KEYS || throw(ArgumentError("unknown option $key"))
        haskey(options, key) && throw(ArgumentError("duplicate option $key"))
        if length(parts) == 2
            value = last(parts)
        else
            i += 1
            i <= length(args) && !startswith(args[i], "--") ||
                throw(ArgumentError("missing value for $key"))
            value = args[i]
        end
        isempty(value) && throw(ArgumentError("missing value for $key"))
        options[key] = value
        i += 1
    end
    return options
end

function explorer_window(value)
    parts = split(value, 'x')
    length(parts) == 2 || throw(ArgumentError("--window expects WxH"))
    w, h = tryparse.(Int, parts)
    w isa Int && h isa Int && 320 <= w <= 3840 && 240 <= h <= 2160 ||
        throw(ArgumentError("--window expects integer WxH within 320x240 and 3840x2160"))
    return w, h
end

# --- camera geometry ---

function explorer_basis(forward)
    f = normalize(forward)
    world_up = abs(f[3]) < 0.999 ? SA[0.0, 0.0, 1.0] : SA[0.0, 1.0, 0.0]
    right = normalize(cross(f, world_up))
    return f, right, cross(right, f)
end

function explorer_headings(basis, width, height; fov = 90.0)
    f, right, up = basis
    horizontal = tan(fov/2)
    vertical = horizontal*height/width
    return [begin
                u = 2(i - 0.5)/width - 1
                v = 1 - 2(j - 0.5)/height
                normalize(f + right*(u*horizontal) + up*(v*vertical))
            end
            for j in 1:height, i in 1:width]
end

# --- flight ---

mutable struct Flight
    position::SVector{3,Float64}
    yaw::Float64
    pitch::Float64
    speed::Float64
    render_width::Int
end

flight_forward(flight) = begin
    cp = cos(flight.pitch)
    SA[cp*cos(flight.yaw), cp*sin(flight.yaw), sin(flight.pitch)]
end

"""Rotate the view by explicit angles: positive yaw turns left, positive pitch looks up."""
function apply_look_angles!(flight, dyaw, dpitch)
    flight.yaw += dyaw
    flight.pitch = clamp(flight.pitch + dpitch, -PITCH_LIMIT, PITCH_LIMIT)
    return flight
end

"""Mouse pixels (rightwards and downwards positive, as raylib reports) to angles:
moving the mouse right turns the view right, moving it down looks down."""
mouse_look_angles(dx, dy) = (-dx*MOUSE_SENSITIVITY, -dy*MOUSE_SENSITIVITY)

"""Arrow keys turn the view at a fixed rate: left/right yaw, up/down pitch."""
function apply_arrow_look!(flight, left, right, up, down, dt; rate = ARROW_TURN_RATE)
    return apply_look_angles!(flight, rate*dt*(left - right), rate*dt*(up - down))
end

"""Positions where a stationary observer cannot exist are off limits."""
function make_hazard(metric, capture)
    return function (position)
        event = GRT.initial_ray_position(position)
        metric(event)[1,1] < 0 || return true
        return !isnothing(capture) && capture(event) <= 0
    end
end

function step_position(position, direction, speed, dt, hazard)
    iszero(direction) && return position
    total = speed*dt
    # Substep so a fast frame cannot jump across a horizon.
    steps = clamp(ceil(Int, total/0.5), 1, 256)
    for _ in 1:steps
        candidate = position + (total/steps)*direction
        hazard(candidate) && return position
        position = candidate
    end
    return position
end

# --- per-frame rendering ---

render_height(width) = max(9, round(Int, 9*width/16))

"""Default explorer sky: hue encodes longitude, brightness stripes encode
latitude, so the black shadow and the lensing distortion both stand out."""
function navigation_sky(rows = 32, cols = 64)
    return [convert(RGB{Float64}, HSV(360*(j - 0.5)/cols, 1.0,
                                     isodd(i + j) ? 0.95 : 0.55))
            for i in 1:rows, j in 1:cols]
end

function normalize_sky(sky)
    return map(sky) do texel
        convert(RGB{Float64}, texel)
    end
end

pack_rgba(c::RGB{Float64}) = begin
    r = UInt8(round(clamp(c.r, 0, 1)*255))
    g = UInt8(round(clamp(c.g, 0, 1)*255))
    b = UInt8(round(clamp(c.b, 0, 1)*255))
    return 0xFF000000 | UInt32(b) << 16 | UInt32(g) << 8 | UInt32(r)
end

const BLACK_PIXEL = 0xFF000000

"""Trace one frame of `width` × height (16:9) pixels; returns RGBA pixels
in row-major order, ready for texture upload."""
function render_frame(position, basis, width, fov, metric, model, sky;
        escape_radius = norm(position) + 100, time_final = 1000, backend = "cpu")
    height = render_height(width)
    headings = explorer_headings(basis, width, height; fov)
    # Texture order is row-major; vec() would flatten column-major and shear
    # the image, so order the rays explicitly by display row and column.
    ordered = [headings[j, i] for j in 1:height for i in 1:width]
    if model isa NamedTuple
        camera = GRT.LagrangianRender(metric, basis[1], position)
        initial = GRT.gpu_momenta(camera, ordered)
    else
        initial = ordered
    end
    escape, limit = Float32(escape_radius), Float32(time_final)
    rays = if backend == "gpu"
        GRT.intel_trace(initial, position, model, escape_radius, time_final)
    elseif model isa NamedTuple
        ThreadsX.map(initial) do momentum
            GRT.device_trace(SVector{3,Float32}(position), Float32.(momentum),
                             model, escape, limit)
        end
    else
        ThreadsX.map(ordered) do heading
            GRT.optical_trace(SVector{3,Float32}(position), Float32.(heading),
                              Float32(model), escape, limit)
        end
    end
    buffer = Vector{UInt32}(undef, width*height)
    for k in eachindex(buffer)
        ray = rays[k]
        if ray[4] != 1
            buffer[k] = BLACK_PIXEL
        else
            heading = model isa Real && iszero(model) ? ordered[k] : ray[SA[1,2,3]]
            buffer[k] = pack_rgba(GRT.sample_sky(sky, heading))
        end
    end
    return (; buffer, width, height)
end

# --- window loop ---

function make_texture(width, height)
    image = gen_image_color(width, height, RLColor(0, 0, 0, 255))
    texture = load_texture_from_image(image)
    unload_image(image)
    set_texture_filter(texture, TEXTURE_FILTER_POINT)
    return texture
end

function hud_line(y, text)
    draw_text(text, 12, y, 20, RLColor(235, 235, 235, 255))
end

function run_window(flight, name, metric, model, sky, hazard;
        fov, window, frames_limit, backend)
    println("grfly: warming up render kernels (backend $backend)...")
    render_frame(flight.position, explorer_basis(flight_forward(flight)),
                 16, fov, metric, model, sky; backend)
    window_open = false
    try
        init_window(window..., "grfly — GRTracing explorer")
        window_open = true
        set_target_fps(60)
        set_exit_key(KEY_NULL)
        disable_cursor()
        width = flight.render_width
        height = render_height(width)
        texture = make_texture(width, height)
        frame = 0
        blocked = false
        while !window_should_close()
            dt = Float64(get_frame_time())
            if is_cursor_hidden()
                delta = get_mouse_delta()
                dyaw, dpitch = mouse_look_angles(Float64(delta.x), Float64(delta.y))
                apply_look_angles!(flight, dyaw, dpitch)
            elseif is_mouse_button_pressed(MOUSE_BUTTON_LEFT)
                disable_cursor()
            end
            apply_arrow_look!(flight, is_key_down(KEY_LEFT), is_key_down(KEY_RIGHT),
                              is_key_down(KEY_UP), is_key_down(KEY_DOWN), dt)
            is_key_pressed(KEY_ESCAPE) && (is_cursor_hidden() ? enable_cursor() : break)
            wheel = get_mouse_wheel_move()
            is_key_pressed(KEY_EQUAL) && (flight.speed = clamp(flight.speed*1.25, 1e-3, 1e4))
            is_key_pressed(KEY_MINUS) && (flight.speed = clamp(flight.speed/1.25, 1e-3, 1e4))
            wheel != 0 && (flight.speed = clamp(flight.speed*exp2(Float64(wheel)/2), 1e-3, 1e4))
            if is_key_pressed(KEY_LEFT_BRACKET) || is_key_pressed(KEY_RIGHT_BRACKET)
                flight.render_width = clamp(flight.render_width +
                    (is_key_pressed(KEY_RIGHT_BRACKET) ? 32 : -32), 32, 512)
                if flight.render_width != width
                    unload_texture(texture)
                    width = flight.render_width
                    height = render_height(width)
                    texture = make_texture(width, height)
                end
            end
            basis = explorer_basis(flight_forward(flight))
            move = SA[0.0, 0.0, 0.0]
            is_key_down(KEY_W) && (move += basis[1])
            is_key_down(KEY_S) && (move -= basis[1])
            is_key_down(KEY_D) && (move += basis[2])
            is_key_down(KEY_A) && (move -= basis[2])
            is_key_down(KEY_SPACE) && (move += SA[0.0, 0.0, 1.0])
            is_key_down(KEY_LEFT_SHIFT) && (move -= SA[0.0, 0.0, 1.0])
            previous = flight.position
            flight.position = step_position(flight.position, iszero(move) ? move : normalize(move),
                                             flight.speed, dt, hazard)
            blocked = !iszero(move) && flight.position == previous
            frame_render = render_frame(flight.position, basis, width, fov,
                                         metric, model, sky; backend)
            update_texture(texture, pointer(frame_render.buffer))
            begin_drawing()
            clear_background(RLColor(0, 0, 0, 255))
            draw_texture_pro(texture, RLRectangle(0, 0, width, height),
                             RLRectangle(0, 0, get_screen_width(), get_screen_height()),
                             RLColor(255, 255, 255, 255))
            hud_line(10, "grfly — $name ($backend backend)")
            position = flight.position
            hud_line(34, "position ($(round2(position[1])), $(round2(position[2])), $(round2(position[3])))   speed $(round3(flight.speed))")
            hud_line(58, "$width×$height render   $(get_fps()) fps" *
                         (blocked ? "   BLOCKED: cannot hover ahead" : ""))
            hud_line(82, "esc: release mouse · esc again: quit")
            end_drawing()
            frame += 1
            frames_limit > 0 && frame >= frames_limit && break
        end
        unload_texture(texture)
    finally
        window_open && close_window()
    end
    return 0
end

# --- entry point ---

function main(args)
    if any(arg -> arg in ("-h", "--help"), args)
        print(EXPLORER_HELP)
        return 0
    end
    try
        options = explorer_options(args)
        metric, capture = GRT.cli_metric(options)
        model = GRT.cli_metric(options; device=true)
        name = get(options, "--metric", "minkowski")
        position = GRT.cli_vector(get(options, "--position", "-20,0,0"), "--position")
        direction = GRT.cli_vector(get(options, "--direction", "1,0,0"), "--direction")
        iszero(direction) && throw(ArgumentError("--direction must be nonzero"))
        fov = GRT.cli_number(get(options, "--fov", "90"), "--fov")
        30 <= fov <= 150 || throw(ArgumentError("--fov must be between 30 and 150"))
        hazard = make_hazard(metric, capture)
        hazard(position) && throw(ArgumentError(
            "starting --position is inside a horizon or ergosphere, or on the wrong side of a capture surface"))
        frames_limit = tryparse(Int, get(options, "--frames", "0"))
        frames_limit isa Int && frames_limit >= 0 || throw(ArgumentError("--frames expects a nonnegative integer"))
        window = explorer_window(get(options, "--window", "1280x720"))

        backend = get(options, "--backend", "gpu")
        backend in ("cpu", "gpu") || throw(ArgumentError("--backend must be cpu or gpu"))
        gpu_ready = false
        if backend == "gpu"
            @eval import oneAPI
            gpu_ready = Base.invokelatest(() -> oneAPI.functional())
            gpu_ready || println("grfly: no functional Intel GPU device; falling back to cpu")
            backend = gpu_ready ? "gpu" : "cpu"
        end
        size = tryparse(Int, get(options, "--size", backend == "gpu" ? "128" : "48"))
        size isa Int && 16 <= size <= 512 || throw(ArgumentError("--size must be between 16 and 512"))

        sky = if haskey(options, "--background")
            normalize_sky(GRT.load(options["--background"]))
        else
            navigation_sky()
        end

        flight = Flight(position, atan(direction[2], direction[1]),
                        asin(clamp(direction[3], -1, 1) / norm(direction)), 2.0, size)
        return run_window(flight, name, metric, model, sky, hazard;
                          fov, window, frames_limit, backend)
    catch err
        err isa InterruptException && rethrow()
        print(stderr, "grfly: ")
        showerror(stderr, err)
        println(stderr)
        return 1
    end
end

# Keep the library usable on Julia 1.10, before the app entry-point macro.
@static if VERSION >= v"1.11"
    @eval @main
end

end # module
