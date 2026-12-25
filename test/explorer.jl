using Raylib_jll

@testset "grfly raylib key constants" begin
    # grfly binds raylib by hand (Raylib.jl needs CEnum 0.4, which conflicts
    # with oneAPI), so its KEY_* values are pinned in src/explorer.jl. Check
    # every one of them against the raylib.h header shipped in Raylib_jl,
    # the same raylib binary grfly links against.
    header = joinpath(Raylib_jll.artifact_dir, "include", "raylib.h")
    @test isfile(header)
    values = Dict{String,Int}()
    for line in eachline(header)
        m = match(r"^\s*(KEY_[A-Z_0-9]+)\s*=\s*(\d+)", line)
        m === nothing && continue
        haskey(values, m[1]) || (values[m[1]] = parse(Int, m[2]))
    end
    pinned = ("KEY_NULL", "KEY_A", "KEY_D", "KEY_S", "KEY_W", "KEY_SPACE",
              "KEY_MINUS", "KEY_EQUAL", "KEY_LEFT_BRACKET", "KEY_RIGHT_BRACKET",
              "KEY_ESCAPE", "KEY_LEFT_SHIFT",
              "KEY_LEFT", "KEY_RIGHT", "KEY_DOWN", "KEY_UP")
    for name in pinned
        @test haskey(values, name)
        @test getproperty(GR.Explorer, Symbol(name)) == values[name]
    end
    # No copy-paste slips between neighboring constants.
    @test length(unique(getproperty(GR.Explorer, Symbol(n)) for n in pinned)) == length(pinned)
end

@testset "grfly options" begin
    @test GR.Explorer.explorer_options(String[]) == Dict{String,String}()
    @test GR.Explorer.explorer_options(["--size=64"])["--size"] == "64"
    @test GR.Explorer.explorer_options(["--size", "64", "--metric=schwarzschild"]) ==
          Dict("--size" => "64", "--metric" => "schwarzschild")
    @test_throws ArgumentError GR.Explorer.explorer_options(["out.png"])
    @test_throws ArgumentError GR.Explorer.explorer_options(["--nope=1"])
    @test_throws ArgumentError GR.Explorer.explorer_options(["--size"])
    @test_throws ArgumentError GR.Explorer.explorer_options(["--size=1", "--size=2"])
    @test GR.Explorer.explorer_window("1280x720") == (1280, 720)
    @test_throws ArgumentError GR.Explorer.explorer_window("720")
    @test_throws ArgumentError GR.Explorer.explorer_window("100x100")
    @test GR.Explorer.main(["-h"]) == 0
    @test GR.Explorer.main(["--metric", "bogus"]) == 1
    @test GR.Explorer.main(["--fov", "200"]) == 1
    @test GR.Explorer.main(["--position=0,0,0", "--metric=schwarzschild"]) == 1
end

@testset "grfly camera geometry" begin
    basis = GR.Explorer.explorer_basis(SA[1., 0., 0.])
    f, right, up = basis
    @test f ≈ SA[1., 0., 0.]
    @test up[3] > 0.99
    @test abs(norm(right) - 1) < 1e-12 && abs(norm(up) - 1) < 1e-12
    # Facing the pole falls back to a non-degenerate reference direction.
    polar = GR.Explorer.explorer_basis(SA[0., 0., 1.])
    @test !iszero(polar[2])
    @test abs(norm(polar[2]) - 1) < 1e-12
    headings = GR.Explorer.explorer_headings(basis, 3, 3; fov = 90.)
    @test size(headings) == (3, 3)
    @test all(h -> abs(norm(h) - 1) < 1e-12, headings)
    @test headings[2,2] ≈ f atol=1e-12
    @test dot(headings[2,3], right) > dot(headings[2,1], right)
    @test dot(headings[1,2], up) > dot(headings[3,2], up)
    wide = GR.Explorer.explorer_headings(basis, 5, 5; fov = 90.)
    @test length(wide) == 25
end

@testset "grfly flight" begin
    opts = Dict("--metric" => "schwarzschild")
    metric, capture = GR.cli_metric(opts)
    hazard = GR.Explorer.make_hazard(metric, capture)
    @test !hazard(SA[-20., 0., 0.])
    @test hazard(SA[0.5, 0., 0.])            # inside the horizon
    # A Kerr hover check: ergosphere at r < re on the equator.
    kerr_metric, _ = GR.cli_metric(Dict("--metric" => "kerr", "--re" => "2", "--a" => "0.5"))
    kerr_hazard = GR.Explorer.make_hazard(kerr_metric, nothing)
    @test kerr_hazard(SA[1.5, 0., 0.])
    @test !kerr_hazard(SA[3., 0., 0.])
    # Straight-line motion and horizon blocking with substeps.
    moved = GR.Explorer.step_position(SA[-20., 0., 0.], SA[1., 0., 0.], 2., 0.5, hazard)
    @test moved ≈ SA[-19., 0., 0.]
    blocked = GR.Explorer.step_position(SA[1.2, 0., 0.], SA[-1., 0., 0.], 2., 0.5, hazard)
    @test blocked ≈ SA[1.2, 0., 0.]
    zoomed = GR.Explorer.step_position(SA[-20., 0., 0.], SA[1., 0., 0.], 100., 0.5, hazard)
    @test zoomed ≈ SA[-1.5, 0., 0.]          # substeps end just outside the horizon
    @test !hazard(zoomed)
    flight = GR.Explorer.Flight(SA[-20., 0., 0.], 0., 0., 2., 128)
    @test GR.Explorer.flight_forward(flight) ≈ SA[1., 0., 0.]
    # Arrow keys: left/right yaw, up/down pitch, at the documented rate.
    turning = GR.Explorer.Flight(SA[-20., 0., 0.], 0., 0., 2., 128)
    GR.Explorer.apply_arrow_look!(turning, false, true, false, false, 0.5)   # right 0.5 s
    @test turning.yaw ≈ -0.5*GR.Explorer.ARROW_TURN_RATE
    GR.Explorer.apply_arrow_look!(turning, true, false, false, false, 0.5)   # left 0.5 s
    @test turning.yaw ≈ 0
    looking = GR.Explorer.Flight(SA[-20., 0., 0.], 0., 0., 2., 128)
    GR.Explorer.apply_arrow_look!(looking, false, false, true, false, 0.5)   # up 0.5 s
    @test looking.pitch ≈ 0.5*GR.Explorer.ARROW_TURN_RATE
    @test GR.Explorer.flight_forward(looking)[3] > 0
    GR.Explorer.apply_arrow_look!(looking, false, false, true, false, 10.)   # clamps at the pole
    @test looking.pitch == GR.Explorer.PITCH_LIMIT
    # Mouse: rightwards/downwards pixels must turn right/look down.
    dyaw, dpitch = GR.Explorer.mouse_look_angles(100., 50.)
    @test dyaw ≈ -100*GR.Explorer.MOUSE_SENSITIVITY
    @test dpitch ≈ -50*GR.Explorer.MOUSE_SENSITIVITY
    mousing = GR.Explorer.Flight(SA[-20., 0., 0.], 0., 0., 2., 128)
    GR.Explorer.apply_look_angles!(mousing, GR.Explorer.mouse_look_angles(100., 50.)...)
    @test mousing.yaw < 0 && mousing.pitch < 0
end

@testset "grfly frames" begin
    position = SA[-20., 0., 0.]
    basis = GR.Explorer.explorer_basis(SA[1., 0., 0.])
    flat_model = GR.cli_metric(Dict{String,String}(); device=true)
    flat_metric, _ = GR.cli_metric(Dict{String,String}())
    sky = GR.Explorer.normalize_sky([Gray(isodd(i + j) ? 0.8 : 0.2) for i in 1:16, j in 1:32])
    flat = GR.Explorer.render_frame(position, basis, 16, 90., flat_metric, flat_model, sky)
    @test flat.width == 16 && flat.height == 9
    @test length(flat.buffer) == 16*9
    @test all(!=(GR.Explorer.BLACK_PIXEL), flat.buffer)
    # Every display pixel samples the sky at its own heading (row-major
    # correspondence between buffer index and camera ray).
    headings = GR.Explorer.explorer_headings(basis, flat.width, flat.height; fov = 90.)
    for (j, i) in ((1, 1), (5, 3), (9, 8), (4, 13), (9, 16))
        k = (j - 1)*flat.width + i
        @test flat.buffer[k] == GR.Explorer.pack_rgba(GR.sample_sky(sky, headings[j, i]))
    end

    # The default sky is colorful and direction-coded: hue varies with longitude.
    nav = GR.Explorer.navigation_sky()
    @test size(nav) == (32, 64)
    @test all(c -> c isa RGB{Float64}, nav)
    @test all(c -> max(c.r, c.g, c.b) > 0.5, nav)         # nothing near black
    @test nav[16, 1] != nav[16, 33]                        # opposite hues across the sky

    # A black hole against the navigation sky has a clearly visible shadow:
    # the darkest pixels near screen center are pure black, the sky is not.
    opts = Dict("--metric" => "schwarzschild", "--rs" => "1")
    metric, capture = GR.cli_metric(opts)
    model = GR.cli_metric(opts; device=true)
    hole = GR.Explorer.render_frame(position, basis, 32, 90., metric, model, nav)
    @test hole.width == 32 && hole.height == 18
    @test count(==(GR.Explorer.BLACK_PIXEL), hole.buffer) > 0   # shadow ahead
    @test count(!=(GR.Explorer.BLACK_PIXEL), hole.buffer) > 0   # sky around it
    # The shadow sits at the center of the view.
    @test hole.buffer[(9-1)*32 + 16] == GR.Explorer.BLACK_PIXEL

    if get(ENV, "GRTRACING_TEST_GPU", "") == "1"
        gpu = GR.Explorer.render_frame(position, basis, 32, 90., metric, model, nav; backend="gpu")
        @test gpu.buffer == hole.buffer
    end
end
