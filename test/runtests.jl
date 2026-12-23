using Test, StaticArrays, LinearAlgebra
using Colors: Gray, RGB
import GRTracing as GR
include("gpu.jl")
include("explorer.jl")

@testset "Named lens metrics" begin
    p = SA[0.,5.,0.,0.]
    rn, capture = GR.cli_metric(Dict("--metric"=>"reissner-nordstrom", "--charge"=>"0"))
    @test rn(p) ≈ GR.kerr_metric_pseudo_cart(p; re=2., a=0.)
    @test capture(SA[0.,2.,0.,0.]) < 0 < capture(p)
    binary, surface = GR.cli_metric(Dict("--metric"=>"binary-black-hole"))
    @test binary(p)[1,1] ≈ -(1 + 2/sqrt(34))^(-2)
    @test surface(SA[0.,0.,-3.,0.]) < 0
    @test surface(SA[0.,0.,3.,0.]) < 0 < surface(SA[0.,0.,0.,0.])
    star, surface = GR.cli_metric(Dict("--metric"=>"constant-density-star"))
    @test isnothing(surface)
    @test all(isfinite, star(zero(p)))
    @test star(p)[1,1] ≈ -(1 - 2/5)
    @test star(SA[0.,4.,0.,0.]) ≈ star(SA[0.,4.00000001,0.,0.])
    for (name, key, value) in (("constant-density-star", "--radius", "2.25"),
                               ("binary-black-hole", "--separation", "0"),
                               ("reissner-nordstrom", "--charge", "2"))
        @test_throws ArgumentError GR.cli_metric(Dict("--metric"=>name, key=>value))
    end
    mktempdir() do dir
        for name in ("reissner-nordstrom", "binary-black-hole", "constant-density-star")
            path = joinpath(dir, "$name.png")
            @test GR.main([path, "--metric", name, "--size", "3"]) == 0
            @test size(GR.load(path)) == (3,3)
        end
    end
end

@testset "CLI renders PNGs" begin
    mktempdir() do dir
        checker = joinpath(dir, "checker.png")
        rendered = joinpath(dir, "rendered.png")
        @test GR.main([checker, "--size=12"]) == 0
        sky = GR.load(checker)
        @test size(sky) == (12, 12)
        @test length(unique(sky)) == 2
        @test GR.main([rendered, "--metric=-dt^2+dx^2+dy^2+dz^2",
                       "--coords=t,x,y,z", "--size=12"]) == 0
        @test GR.load(rendered) == sky
        @test GR.main([rendered, "--background", checker, "--size", "1",
                       "--metric", "schwarzschild", "--position=-20,0,0"]) == 0
        @test iszero(only(GR.load(rendered)))
        @test GR.main([rendered, "--direction=0,0,0"]) != 0
    end
end

@testset "Line element inputs" begin
    x = SA[0.,2.,3.,4.]
    metric = GR.line_element_metric("-du^2 + (1+p^2)*dp^2 + dq^2 + ds^2 + 2*q*du*ds", "u,p,q,s")
    @test metric(x) == SA[-1 0 0 3; 0 5 0 0; 0 0 1 0; 3 0 0 1]
    sphere, _ = GR.cli_metric(Dict("--coords"=>"t,r,h,p", "--chart"=>"spherical",
        "--metric"=>"-dt^2+dr^2+r^2*(dh^2+sin(h)^2*dp^2)"))
    @test sphere(x) ≈ GR.minkowski_cart(x)
    for expr in ("dt^3", "dx^2 + 1", "dt^2 / dx", "dt^2; x", "unknown(x)*dx^2")
        @test_throws ArgumentError GR.line_element_metric(expr, "t,x,y,z")
    end
end

@testset "Background projection and ray outcomes" begin
    @test GR.sphere_to_uv(GR.cart_to_sphere(SA[0,0,1]))[2] == 0
    @test GR.sphere_to_uv(GR.cart_to_sphere(SA[0,0,-1]))[2] == 1
    @test GR.sphere_to_uv(GR.cart_to_sphere(SA[0,-1,0]))[1] ≈ 0.75

    metric = GR.minkowski_cart
    camera = GR.LagrangianRender(vp -> GR.lagrangian(metric, vp), metric,
                                 SA[0.,0.,0.], SA[1 0 0; 0 1 0; 0 0 1])
    sky = reshape(1:60, 6, 10)
    image = GR.render_sky(camera, 3; sky_image=sky, escape_radius=2.)
    @test image[[1,3], [1,3]] == sky[[2,5], [9,2]]
    center = (0.5, 0.5)
    @test GR.trace_pixel(camera, center; escape_radius=2.).outcome == :escaped
    @test GR.trace_pixel(camera, center; time_final=1., escape_radius=2.).outcome == :incomplete
    @test all(iszero, GR.render_sky(camera, 2; sky_image=sky, time_final=1., escape_radius=2.))
    pixels = [center, (0.25, 0.75)]
    @test GR.render_pixels2headings(camera, pixels; escape_radius=2.) ==
          [GR.render_pixel2heading(camera, p; escape_radius=2.) for p in pixels]
end

@testset "Schwarzschild geodesics" begin
    metric = x -> GR.schwarzschild_metric_iso_cart(x; rs=1.)
    camera = GR.LagrangianRender(metric, SA[1.,0.,0.], SA[-20.,0.,0.])
    options = (; escape_radius=40., capture_surface=x -> norm(x[SA[2,3,4]]) - 1.01)
    @test GR.trace_pixel(camera, (0.5, 0.5); options...).outcome == :captured
    pixel = (0.95, 0.5)
    ray = GR.trace_pixel(camera, pixel; options...)
    refined = GR.trace_pixel(camera, pixel; options..., abstol=1e-11, reltol=1e-9)
    @test ray.outcome == refined.outcome == :escaped
    @test norm(ray.position[SA[2,3,4]]) ≈ 40.
    @test abs(dot(ray.heading, metric(ray.position), ray.heading)) < 1e-6
    @test ray.heading ≈ refined.heading rtol=1e-5
end

@testset "Kerr normalization and batched derivatives" begin
    x = SA[0.,4.,0.,0.]
    g = GR.kerr_metric_pseudo_cart(x; re=2., a=0., c=3.)
    @test g[1,1] ≈ -9 * (1 - 2/4)
    @test g[1,2] ≈ 3 * 2/4
    @test det(g) ≈ -9

    metric = x -> GR.soft_lump_metric_iso_cart(x; rs=1.)
    lag = vp -> GR.lagrangian(metric, vp)
    v = SA[1.,0.1,0.2,0.3]
    states = Matrix(hcat(vcat(v,x), vcat(-v,x)))
    derivatives = fill(NaN, size(states))
    GR.lagrangian_accel!(lag, derivatives, states)
    for (j, velocity) in enumerate((v, -v))
        @test derivatives[:, j] ≈ vcat(GR.lagrangian_accel(lag, velocity, x), velocity)
    end
end
