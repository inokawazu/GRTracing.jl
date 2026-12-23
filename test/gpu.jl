@testset "Optical tracer vs. CPU geodesics" begin
    mktempdir() do dir
        output = joinpath(dir, "unsupported.png")
        @test GR.main([output, "--backend=gpu",
                       "--metric=-dt^2+dx^2+dy^2+dz^2", "--coords=t,x,y,z"]) == 1
        @test !isfile(output)
    end
    position = SA[-20.,0.,0.]
    camera = GR.LagrangianRender(x -> GR.schwarzschild_metric_iso_cart(x; rs=1.),
                                 SA[1.,0.,0.], position)
    # Impact parameters bracket the photon capture threshold (~10.39).
    pixels = [(0.5,0.5), (0.78,0.5), (0.84,0.5), (0.95,0.5), (0.1,0.2)]
    headings = [GR.pixel_coord_to_heading(p; cam_matrix=camera.cam_matrix) for p in pixels]
    function compare(rays)
        for (pixel, ray) in zip(pixels, rays)
            reference = GR.trace_pixel(camera, pixel; escape_radius=40.,
                capture_surface=x -> norm(x[SA[2,3,4]]) - 1.001)
            @test ray[4] == (reference.outcome == :escaped ? 1 : -1)
            if reference.outcome == :escaped
                @test ray[SA[1,2,3]] ≈ normalize(reference.heading[SA[2,3,4]]) atol=1e-4
            end
        end
    end
    compare([GR.optical_trace(Float32.(position), Float32.(d), 1f0, 40f0, 1000f0) for d in headings])
    for rs in (0f0, 1f0)
        @test GR.optical_trace(Float32.(position), Float32.(headings[1]), rs, 40f0, 1f0)[4] == 0
    end
    if get(ENV, "GRTRACING_TEST_GPU", "") == "1"
        compare(GR.intel_trace(headings, position, 1., 40., 1000.))
        flat = GR.LagrangianRender(GR.minkowski_cart, SA[1.,0.,0.], position)
        sky = reshape(1:512, 16, 32)
        @test GR.render_gpu(flat, 9, sky, 0.) == GR.render_sky(flat, 9; sky_image=sky)
    end
end

@testset "Stationary GPU tracer vs. CPU geodesics" begin
    position = SA[-20.,0.,0.]
    specs = [
        ("soft-lump", Dict("--metric"=>"soft-lump","--rs"=>"1"),
            x->GR.soft_lump_metric_iso_cart(x;rs=1.), nothing),
        ("kerr", Dict("--metric"=>"kerr","--re"=>"2","--a"=>"0.5"),
            x->GR.kerr_metric_pseudo_cart(x;re=2.,a=0.5),
            x->GR.kerr_radius(x,0.5) - 1.001*(1+sqrt(0.75))),
        ("reissner-nordstrom", Dict("--metric"=>"reissner-nordstrom","--mass"=>"1","--charge"=>"0.5"),
            x->GR.reissner_nordstrom_cart(x;mass=1.,charge=0.5),
            x->norm(x[SA[2,3,4]]) - 1.001*(1+sqrt(0.75))),
        ("binary-black-hole", Dict("--metric"=>"binary-black-hole","--mass"=>"1","--separation"=>"6"),
            x->GR.majumdar_papapetrou_cart(x;mass=1.,separation=6.),
            x->minimum(GR.binary_distances(x,6.)) - 0.01),
        ("constant-density-star", Dict("--metric"=>"constant-density-star","--mass"=>"0.5","--radius"=>"3"),
            x->GR.constant_density_star_cart(x;mass=0.5,radius=3.), nothing),
    ]
    pixels = [(0.5,0.5), (0.78,0.5), (0.84,0.5), (0.95,0.5), (0.1,0.2), (0.60,0.5)]
    for (name, opts, metf, capture) in specs
        camera = GR.LagrangianRender(metf, SA[1.,0.,0.], position)
        model = GR.cli_metric(opts; device=true)
        headings = [GR.pixel_coord_to_heading(px; cam_matrix=camera.cam_matrix) for px in pixels]
        momenta = GR.gpu_momenta(camera, headings)
        rays = [GR.device_trace(Float32.(position), Float32.(mu), model, 40f0, 1000f0) for mu in momenta]
        for (px, ray) in zip(pixels, rays)
            reference = GR.trace_pixel(camera, px; escape_radius=40., capture_surface=capture)
            expected = reference.outcome == :escaped ? 1f0 :
                       reference.outcome == :captured ? -1f0 : 0f0
            @test ray[4] == expected
            if reference.outcome == :escaped
                @test normalize(ray[SA[1,2,3]]) ≈ normalize(reference.heading[SA[2,3,4]]) atol=1e-4
            end
        end
        if get(ENV, "GRTRACING_TEST_GPU", "") == "1"
            grays = GR.intel_trace(momenta, position, model, 40., 1000.)
            @test [r[4] for r in grays] == [r[4] for r in rays]
            @test all(maximum(abs.(normalize(g[SA[1,2,3]]) .- normalize(r[SA[1,2,3]]))) < 1e-4
                      for (g, r) in zip(grays, rays))
            sky = [Gray(isodd(i+j) ? 0.8 : 0.2) for i in 1:16, j in 1:32]
            device_mask = GR.render_gpu(camera, 16, sky, model; escape_radius=40.) .== 0
            cpu_mask = GR.render_sky(camera, 16; sky_image=sky, escape_radius=40.,
                                     capture_surface=capture) .== 0
            @test count(device_mask .!= cpu_mask) == 0
        end
    end
end
