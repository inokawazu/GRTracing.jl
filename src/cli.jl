const NAMED_METRICS = ("minkowski", "schwarzschild", "soft-lump", "kerr",
                       "reissner-nordstrom", "binary-black-hole", "constant-density-star")

const CLI_HELP = """
Usage: grtrace OUTPUT.png [options]

  --background PATH     Equirectangular sky image (default: checkerboard)
  --backend NAME        cpu (default), or gpu (Intel; all named metrics)
  --metric NAME|EXPR    Named metric (default: minkowski) or a line element
                        Names: $(join(NAMED_METRICS, ", "))
  --coords T,X,Y,Z      Custom metric coordinate names in chart order, time first
  --chart NAME          Custom metric chart: cartesian (default) or spherical (t,r,θ,φ)
  --position X,Y,Z      Cartesian camera position (default: -20,0,0)
  --direction X,Y,Z     Cartesian viewing direction (default: 1,0,0)
  --size N              Output width and height in pixels (default: 64)
  --rs R                Schwarzschild isotropic horizon or soft-lump scale (default: 1)
  --re R                Kerr equatorial static-limit radius (default: 1)
  --a A                 Kerr spin length, |A| <= re/2 (default: 0)
  --mass M              Charged hole, each binary member, or star mass (default: 1)
  --charge Q            Reissner–Nordström charge, |Q| <= M (default: 0.8M)
  --separation D        Binary coordinate separation along y (default: 6M)
  --radius R            Stellar surface radius, R > 9M/4 (default: 4M)
  -h, --help            Show this help
"""

function cli_options(args)
    options = Dict{String,String}()
    output = nothing
    i = 1
    while i <= length(args)
        arg = args[i]
        if startswith(arg, "--")
            parts = split(arg, '='; limit=2)
            key = first(parts)
            key in ("--background", "--backend", "--metric", "--position", "--direction",
                    "--size", "--rs", "--re", "--a", "--coords", "--chart", "--mass",
                    "--charge", "--separation", "--radius") || throw(ArgumentError("unknown option $key"))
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
        else
            startswith(arg, "-") && throw(ArgumentError("unknown option $arg"))
            isnothing(output) || throw(ArgumentError("expected only one output path"))
            output = arg
        end
        i += 1
    end
    !isnothing(output) && endswith(lowercase(output), ".png") ||
        throw(ArgumentError("expected a PNG output path"))
    return output, options
end

function cli_number(value, option)
    n = tryparse(Float64, value)
    !isnothing(n) && isfinite(n) || throw(ArgumentError("$option expects finite numbers"))
    return n
end

function cli_vector(value, option)
    xyz = split(value, ',')
    length(xyz) == 3 || throw(ArgumentError("$option expects X,Y,Z"))
    return SVector{3}(map(x -> cli_number(x, option), xyz))
end

function cli_metric(options; device=false)
    name = get(options, "--metric", "minkowski")
    for (key, applicable) in (("--rs", ("schwarzschild", "soft-lump")),
                              ("--re", ("kerr",)), ("--a", ("kerr",)),
                              ("--mass", ("reissner-nordstrom", "binary-black-hole", "constant-density-star")),
                              ("--charge", ("reissner-nordstrom",)), ("--separation", ("binary-black-hole",)),
                              ("--radius", ("constant-density-star",)))
        haskey(options, key) && name ∉ applicable &&
            throw(ArgumentError("$key does not apply to $name"))
    end
    if haskey(options, "--coords")
        name in NAMED_METRICS &&
            throw(ArgumentError("--coords is for a custom line element"))
        metric = line_element_metric(name, options["--coords"])
        chart = get(options, "--chart", "cartesian")
        chart == "cartesian" && return metric, nothing
        chart == "spherical" && return spherical_to_cartesian_metric(metric), nothing
        throw(ArgumentError("--chart must be cartesian or spherical"))
    elseif haskey(options, "--chart")
        throw(ArgumentError("--chart requires a custom line element with --coords"))
    elseif name == "minkowski"
        device && return 0f0
        return minkowski_cart, nothing
    elseif name in ("schwarzschild", "soft-lump")
        rs = cli_number(get(options, "--rs", "1"), "--rs")
        rs > 0 || throw(ArgumentError("--rs must be positive"))
        if name == "schwarzschild"
            device && return Float32(rs)
            return x -> schwarzschild_metric_iso_cart(x; rs), x -> norm(x[SA[2,3,4]]) - 1.001rs
        end
        device && return (; kind=Val(:soft), scale=Float32(rs))
        return x -> soft_lump_metric_iso_cart(x; rs), nothing
    elseif name == "kerr"
        re = cli_number(get(options, "--re", "1"), "--re")
        a = cli_number(get(options, "--a", "0"), "--a")
        re > 0 && abs(a) <= re/2 || throw(ArgumentError("Kerr requires re > 0 and |a| <= re/2"))
        horizon = re/2 + sqrt((re/2 - a) * (re/2 + a))
        device && return (; kind=Val(:kerr), re=Float32(re), a=Float32(a), cutoff=Float32(1.001horizon))
        return x -> kerr_metric_pseudo_cart(x; re, a), x -> kerr_radius(x, a) - 1.001horizon
    elseif name in ("reissner-nordstrom", "binary-black-hole", "constant-density-star")
        mass = cli_number(get(options, "--mass", "1"), "--mass")
        mass > 0 || throw(ArgumentError("--mass must be positive"))
        if name == "reissner-nordstrom"
            charge = cli_number(get(options, "--charge", string(0.8mass)), "--charge")
            abs(charge) <= mass || throw(ArgumentError("--charge must satisfy |Q| <= M"))
            horizon = mass + sqrt((mass - charge)*(mass + charge))
            device && return (; kind=Val(:charged), mass=Float32(mass), charge=Float32(charge), cutoff=Float32(1.001horizon))
            return x -> reissner_nordstrom_cart(x; mass, charge), x -> norm(x[SA[2,3,4]]) - 1.001horizon
        elseif name == "binary-black-hole"
            separation = cli_number(get(options, "--separation", string(6mass)), "--separation")
            separation > 0 || throw(ArgumentError("--separation must be positive"))
            # Extremal horizons are coordinate points. Keep the two numerical cutoffs disjoint.
            cutoff = min(0.01mass, separation/4)
            device && return (; kind=Val(:binary), mass=Float32(mass), offset=Float32(separation/2), cutoff=Float32(cutoff))
            return x -> majumdar_papapetrou_cart(x; mass, separation),
                   x -> minimum(binary_distances(x, separation)) - cutoff
        end
        radius = cli_number(get(options, "--radius", string(4mass)), "--radius")
        radius > 9mass/4 || throw(ArgumentError("--radius must exceed 9M/4 for finite central pressure"))
        device && return (; kind=Val(:star), mass=Float32(mass), radius=Float32(radius))
        return x -> constant_density_star_cart(x; mass, radius), nothing
    end
    throw(ArgumentError("unknown metric $name; for a line element supply --coords"))
end

function main(args)
    if any(arg -> arg in ("-h", "--help"), args)
        print(CLI_HELP)
        return 0
    end
    try
        output, options = cli_options(args)
        n = tryparse(Int, get(options, "--size", "64"))
        !isnothing(n) && n > 0 || throw(ArgumentError("--size must be a positive integer"))
        position = cli_vector(get(options, "--position", "-20,0,0"), "--position")
        direction = cli_vector(get(options, "--direction", "1,0,0"), "--direction")
        !iszero(direction) || throw(ArgumentError("--direction must be nonzero"))
        metric, capture_surface = cli_metric(options)
        backend = get(options, "--backend", "cpu")
        backend in ("cpu", "gpu") || throw(ArgumentError("--backend must be cpu or gpu"))
        name = get(options, "--metric", "minkowski")
        backend == "gpu" && name ∉ NAMED_METRICS &&
            throw(ArgumentError("custom line elements require --backend cpu"))
        event = initial_ray_position(position)
        if !isnothing(capture_surface) && capture_surface(event) <= 0
            throw(ArgumentError("--position must be outside the capture surface"))
        end
        g = metric(event)
        g[1,1] < 0 || throw(ArgumentError("a stationary camera is not timelike at --position"))
        isposdef(Symmetric(g[2:4,2:4])) ||
            throw(ArgumentError("spatial metric must be positive definite at --position"))
        sky = if haskey(options, "--background")
            load(options["--background"])
        else
            [Gray(isodd(row + col) ? 0.8 : 0.2) for row in 1:16, col in 1:32]
        end
        sky isa AbstractMatrix && !isempty(sky) || throw(ArgumentError("expected a nonempty 2D sky image"))
        camera = LagrangianRender(metric, direction, position)
        image = if backend == "gpu"
            render_gpu(camera, n, sky, cli_metric(options; device=true))
        else
            render_sky(camera, n; sky_image=sky, capture_surface)
        end
        save(output, image)
        return 0
    catch err
        err isa InterruptException && rethrow()
        print(stderr, "grtrace: ")
        showerror(stderr, err)
        println(stderr)
        return 1
    end
end
