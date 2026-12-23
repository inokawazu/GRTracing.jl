# Compile the arithmetic tree into functions of position; never execute input as Julia code.
# Degree 0 is a scalar, 1 a covector, and 2 a symmetric metric matrix.
function form_product(left, right)
    dl, f = left
    dr, g = right
    dl + dr <= 2 || throw(ArgumentError("degree exceeds two in the differentials"))
    if dl == dr == 1
        return 2, function (x)
            a, b = f(x), g(x)
            return (a * b' + b * a') / 2
        end
    end
    return dl + dr, x -> f(x) * g(x)
end

function form_sum(left, right)
    d, f = left
    e, g = right
    d == e || throw(ArgumentError("cannot add terms of different differential degree"))
    return d, x -> f(x) + g(x)
end

function parse_form(node, coords, diffs)
    if node isa Real && isfinite(node)
        return 0, x -> node
    elseif node isa Symbol
        i = findfirst(==(node), coords)
        isnothing(i) || return 0, x -> x[i]
        j = findfirst(==(node), diffs)
        if !isnothing(j)
            basis = SVector{4}(ntuple(k -> Float64(k == j), 4))
            return 1, x -> basis
        end
        throw(ArgumentError("unknown coordinate or differential: $node"))
    end
    node isa Expr && node.head == :call || throw(ArgumentError("expected a line-element expression"))
    op, raw... = node.args
    args = map(arg -> parse_form(arg, coords, diffs), raw)
    if op === :* && length(args) >= 2
        return reduce(form_product, args)
    elseif op === :+ && !isempty(args)
        return reduce(form_sum, args)
    elseif op === :- && length(args) in (1, 2)
        d, f = last(args)
        negative = (d, x -> -f(x))
        return length(args) == 1 ? negative : form_sum(first(args), negative)
    elseif op === :/ && length(args) == 2 && args[2][1] == 0
        d, numerator = args[1]
        _, denominator = args[2]
        return d, x -> numerator(x) / denominator(x)
    elseif op === :^ && length(args) == 2
        d, base = args[1]
        e, power = args[2]
        d == 1 && raw[2] == 2 && return form_product(args[1], args[1])
        d == e == 0 && return 0, x -> base(x)^power(x)
    elseif length(args) == 1 && args[1][1] == 0 && op in (:sin, :cos, :sqrt, :exp, :log)
        func = getfield(Base, op)
        _, arg = only(args)
        return 0, x -> func(arg(x))
    end
    throw(ArgumentError("unsupported operation or differential degree: $op"))
end

function line_element_metric(expression, coordinates)
    coords = Symbol.(strip.(split(coordinates, ',')))
    length(coords) == length(unique(coords)) == 4 && all(Base.isidentifier ∘ string, coords) ||
        throw(ArgumentError("--coords requires four distinct identifiers (time first)"))
    diffs = Symbol.("d" .* string.(coords))
    isdisjoint(coords, diffs) || throw(ArgumentError("coordinate names overlap differential names"))
    degree, metric = parse_form(Meta.parse(expression), coords, diffs)
    degree == 2 || throw(ArgumentError("the line element must be quadratic in the differentials"))
    return metric
end

# Pull back a spherical-coordinate metric so the camera, ODE and sky sphere
# continue to use Cartesian positions and velocities.
function spherical_to_cartesian_metric(metric)
    return function (position)
        t, x, y, z = position
        ρ = hypot(x, y)
        r = hypot(ρ, z)
        iszero(ρ) && throw(DomainError(position, "spherical chart is singular on the polar axis"))
        q = SA[t, r, atan(ρ, z), atan(y, x)]
        J = SA[1 0 0 0;
               0 x/r y/r z/r;
               0 x*z/(ρ*r^2) y*z/(ρ*r^2) -ρ/r^2;
               0 -y/ρ^2 x/ρ^2 0]
        return J' * metric(q) * J
    end
end
