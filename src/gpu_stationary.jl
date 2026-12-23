# Stationary metrics: p_t is conserved along rays. Evolve the canonical
# variables (x, p) with H = ½ p_μ g^μν(x) p_ν. Each metric supplies the
# raised momentum g⁻¹p and an analytic ∂H/∂x, so device kernels need no
# automatic differentiation or heap allocation.

@inline spatial_norm(x) = sqrt(dot(x,x))

# soft lump: g = diag(-1, w⁴, w⁴, w⁴), w = 1 + s/(r + s)
# (soft_lump_metric_iso_cart builds rp = w² and squares it once more.)
function raised_momentum(::Val{:soft}, m, x, p, pt)
    r = spatial_norm(x)
    w = 1 + m.scale/(r + m.scale)
    return -pt, p/w^4
end

function hamiltonian_gradient(::Val{:soft}, m, x, p, pt)
    r = spatial_norm(x)
    w = 1 + m.scale/(r + m.scale)
    # H = ½(-pt² + |p|²/w⁴), ∇w = -s x/(r(r+s)²) ⟹ ∂H/∂x = 2|p|² s x/(r(r+s)²w⁵)
    return (2m.scale*dot(p,p)/(r*(r + m.scale)^2*w^5)) * x
end

# Majumdar–Papapetrou binary: g = diag(-1/u², u², u², u²)
function binary_radii(m, x)
    o = SA[0f0, m.offset, 0f0]
    return spatial_norm(x - o), spatial_norm(x + o)
end

function raised_momentum(::Val{:binary}, m, x, p, pt)
    r1, r2 = binary_radii(m, x)
    u = 1 + m.mass/r1 + m.mass/r2
    return -u^2*pt, p/u^2
end

function hamiltonian_gradient(::Val{:binary}, m, x, p, pt)
    r1, r2 = binary_radii(m, x)
    u = 1 + m.mass/r1 + m.mass/r2
    # H = ½(-u²pt² + |p|²/u²), ∇u = -m[(x-o)/r1³ + (x+o)/r2³]
    c = u*pt^2 + dot(p,p)/u^3
    return c*m.mass*((x - SA[0f0,m.offset,0f0])/r1^3 + (x + SA[0f0,m.offset,0f0])/r2^3)
end

# Constant-density star: g = diag(-lapse², δ + (k/f)xxᵀ) with f + k r² = 1
# in both regions, so g^ij = δ^ij - k xⁱxʲ and g^tt = -1/lapse².
function star_factors(m, x)
    r2 = dot(x,x)
    inside = r2 <= m.radius^2
    k = inside ? 2m.mass/m.radius^3 : 2m.mass/(r2*sqrt(r2))
    f = 1 - k*r2
    lapse = inside ? (3sqrt(1 - 2m.mass/m.radius) - sqrt(f))/2 : sqrt(f)
    return k, f, lapse
end

function raised_momentum(::Val{:star}, m, x, p, pt)
    k, f, lapse = star_factors(m, x)
    return -pt/lapse^2, p - k*dot(x,p)*x
end

function hamiltonian_gradient(::Val{:star}, m, x, p, pt)
    r2 = dot(x,x)
    k, f, lapse = star_factors(m, x)
    s = dot(x,p)
    if r2 <= m.radius^2
        # ∇lapse = k x/(2√f); ∂H/∂x = pt²∇lapse/lapse³ - k s p
        return (pt^2*k/(2*sqrt(f)*lapse^3))*x - k*s*p
    end
    # exterior: ∂H/∂x = pt² k x/(2f²) + 3k s² x/(2r²) - k s p
    return (pt^2*k/(2*f^2) + 3*k*s^2/(2*r2))*x - k*s*p
end

# Kerr–Schild family: g = η + h l lᵀ (l covector), so
# g⁻¹p = ηp + h(l·p)l^μ and H = ½[|p|² - pt² - h(l·p)²].
function kerr_schild_factors(::Val{:kerr}, m, x)
    r = kerr_radius((0f0, x[1], x[2], x[3]), m.a)
    D = r^2 + m.a^2
    l = SA[(r*x[1] + m.a*x[2])/D, (r*x[2] - m.a*x[1])/D, x[3]/r]
    return m.re*r^3/(r^4 + (m.a*x[3])^2), l
end

function kerr_schild_factors(::Val{:charged}, m, x)
    r = spatial_norm(x)
    return 2m.mass/r - (m.charge/r)^2, x/r
end

function raised_momentum(kind::Union{Val{:kerr},Val{:charged}}, m, x, p, pt)
    h, l = kerr_schild_factors(kind, m, x)
    c = h*(dot(l,p) - pt)
    return -pt + c, p - c*l
end

function hamiltonian_gradient(::Val{:charged}, m, x, p, pt)
    r = spatial_norm(x)
    h, l = kerr_schild_factors(Val(:charged), m, x)
    lp = dot(l,p) - pt
    # ∇h = 2(Q²/r⁴ - M/r³) x;  ∇(l·p) = p/r - (x·p) x/r³
    gh = (2*(m.charge^2/r^4 - m.mass/r^3)) * x
    gl = p/r - (dot(x,p)/r^3)*x
    return -(lp/2)*(lp*gh + 2*h*gl)
end

function hamiltonian_gradient(::Val{:kerr}, m, x, p, pt)
    a = m.a
    x1, y, z = x[1], x[2], x[3]
    S = dot(x,x) - a^2
    W = sqrt(S^2 + 4*(a*z)^2)
    r = kerr_radius((0f0, x1, y, z), a)
    # ∂r/∂x_i from r⁴ - S r² - a²z² = 0
    dr = SA[r*x1/W, r*y/W, z*(r^2 + a^2)/(r*W)]
    D = r^2 + a^2
    B = r^4 + (a*z)^2
    dB = SA[4*r^3*dr[1], 4*r^3*dr[2], 4*r^3*dr[3] + 2*a^2*z]
    gh = SA[m.re*r^2*(3*dr[1]*B - r*dB[1])/B^2,
            m.re*r^2*(3*dr[2]*B - r*dB[2])/B^2,
            m.re*r^2*(3*dr[3]*B - r*dB[3])/B^2]
    t1 = r*x1 + a*y
    t2 = r*y - a*x1
    D2 = D*D
    dlpx = (p[1]*((x1*dr[1] + r)*D - t1*2*r*dr[1]) + p[2]*((y*dr[1] - a)*D - t2*2*r*dr[1]))/D2 - p[3]*z*dr[1]/r^2
    dlpy = (p[1]*((x1*dr[2] + a)*D - t1*2*r*dr[2]) + p[2]*((y*dr[2] + r)*D - t2*2*r*dr[2]))/D2 - p[3]*z*dr[2]/r^2
    dlpz = (p[1]*(x1*dr[3]*D - t1*2*r*dr[3]) + p[2]*(y*dr[3]*D - t2*2*r*dr[3]))/D2 + p[3]*(r - z*dr[3])/r^2
    h, l = kerr_schild_factors(Val(:kerr), m, x)
    lp = dot(l,p) - pt
    return -(lp/2)*(lp*gh + 2*h*SA[dlpx, dlpy, dlpz])
end

function stationary_rhs(s, m, pt)
    x, p = s[SA[1,2,3]], s[SA[4,5,6]]
    _, velocity = raised_momentum(m.kind, m, x, p, pt)
    force = -hamiltonian_gradient(m.kind, m, x, p, pt)
    return vcat(velocity, force)
end

function stationary_step(s, h, m, pt)
    k1 = stationary_rhs(s, m, pt)
    k2 = stationary_rhs(s + h/2*k1, m, pt)
    k3 = stationary_rhs(s + h/2*k2, m, pt)
    k4 = stationary_rhs(s + h*k3, m, pt)
    return s + (h/6)*(k1 + 2k2 + 2k3 + k4)
end

# Local length scale for step control, and signed capture distance.
function tracking_surface(::Val{:kerr}, m, x)
    r = kerr_radius((0f0, x[1], x[2], x[3]), m.a)
    return r, r - m.cutoff
end
function tracking_surface(::Val{:charged}, m, x)
    r = spatial_norm(x)
    return r, r - m.cutoff
end
function tracking_surface(::Val{:binary}, m, x)
    r = min(binary_radii(m, x)...)
    return r, r - m.cutoff
end
tracking_surface(::Val{:star}, m, x) = (max(spatial_norm(x), m.radius/4), Inf32)
tracking_surface(::Val{:soft}, m, x) = (max(spatial_norm(x), m.scale/8), Inf32)

function stationary_result(s, m, pt, status)
    _, v = raised_momentum(m.kind, m, s[SA[1,2,3]], s[SA[4,5,6]], pt)
    return SA[v[1], v[2], v[3], status]
end

function device_trace(x, momentum, m::NamedTuple, escape, limit)
    pt = momentum[1]
    s = vcat(x, momentum[SA[2,3,4]])
    time = 0f0
    suggested = limit
    for _ in 1:32000
        pos, p = s[SA[1,2,3]], s[SA[4,5,6]]
        scale, _ = tracking_surface(m.kind, m, pos)
        _, v = raised_momentum(m.kind, m, pos, p, pt)
        h = min(suggested, 0.08f0*scale/spatial_norm(v), limit - time)
        time + h > time || break
        full = stationary_step(s, h, m, pt)
        half = stationary_step(s, h/2, m, pt)
        fine = stationary_step(half, h/2, m, pt)
        err = maximum(abs.(fine - full) ./ (1f0 .+ abs.(fine)))
        if !(err <= 2f-6)
            suggested = h/2
            continue
        end
        # Check both accepted half steps, then refine the first crossing.
        for segment in 1:2
            next = segment == 1 ? half : fine
            q = next[SA[1,2,3]]
            _, surface = tracking_surface(m.kind, m, q)
            if surface <= 0 || spatial_norm(q) >= escape
                lo, hi = 0f0, h/2
                hit = next
                for _ in 1:14
                    mid = (lo + hi)/2
                    trial = stationary_step(s, mid, m, pt)
                    qt = trial[SA[1,2,3]]
                    if last(tracking_surface(m.kind, m, qt)) <= 0 || spatial_norm(qt) >= escape
                        hi, hit = mid, trial
                    else
                        lo = mid
                    end
                end
                return stationary_result(hit, m, pt, surface <= 0 ? -1f0 : 1f0)
            end
            s = next
        end
        time += h
        suggested = err < 1f-7 ? 2h : h
    end
    return stationary_result(s, m, pt, 0f0)
end
