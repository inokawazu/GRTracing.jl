"""
    schwarzschild_metric_iso_cart((t,x,y,z); rs, c = 1)
using OrdinaryDiffEq: FiniteDiff
"""
function schwarzschild_metric_iso_cart((t,x,y,z); rs, c = 1)
    # R = (sqrt∘sum)(x->x^2, (x,y,z))
    R = hypot(x,y,z)
    rm = (1 - rs/R)^2
    rp = (1 + rs/R)^2
    return SA[
     -rm/rp*c^2 0 0 0
     0 rp^2 0 0
     0 0 rp^2 0
     0 0 0 rp^2
    ]
end

"""
    soft_lump_metric_iso_cart((t,x,y,z); rs, c = 1)
"""
function soft_lump_metric_iso_cart((t,x,y,z); rs, c = 1)
    R = hypot(x,y,z)
    # rp = 1 + rs/(R + rs)
    rp = (1 + rs/(R+rs))^2
    return SA[
     -c^2 0 0 0
     0 rp^2 0 0
     0 0 rp^2 0
     0 0 0 rp^2
    ]
end

"""
    minkowski_cart((t,x,y,z); c = 1)

Flat spacetime metric 
"""
function minkowski_cart((t,x,y,z); c = 1)
    return SA[
     -c^2 0 0 0
     0 1 0 0
     0 0 1 0
     0 0 0 1
    ]
end

function kerr_radius((_,x,y,z), a)
    d = x^2 + y^2 + z^2 - a^2
    return sqrt((d + sqrt(d^2 + 4*a^2*z^2))/2)
end

"""Reissner–Nordström in ingoing Cartesian Kerr–Schild coordinates (G=c=1)."""
function reissner_nordstrom_cart(position; mass, charge)
    _, x, y, z = position
    r = hypot(x, y, z)
    l = SA[1, x/r, y/r, z/r]
    return minkowski_cart(position) + (2mass/r - (charge/r)^2) * l * l'
end

"""Equal-mass Majumdar–Papapetrou black holes on the y axis; mass is per hole."""
function binary_distances((_, x, y, z), separation)
    return hypot(x, y - separation/2, z), hypot(x, y + separation/2, z)
end

function majumdar_papapetrou_cart(position; mass, separation)
    r1, r2 = binary_distances(position, separation)
    u = 1 + mass/r1 + mass/r2
    return SA[-1/u^2 0 0 0; 0 u^2 0 0; 0 0 u^2 0; 0 0 0 u^2]
end

"""Transparent uniform-density star, matched to Schwarzschild at the areal radius."""
function constant_density_star_cart((_, x, y, z); mass, radius)
    spatial = SA[x,y,z]
    r2 = dot(spatial, spatial)
    # k = 2m(r)/r³ has a regular constant value throughout the interior.
    inside = r2 <= radius^2
    k = inside ? 2mass/radius^3 : 2mass/(r2*sqrt(r2))
    f = 1 - k*r2
    lapse = inside ? (3sqrt(1 - 2mass/radius) - sqrt(f))/2 : sqrt(f)
    spatial_metric = SA[1 0 0; 0 1 0; 0 0 1] + (k/f) * spatial * spatial'
    return SA[-lapse^2 0 0 0;
              0 spatial_metric[1,1] spatial_metric[1,2] spatial_metric[1,3];
              0 spatial_metric[2,1] spatial_metric[2,2] spatial_metric[2,3];
              0 spatial_metric[3,1] spatial_metric[3,2] spatial_metric[3,3]]
end

"""
https://physics.stackexchange.com/a/568769

`re` is the equatorial static-limit radius (twice the geometric mass).
For a black hole, `abs(a) ≤ re/2`.
"""
function kerr_metric_pseudo_cart((t,x,y,z); re, a, c = 1)
    m = re / 2
    r = kerr_radius((t,x,y,z), a)
    rot_fact = 2m*r^3/(r^4 + a^2*z^2)
    rot_vec = SA[
                 c
                 (r*x + a*y)/(a^2+r^2)
                 (r*y - a*x)/(a^2+r^2)
                 z/r
                ]
    flat_part = SA[
                   -c^2 0 0 0
                   0 1 0 0
                   0 0 1 0
                   0 0 0 1
                  ]
    return flat_part + rot_fact * rot_vec * rot_vec'
end
