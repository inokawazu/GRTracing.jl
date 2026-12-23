# GRTracing

This is a julia package that renders spacetimes.
It ought to work in arbitrary dimensions but I am first focusing on getting the package to
work in spatial dimensions of 3D and 2D.

## Command-line app

With a Julia installation that supports `Pkg.Apps` (Julia 1.12 or newer),
run this from the checkout:

```sh
julia --startup-file=no -e 'using Pkg; Pkg.Apps.develop(path=pwd())'
export PATH="$HOME/.julia/bin:$PATH"
```

You can then run `grtrace` from any directory:

```sh
grtrace flat.png
grtrace lensed.png --background sky.png --metric schwarzschild --rs 1 \
    --position=-20,0,0 --direction=1,0,0 --size 256
grtrace custom.png --metric='-dt^2 + dx^2 + dy^2 + dz^2' --coords=t,x,y,z
grtrace spherical.png --chart spherical --coords=t,r,theta,phi \
    --metric='-dt^2 + dr^2 + r^2*(dtheta^2 + sin(theta)^2*dphi^2)' --position=-20,2,1
grtrace --help
```

The default render is a 64×64 view of an in-memory checkerboard in Minkowski
space. Supply an equirectangular sky texture with `--background`. All
built-in metrics use Cartesian camera coordinates at time zero; `--direction`
is a vector, not a look-at point. Schwarzschild and Kerr renders use a capture
surface just outside the horizon.

Three other named metrics use geometric units (`G=c=1`):

```sh
grtrace charged.png --metric reissner-nordstrom --mass 1 --charge 0.9
grtrace binary.png --metric binary-black-hole --mass 1 --separation 6
grtrace star.png --metric constant-density-star --mass 1 --radius 3
```

`reissner-nordstrom` is a charged, nonrotating black hole. `binary-black-hole`
is the static Majumdar–Papapetrou solution: two extremally charged holes of
equal mass, at `y = ±separation/2`. Each has its own capture region.
`constant-density-star` matches the Schwarzschild interior and exterior at
the specified areal radius. It is transparent, so rays can pass through its center.

For a custom line element, list four coordinate names in chart order.
Prefix a name with `d` for its differential. Coefficients support numbers,
coordinates, `+ - * / ^`, and `sin`, `cos`, `sqrt`, `exp`, `log`. For example,
`2*x*dt*dy` contributes `x` to both `g_ty` and `g_yt`. Quote the expression
to keep the shell from expanding it. Camera position and direction are always
Cartesian, including for spherical input (polar angle then azimuth, in radians).
Custom metrics should be regular along the ray paths and approach flat space
at the sampling sphere; no horizon is inferred from an expression. Spherical
input is undefined on its polar axis and at the origin.

# Example

`render_sky` samples the background when a ray crosses `escape_radius`
outward (default: camera distance from the origin plus 100 coordinate units).
Choose a radius where your metric is sufficiently close to flat, and a
`time_final` long enough to reach it. For a black hole, pass a capture
surface appropriate to its coordinate chart:

```julia
using GRTracing, StaticArrays, LinearAlgebra
metric(x) = GRTracing.schwarzschild_metric_iso_cart(x; rs=1.0)
camera = GRTracing.LagrangianRender(metric, SA[1.,0.,0.], SA[-20.,0.,0.])
surface(x) = norm(x[SA[2,3,4]]) - 1.001  # just outside R=1 in this chart
image = GRTracing.render_sky(camera, 64; escape_radius=100., capture_surface=surface)
```

Captured and incomplete rays both render black. `GRTracing.trace_pixel`
distinguishes `:captured`, `:incomplete`, and `:escaped` for individual pixels.

Here are example renders of a unmoving black hole (Schwarzschild black hole), Unphysical "blob/soft" matter metric, and flat
space (Minkowski).

## Unmoving Black Hole

![Image of a Rendered Schwarzschild Black Hole](examples/schwarzschild_black_hole.png "Render of Schwarzschild Black Hole")

## Soft Blob Spacetime

![Image of a Soft Blob Spacetime](examples/soft_blob.png "Render of a soft blob spacetime.")

## Empty Space

![Image of empty space](examples/flat_space.png "Render of empty space")

# Attributions

Test Image `assets/test_sky_1.png` by <a href="https://www.freepik.com/free-vector/watercolor-galaxy-background_21449238.htm#query=night%20sky%20texture&position=2&from_view=keyword&track=ais_user&uuid=267f8109-e26a-465f-bacf-f60cfdd5144d">Freepik</a>
