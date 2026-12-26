# GRTracing

This is a julia package that renders spacetimes.
It ought to work in arbitrary dimensions but I am first focusing on getting the package to
work in spatial dimensions of 3D and 2D.

## Command-line app

`grtrace` is packaged as a [Julia app](https://pkgdocs.julialang.org/dev/apps/):
the `@main` entry point lives in `src/GRTracing.jl` and the executable is
declared in the `[apps]` section of `Project.toml`. Installing an app needs a
Julia whose Pkg supports `Pkg.Apps` (Julia 1.12 or newer).


To install the packages you can run

```sh
julia --startup-file=no -e 'using Pkg; Pkg.Apps.add(url="https://github.com/inokawazu/GRTracing.jl")'
```

The executable lands in `~/.julia/bin`; add it to `PATH`:

```sh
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

App lifecycle follows the Pkg apps API: `Pkg.Apps.status()` lists installed
apps and their Julia, `Pkg.Apps.update()` refreshes them, and
`Pkg.Apps.rm("grtrace")` uninstalls. The app runs with the Julia that
installed it; point all apps at a different Julia with `JULIA_APPS_JULIA_CMD`.
The launcher starts Julia with the app's default flags
(`--threads=auto --optimize=2`); pass extra Julia flags before a `--`
separator, app arguments after it:

```sh
grtrace --threads=2 --check-bounds=yes -- flat.png --size 128
```

To try the CLI without installing, run the entry point directly:

```sh
julia --project=. -m GRTracing flat.png
```

`grtrace` exits with status 0 on success and 1 on a usage or render error.

## Flying through spacetime

The package also provides `grfly`, an interactive explorer built on raylib
through the registered Raylib.jl wrapper (whose compat pins the raylib
binary to 4.0 and oneAPI to 2.9). The same
installation step installs both executables:

```sh
grfly                              # drift through flat space
grfly --metric schwarzschild --rs 1
grfly --metric kerr --re 2 --a 0.5
grfly --metric binary-black-hole --separation 6
grfly --metric constant-density-star --radius 3
grfly --backend cpu --size 48      # machines without an Intel GPU
```

Look with the mouse or the arrow keys, move with W/A/S/D, move
vertically with Space and Left-Shift, and change speed with the mouse
wheel or `-`/`=`. `[` and `]` change the render resolution. Raylib key
codes are layout positions, not characters: on a JIS (Japanese) keyboard
the `[` and `]` controls are the keys labelled `@` and `[`. To identify
what a physical key reports on any layout, run
`julia --project examples/keycheck.jl`. Esc releases
the mouse; Esc again or the window button quits.

The default sky is a colored navigation grid — hue encodes longitude and
brightness stripes encode latitude — so the black shadow of a hole and
the lensing swirl around it stand out. Pass `--background image.png`
for an equirectangular sky texture instead. The view is ray-traced through the same GPU kernels as
`grtrace --backend gpu` every frame (the CPU backend uses the Float32
Hamiltonian tracer on all threads and runs at a lower default resolution).
Hovering is blocked where a stationary observer cannot exist — inside
horizons and ergospheres — and fast moves are substepped so they cannot
jump across one. Motion between frames is treated in coordinate space, so
this is a sightseeing toy, not an orbit integrator.

The default render is a 64×64 view of an in-memory checkerboard in Minkowski
space. Supply an equirectangular sky texture with `--background`. All
built-in metrics use Cartesian camera coordinates at time zero; `--direction`
is a vector, not a look-at point. Schwarzschild and Kerr renders use a capture
surface just outside the horizon.

### Intel GPU rendering

```sh
grtrace shadow.png --backend gpu --metric schwarzschild --rs 1 --size 512
```

`--backend gpu` uses oneAPI (Intel Level Zero) for every named metric:
`minkowski` and `schwarzschild` use a dedicated optical-metric kernel,
while `kerr`, `soft-lump`, `reissner-nordstrom`, `binary-black-hole`, and
`constant-density-star` evolve the canonical Hamiltonian flow with analytic
metric gradients. It traces one ray per GPU work item in single precision;
camera setup, sky sampling, and PNG I/O stay on the CPU. Custom line elements
require `--backend cpu`, the default. An explicit GPU request
reports an error if the device is unavailable. The first GPU render
also includes Julia and device-kernel compilation. Rays winding chaotically
near a photon orbit may land on a different sky texel than the CPU result.
To run the CPU-reference comparisons on an actual device, use
`GRTRACING_TEST_GPU=1 julia --project=. test/runtests.jl`.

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
