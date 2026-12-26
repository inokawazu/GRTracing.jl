# Standalone raylib key checker — a companion to `grfly`.
#
# Usage: julia --project examples/keycheck.jl [seconds]
#
# Opens a window and reports every key press on stdout and on screen, using
# the KEY_* constants of the Raylib.jl wrapper (the raylib binding grfly
# uses), together with raylib's GetCharPressed, which reports the character
# the pressed physical key types on the *current* keyboard layout. This is
# for debugging non-US layouts: raylib keys are layout POSITIONS, not
# characters. On a JIS (Japanese) keyboard the key labelled "@" sits where
# "[" is on a US keyboard, so it reports KEY_LEFT_BRACKET — grfly's "["
# control.
#
# The optional argument quits automatically after that many seconds (for
# smoke tests). Esc or the window close button also quits.

using Raylib
using Raylib.Binding
using Raylib: raycolor

const KEY_NAMES = Dict(Int(k) => string(k) for k in instances(KeyboardKey))

# grfly's layout-sensitive controls (the values are cross-checked against
# raylib.h by the "grfly raylib key constants" test in test/explorer.jl).
const GRFLY_KEYS = (
    (KEY_LEFT_BRACKET,  "[", "render width -32"),
    (KEY_RIGHT_BRACKET, "]", "render width +32"),
    (KEY_MINUS,         "-", "speed ÷ 1.25"),
    (KEY_EQUAL,         "=", "speed × 1.25"),
)

function control_line(k, symbol, action)
    return "$symbol  $(KEY_NAMES[Int(k)]) = $(Int(k))   ·   grfly: $action"
end

const HUD_TEXT = raycolor(235, 235, 235, 255)
const HUD_GRAY = raycolor(150, 150, 160, 255)
const HUD_HIGHLIGHT = raycolor(240, 220, 120, 255)
const HUD_BACKGROUND = raycolor(16, 16, 20, 255)

function main(args)
    seconds = if isempty(args)
        0.0
    else
        s = tryparse(Float64, first(args))
        s isa Real && s >= 0 || throw(ArgumentError("expected a nonnegative number of seconds"))
        s
    end
    controls = [control_line(k, symbol, action) for (k, symbol, action) in GRFLY_KEYS]
    println("raylib key checker — press any key (Esc or the window button quits)")
    println.(controls)
    flush(stdout)
    presses = String[]                       # on-screen log, newest first
    InitWindow(880, 540, "raylib key checker")
    SetTargetFPS(60)
    started = time()
    while !WindowShouldClose()
        # Characters typed this frame, as far as the current layout is concerned.
        chars = Char[]
        code = GetCharPressed()
        while code != 0
            push!(chars, Char(code))
            code = GetCharPressed()
        end
        for k in instances(KeyboardKey)
            IsKeyPressed(k) || continue
            name = KEY_NAMES[Int(k)]
            entry = isempty(chars) ? "$name = $(Int(k))" :
                    "$name = $(Int(k))   (that key types \"$(join(chars))\" on this layout)"
            println(entry)
            pushfirst!(presses, entry)
            length(presses) > 8 && pop!(presses)
        end
        flush(stdout)
        BeginDrawing()
        ClearBackground(HUD_BACKGROUND)
        DrawText("raylib key checker — press any key; Esc or the window button quits", 12, 10, 20, HUD_TEXT)
        DrawText("each press is logged below: raylib KEY_* constant · character it types here", 12, 36, 16, HUD_GRAY)
        DrawText("grfly's layout-sensitive controls:", 12, 62, 20, HUD_GRAY)
        y = 90
        for line in controls
            DrawText(line, 12, y, 20, HUD_TEXT)
            y += 26
        end
        y += 14
        DrawText("last keys pressed:", 12, y, 20, HUD_GRAY)
        y += 28
        for entry in presses
            DrawText(entry, 12, y, 20, HUD_HIGHLIGHT)
            y += 26
        end
        EndDrawing()
        seconds > 0 && time() - started > seconds && break
    end
    CloseWindow()
    return 0
end

main(ARGS)
