using Test

# Smoke test: every Pluto notebook in `notebooks/` that activates this project
# must run top to bottom
# without an error.
#
# Each notebook runs in its own Julia process, with this project active,
# and is loaded with `REPL.softscope`, the scoping Pluto uses for cells.
# The test checks that the cells execute; it does not check plots or
# interactive (`@bind`) behaviour.
#
# Environment variables:
#   ARM_NOTEBOOKS  only run notebooks whose path contains this text; several texts can be
#                  given, separated by commas (e.g. "ARM/03,ARM/12"); it is an error
#                  if no notebook matches
#   ARM_NTASKS     number of notebooks run at once (default 4)
#   ARM_TIMEOUT    seconds allowed per notebook (default 3600)

const PROJECT_DIR = dirname(@__DIR__)
const NOTEBOOK_DIR = joinpath(PROJECT_DIR, "notebooks")
# Kept after the run: the paths of failed logs are printed, and the workflow uploads them
const LOG_DIR = mktempdir(; cleanup = false)

const FILTERS = filter(!isempty, strip.(split(get(ENV, "ARM_NOTEBOOKS", ""), ",")))
const NTASKS = parse(Int, get(ENV, "ARM_NTASKS", "4"))
const TIMEOUT = parse(Int, get(ENV, "ARM_TIMEOUT", "3600"))

function find_notebooks(dir)
    files = String[]
    for (root, _, names) in walkdir(dir), name in names
        endswith(name, ".jl") || continue
        path = joinpath(root, name)
        text = read(path, String)
        occursin("### A Pluto.jl notebook ###", text) || continue
        # Skip notebooks that do not activate this project
        occursin("dev/ARMDHMCPluto\"", text) || continue
        rel = relpath(path, dir)
        (isempty(FILTERS) || any(f -> occursin(f, rel), FILTERS)) && push!(files, path)
    end
    return sort(files)
end

function run_notebook(path)
    logfile = joinpath(LOG_DIR, replace(relpath(path, NOTEBOOK_DIR), r"[/ :]" => "_") * ".log")
    script = "ENV[\"GKSwstype\"] = \"nul\"; using REPL; include(REPL.softscope, ARGS[1])"
    cmd = `$(Base.julia_cmd()) --project=$PROJECT_DIR -e $script $path`
    start = time()
    proc = open(pipeline(ignorestatus(cmd); stdout = logfile, stderr = logfile, append = false))
    timed_out = false
    while process_running(proc)
        if time() - start > TIMEOUT
            kill(proc)
            timed_out = true
            break
        end
        sleep(1)
    end
    wait(proc)
    ok = !timed_out && success(proc)
    return (; path, ok, timed_out, seconds = round(Int, time() - start), logfile)
end

notebooks = find_notebooks(NOTEBOOK_DIR)
isempty(notebooks) &&
    error("No notebooks to run: ARM_NOTEBOOKS = \"$(get(ENV, "ARM_NOTEBOOKS", ""))\" matches nothing in $NOTEBOOK_DIR.")
println("Running $(length(notebooks)) notebooks, $NTASKS at a time (logs in $LOG_DIR).")

results = asyncmap(run_notebook, notebooks; ntasks = NTASKS)

@testset "Notebooks" begin
    for r in results
        name = relpath(r.path, NOTEBOOK_DIR)
        status = r.ok ? "ok" : r.timed_out ? "TIMED OUT" : "FAILED"
        println(rpad(status, 10), lpad("$(r.seconds)s", 6), "  ", name)
        if !r.ok
            println("  log: ", r.logfile)
            lines = readlines(r.logfile)
            i = findfirst(l -> occursin("ERROR", l), lines)
            i === nothing || foreach(l -> println("    ", l), lines[i:min(end, i + 8)])
        end
        @testset "$name" begin
            @test r.ok
        end
    end
end
