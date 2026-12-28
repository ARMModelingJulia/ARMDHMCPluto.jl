# ARMDHMCPluto.jl

![Lifecycle](https://img.shields.io/badge/lifecycle-active-green.svg)
[![Notebooks](https://github.com/ARMModelingJulia/ARMDHMCPluto.jl/actions/workflows/Notebooks.yml/badge.svg)](https://github.com/ARMModelingJulia/ARMDHMCPluto.jl/actions/workflows/Notebooks.yml)

## Purpose

This project contains Pluto notebooks with Julia versions of the examples in ["Data Analysis Using Regression and Multilevel/Hierarchical Models" (`ARM`)](http://www.stat.columbia.edu/~gelman/arm/) by Andrew Gelman and Jennifer Hill. The notebooks are intended to be used in conjunction with the book and follow its R scripts chapter by chapter.

The models are fitted with [DynamicHMC.jl](https://github.com/tpapp/DynamicHMC.jl). They are translations of the Stan models in [ARMCmdStanPluto.jl](https://github.com/ARMModelingJulia/ARMCmdStanPluto.jl), and each notebook shows the Stan program above its translation. Support functions and datasets come from [ARMModeling.jl](https://github.com/ARMModelingJulia/ARMModeling.jl), which is loaded by [ARMDHMCPlutoSupport.jl](https://github.com/ARMModelingJulia/ARMDHMCPlutoSupport.jl). Plots use (Cairo)Makie.jl; least squares fits use GLM.jl.

Every chapter with Stan models in ARMCmdStanPluto.jl has a notebook here. [`docs/Todo.md`](docs/Todo.md) has the state of the notebooks, and [`docs/Translation.md`](docs/Translation.md) shows how a Stan program is translated.

## Usage

The notebooks need Julia 1.11 or later. They don't need Stan.

1. ARMModeling.jl is registered, so step 2 installs it. Until ARMDHMCPlutoSupport.jl is registered, it has to be next to this project in `~/.julia/dev`, without `.jl` in the folder names; `[sources]` in `Project.toml` points to it:

```
~/.julia/dev/ARMDHMCPlutoSupport
~/.julia/dev/ARMDHMCPluto
```

2. Install the dependencies:

```
$ cd ~/.julia/dev/ARMDHMCPluto
$ julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

3. Start a Pluto notebook server from an environment that includes `Pluto`:

```
$ cd notebooks
$ julia

julia> using Pluto
julia> Pluto.run()
```

4. A Pluto page opens in your browser. Select a notebook in the `open a file` entry box, e.g. type `./ARM/`.

The notebooks start with `Pkg.activate(expanduser("~/.julia/dev/ARMDHMCPluto"))`, so they run inside this project's environment instead of Pluto's built-in package manager.

The notebook files are saved in the format of Pluto 1.1.2. Another version changes the version line, and possibly the places of cells, when it opens a notebook: see [Notebook file format](https://armmodelingjulia.github.io/ARMModeling.jl/dev/notebook_format/).

## Comparing with Stan

The last section of a notebook runs the Stan programs and compares the posteriors and the elapsed times. It is off by default. To switch it on, set `compare_stan = true` in the notebook, or start Julia with the environment variable `ARM_STAN=true`. It needs:

* CmdStan.jl in your default environment (`julia -e 'using Pkg; Pkg.add("CmdStan")'`), because it is not a dependency of this project;
* a CmdStan installation (≥ 2.40), with `ENV["CMDSTAN"]` set to its folder.

## Testing

`test/runtests.jl` runs every notebook top to bottom, each in its own Julia process, and checks that every cell runs. It does not check the results.

```
$ julia --project=. test/runtests.jl
$ ARM_NOTEBOOKS="ARM/03" julia --project=. test/runtests.jl
$ ARM_STAN=true julia --project=. test/runtests.jl
```

`ARM_NOTEBOOKS` selects notebooks, `ARM_NTASKS` sets how many run at once (default 4) and `ARM_TIMEOUT` the seconds allowed per notebook (default 3600). The last line includes the comparison with Stan.

## License

The code in this project is released under the [MIT License](LICENSE.md). The datasets come with ARMModeling.jl and remain under the terms of their original sources.

## Acknowledgements

Of course, without the book by Andrew Gelman and Jennifer Hill, this project would not have been possible. DynamicHMC.jl is by Tamás K. Papp.
