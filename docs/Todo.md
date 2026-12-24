# Todo: state of the notebooks

The notebooks follow those of [ARMCmdStanPluto.jl](https://github.com/ARMModelingJulia/ARMCmdStanPluto.jl), whose [docs/Todo.md](https://github.com/ARMModelingJulia/ARMCmdStanPluto.jl/blob/main/docs/Todo.md) lists the differences from the book. A translation is done when its posterior means are within about 0.1 posterior standard deviation of those of Stan.

## Done

- [x] 3: five models. The largest difference between the posterior means is 0.07 standard deviations with Stan, and 0.04 standard errors with least squares (24 December 2026, Julia 1.13.5, DynamicHMC.jl 3.6.2, CmdStan 2.40.0). The runs have no fixed seed, so new runs differ slightly.

## Still to write

- [ ] 4 to 10, 12 to 14 and 16 to 25.

Chapters 2 and 11 have no Stan models, so there is nothing to translate.
