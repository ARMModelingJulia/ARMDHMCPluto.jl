# Todo: state of the notebooks

The notebooks follow those of [ARMCmdStanPluto.jl](https://github.com/ARMModelingJulia/ARMCmdStanPluto.jl), whose [docs/Todo.md](https://github.com/ARMModelingJulia/ARMCmdStanPluto.jl/blob/main/docs/Todo.md) lists the differences from the book. A translation is done when its posterior means are within about 0.1 posterior standard deviation of those of Stan.

## Done

- [x] 3: five models. The largest difference between the posterior means is 0.07 standard deviations with Stan, and 0.04 standard errors with least squares (24 December 2026, Julia 1.13.5, DynamicHMC.jl 3.6.2, CmdStan 2.40.0). The runs have no fixed seed, so new runs differ slightly.
- [x] 4: 27 fits of two models. The largest difference is 0.05 standard deviations with Stan, and 0.03 standard errors with least squares (25 December 2026).
- [x] 5: 32 fits, of which 19 are compared with Stan. The largest difference is 0.09 standard deviations with Stan.
- [x] 6: six models. The largest difference with Stan is 0.08 standard deviations.
- [x] 7: four models, 0.04 standard deviations.
- [x] 8: six fits, 0.06 standard deviations. The fake data of section 8.1 are not compared: with five points the posterior has no finite variance.
- [x] 9: 16 fits of one model, 0.10 standard deviations.
- [x] 10: 11 fits of three models, 0.10 standard deviations.
- [x] 12: five models, 0.05 standard deviations.
- [x] 13: six fits of four models, 0.07 standard deviations.
- [x] 14: two models, 0.07 standard deviations.
- [x] 16: ten fits, 0.07 standard deviations. Figure 16.2 shows chains without warmup, because DynamicHMC.jl does not keep the warmup draws by default.

## Still to write

- [ ] 17 to 25.

Chapters 2 and 11 have no Stan models, so there is nothing to translate.
