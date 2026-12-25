# From Stan to DynamicHMC.jl

Each model is written out in the notebook, below the Stan program it translates. The names of the data and the parameters are those of the Stan program.

| Stan | Here |
|:--|:--|
| `data` | the fields of a struct |
| `transformed data` | a constructor of the struct |
| `parameters` | a transformation `as((a = asℝ, sigma = asℝ₊))` |
| `real` | `asℝ` |
| `real<lower=0>` | `asℝ₊` |
| `vector[K]` | `as(Vector, K)` |
| `model` | a method of the struct that returns the log density for a NamedTuple `θ` |
| `y ~ normal(mu, sigma)` | `sum(logpdf.(Normal.(mu, sigma), y))` |
| no prior (flat) | no term in the log density |
| `generated quantities` | a function of the parameters, `posterior_df(θ -> (; a = …), fit)`, or columns computed from the draws, `post.y_new = rand.(Normal.(…))` |
| `stan(m, Sample(); data)` | `dhmc_sample(Model(…), t)` |

`dhmc_sample` adds the log Jacobian of the transformation, as Stan does, so the model is written on the scale of the parameters.

By default Stan has 1000 warmup iterations, and DynamicHMC.jl 900, after a search for the initial step size. Both then keep 1000 draws in each of four chains.

## Speed

`dhmc_sample` differentiates the log density with ForwardDiff. For regressions with many observations and several predictors, `ad = :ReverseDiff` is faster, in particular with the broadcast form `sum(logpdf.(Normal.(mu, sigma), y))`. It records the log density once, so it can't be used when the log density has an `if` or a loop that depends on the values of the parameters.
