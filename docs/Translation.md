# From Stan to DynamicHMC.jl

Each model is written out in the notebook, below the Stan program it translates. The names of the data and the parameters are those of the Stan program.

| Stan | Here |
|:--|:--|
| `data` | the fields of a struct |
| `transformed data` | a constructor of the struct |
| `parameters` | a transformation `as((a = asℝ, sigma = asℝ₊))` |
| `real` | `asℝ` |
| `real<lower=0>` | `asℝ₊` |
| `real<lower=a, upper=b>` | `as_interval(a, b)` |
| `ordered[K]` | `OrderedVector(K)` |
| `vector[K]` | `as(Vector, K)` |
| `vector<lower=0>[K]` | `as(Vector, asℝ₊, K)` |
| `matrix[K, J]` | `as(Array, K, J)` |
| `cholesky_factor_corr[2]`, with a uniform prior | the correlation itself: `rho = as_interval(-1, 1)` |
| `y ~ bernoulli_logit(eta)` | `sum(logpdf.(BernoulliLogit.(eta), y))` |
| `normal_lccdf(C \| mu, sigma)` | `sum(logccdf.(Normal.(mu, sigma), C))` |
| `model` | a method of the struct that returns the log density for a NamedTuple `θ` |
| `y ~ normal(mu, sigma)` | `sum(logpdf.(Normal.(mu, sigma), y))` |
| no prior (flat) | no term in the log density |
| `generated quantities` | a function of the parameters, `posterior_df(θ -> (; a = …), fit)`, or columns computed from the draws, `post.y_new = rand.(Normal.(…))` |
| `transformed parameters` | a function that the model and `posterior_df` both use |
| `stan(m, Sample(; delta=0.95); data, init)` | `dhmc_sample(Model(…), t; delta=0.95, init)` |

`dhmc_sample` adds the log Jacobian of the transformation, as Stan does, so the model is written on the scale of the parameters.

By default Stan has 1000 warmup iterations, and DynamicHMC.jl 900, after a search for the initial step size. Both then keep 1000 draws in each of four chains.

## Speed

`dhmc_sample` differentiates the log density with ForwardDiff. For regressions with several predictors, and for multilevel models with a parameter for each group, `ad = :ReverseDiff` is faster, in particular with the broadcast form `sum(logpdf.(Normal.(mu, sigma), y))`. It records the log density once, so it can't be used when the log density has an `if` or a loop that depends on the values of the parameters. `dhmc_sample` checks this at the start of each chain and throws an error if the gradient is wrong. `as(Real, a, b)` of TransformVariables.jl has such an `if`; `as_interval(a, b)` is the same transformation without it.

Indexing a vector that depends on the parameters, `a[m.county]`, is recorded element by element. That is no problem for a thousand observations, but it adds up when a model has thousands of parameters. In the latent-data models of chapter 17, one vector `z` in the order of the data is faster than the two vectors `z_1` and `z_0` of the Stan program.
