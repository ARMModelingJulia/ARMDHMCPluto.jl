### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 44f6b610-89c3-5550-90b2-ac073fc25068
using Pkg

# ╔═╡ 385739ab-8372-5a02-8e85-bd6a037ad8ad
Pkg.activate(expanduser("~/.julia/dev/ARMDHMCPluto"))

# ╔═╡ 58641c63-9548-57b6-bc3f-11e43fdadcb6
begin
    # Specific to this notebook
    using GLM
    using LinearAlgebra
    using Random
    using Statistics

    # Graphics related
    using CairoMakie

    # Include basic packages
    using ARMModeling, DynamicHMC, TransformVariables
end

# ╔═╡ c9449be3-23f5-580e-b90d-d98307965a9e
md"## 08-Simulation for checking statistical procedures and model fits."

# ╔═╡ e6ec0e64-8cde-5c48-a5d4-b21d7f811432
md" ###### Widen the cells."

# ╔═╡ ecb6fd03-471a-5683-a5e6-f97f6bae4704
html"""
<style>
    main {
        margin: 0 auto;
        max-width: 2000px;
        padding-left: max(160px, 10%);
        padding-right: max(160px, 15%);
    }
</style>
"""

# ╔═╡ e054719a-9381-572e-9b46-92b8c5bf26bf
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ 2be54084-a29f-556f-a80b-70cdbcfd98ba
md"""
This is the DynamicHMC version of the chapter 8 notebook in ARMCmdStanPluto.jl. Below each Stan program is its translation: a struct with the data, a method that returns the log density, and a transformation with the constraints of the parameters.

The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation.
"""

# ╔═╡ f58d622d-72ec-5669-aeb3-7a97d1c96e53
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ e67cf9cc-543d-5f0e-a3ed-fd35e0cf5157
if compare_stan
	using CmdStan
end

# ╔═╡ e9750393-8e5f-5bd7-b28f-81b587bbbf13
md"""
This notebook follows the R scripts `8.1_Fake-data simulation.R` to `8.4_Predictive simulation to check fit of time series models.R`.

Where the scripts use `sim` to draw the coefficients of a fitted regression, the draws here come from DynamicHMC. The models have flat priors, so the results should be close to those of `sim`.
"""

# ╔═╡ 89cd913f-8e2d-51ee-a806-2f0d4235c934
md"### 8.1 Fake-data simulation."

# ╔═╡ 21105e0b-9ba4-582d-aed2-bcdb57bfe3e1
md"Choose the parameters, simulate data, fit the model, and check whether the intervals contain the slope that was chosen. The posterior distribution comes from this model, which is used for all linear regressions in the notebook. The predictors enter as the matrix `X`, and `Q` and `R_inv` are its QR decomposition. That only makes the sampling faster: `a` and `b` are the intercept and the coefficients of the original predictors. There are no explicit priors, so all parameters have flat priors."

# ╔═╡ 1c7869f4-573f-5c91-a253-9bb0aa7bbf8b
linreg_stan = "
data {
	int<lower=1> N;
	int<lower=1> K;       // number of predictors, without the intercept
	matrix[N, K] X;
	vector[N] y;
}
transformed data {
	row_vector[K] x_mean;
	matrix[N, K] Q;
	matrix[K, K] R_inv;
	for (k in 1:K) x_mean[k] = mean(X[, k]);
	{
		matrix[N, K] X_c = X - rep_matrix(x_mean, N);
		Q = qr_thin_Q(X_c) * sqrt(N - 1.0);
		R_inv = inverse(qr_thin_R(X_c) / sqrt(N - 1.0));
	}
}
parameters {
	real a_c;             // intercept at the means of the predictors
	vector[K] theta;      // coefficients of Q
	real<lower=0> sigma;
}
model {
	y ~ normal_id_glm(Q, a_c, theta, sigma);
}
generated quantities {
	vector[K] b = R_inv * theta;
	real a = a_c - x_mean * b;
}";

# ╔═╡ a4fe892b-3093-5f18-9999-28a46cc6687b
begin
	struct LinReg
		y::Vector{Float64}
		Q::Matrix{Float64}
		R_inv::Matrix{Float64}
		x_mean::Vector{Float64}
	end

	# The `transformed data` block
	function LinReg(y, X::AbstractMatrix)
		x_mean = vec(mean(X; dims=1))
		F = qr(X .- x_mean')
		s = sqrt(size(X, 1) - 1)
		LinReg(y, Matrix(F.Q) .* s, inv(F.R ./ s), x_mean)
	end

	function (m::LinReg)(θ)
		(; a_c, theta, sigma) = θ
		sum(logpdf.(Normal.(a_c .+ m.Q * theta, sigma), m.y))
	end
end

# ╔═╡ 553cc5dd-c34a-5714-9b9c-540aff3aad4c
t_linreg(K) = as((a_c=asℝ, theta=as(Vector, K), sigma=asℝ₊))

# ╔═╡ d633a525-6752-550a-92af-72a4690b6f07
# Sample the model of a least squares fit, with the same predictors and outcome.
# ReverseDiff is faster than the default ForwardDiff for this model.
function fit_linreg(m)
	X = modelmatrix(m)[:, 2:end]
	dhmc_sample(LinReg(response(m), X), t_linreg(size(X, 2)); ad=:ReverseDiff)
end

# ╔═╡ d354b450-55a9-5d4a-8cc5-080a5bfdbc27
# The draws with `b` and `a`, the generated quantities of the Stan program
function linreg_df(m, fit)
	(; R_inv, x_mean) = LinReg(response(m), modelmatrix(m)[:, 2:end])
	posterior_df(fit) do θ
		b = R_inv * θ.theta
		(; b, a=θ.a_c - dot(x_mean, b))
	end
end

# ╔═╡ f488248e-3296-5ea8-9322-f4814b053797
fake_true = (a=1.4, b=2.3, sigma=0.9)

# ╔═╡ 34d749ff-bcf5-551e-bb67-b08dcc50f55c
begin
	Random.seed!(81)
	fake = DataFrame(x=1.0:5.0)
	fake.y = fake_true.a .+ fake_true.b .* fake.x .+ rand(Normal(0, fake_true.sigma), 5)
	fake
end

# ╔═╡ 5ea2cc61-44c3-512b-8036-e1afe1b9ffe5
fake_lm = lm(@formula(y ~ x), fake)

# ╔═╡ 5da33c01-5d62-575f-ba07-123abfd21d67
begin
	fit_fake = fit_linreg(fake_lm)
	post_fake = linreg_df(fake_lm, fit_fake)
	compare_estimates(fake_lm, post_fake; label="dhmc")
end

# ╔═╡ efaaec44-98fe-5016-a715-1e68491f780d
md"The posterior standard deviation is much larger than the standard error. With a flat prior on `sigma`, the posterior distribution of the slope is a t distribution with `n - 3 = 2` degrees of freedom, one less than that of the t interval of least squares. Such a distribution has very wide tails. With only five data points that matters; with more data the difference disappears. The exact quantiles, and those of the DynamicHMC draws (in such wide tails the outer ones differ from run to run):"

# ╔═╡ 451d59c6-e83b-5358-97a3-50560efbe213
let
	n = nrow(fake)
	scale = stderror(fake_lm)[2] * sqrt((n - 2) / (n - 3))
	p = [0.025, 0.16, 0.5, 0.84, 0.975]
	DataFrame(probability=p, exact=round.(coef(fake_lm)[2] .+ scale .* quantile.(TDist(n - 3), p); digits=2),
		dhmc=round.(quantile(post_fake[!, "b.1"], p); digits=2))
end

# ╔═╡ 999cc837-c4e1-55c2-9623-ee09ff935fd4
md"Do the posterior intervals contain the true slope?"

# ╔═╡ 30590044-a88f-5e92-9876-d10abf72b03e
let
	b = post_fake[!, "b.1"]
	inside(p) = quantile(b, (1 - p) / 2) < fake_true.b < quantile(b, (1 + p) / 2)
	(interval_68=inside(0.68), interval_95=inside(0.95))
end

# ╔═╡ 616ae42f-5aeb-5f9f-b328-af9f141a711e
md" ##### Coverage in 1000 simulated datasets. Intervals of 1 and 2 standard errors contain the true slope too seldom; t intervals have the right coverage. The posterior intervals with flat priors are wider, so they contain it more often. They are computed with the exact t distribution, because running the sampler 1000 times takes long."

# ╔═╡ d629f672-9a81-5d12-8870-217e8ebce6e8
let
	Random.seed!(82)
	x = fake.x
	n = length(x)
	t68, t95 = quantile.(TDist(n - 2), (0.84, 0.975))
	post68, post95 = sqrt((n - 2) / (n - 3)) .* quantile.(TDist(n - 3), (0.84, 0.975))
	distance = map(1:1000) do s
		y = fake_true.a .+ fake_true.b .* x .+ rand(Normal(0, fake_true.sigma), n)
		m = lm([ones(n) x], y)
		abs(fake_true.b - coef(m)[2]) / stderror(m)[2]     # in standard errors
	end
	DataFrame(interval=["68%", "95%"], normal=[mean(distance .< 1), mean(distance .< 2)],
		t=[mean(distance .< t68), mean(distance .< t95)], posterior=[mean(distance .< post68), mean(distance .< post95)])
end

# ╔═╡ 70f18592-629b-50cd-996b-2bfdbcbd0e08
md"### 8.2 Example: using fake-data simulation to understand residual plots."

# ╔═╡ 08b5a8b6-058e-5c62-8644-bf58fd74bab9
md"Final exam scores given the midterm scores of 52 students."

# ╔═╡ f343bfee-f3d9-5b72-8ea9-0d6b8c395b97
grades = CSV.read(arm_datadir("simulation", "grades.csv"), DataFrame)

# ╔═╡ 3b2fae7f-8a23-5d0b-a80d-32a5f75bb3b7
grades_lm = lm(@formula(final ~ midterm), grades)

# ╔═╡ 39762b7b-4540-5fdf-bac8-bfeeb67627c8
begin
	fit_grades = fit_linreg(grades_lm)
	post_grades = linreg_df(grades_lm, fit_grades)
	compare_estimates(grades_lm, post_grades; label="dhmc")
end

# ╔═╡ 8fbfc72c-7ef3-5463-86d8-79aebbf82e7a
# Residuals against predicted and against observed values
function residual_plots(m, y; title="")
	f = Figure(; size=default_figure_resolution)
	for (i, (label, x)) in enumerate(["predicted" => predict(m), "observed" => y])
		ax = Axis(f[1, i]; title="$(title)Residuals vs. $label values", xlabel="$label value", ylabel="residual")
		hlines!(ax, 0; color=:gray)
		scatter!(ax, x, residuals(m); color=:black, markersize=7)
	end
	f
end

# ╔═╡ 5433d997-0629-5bc5-91c1-29e127b55fba
md" ###### Figure 8.1. Residuals against the predicted and the observed scores. The right plot shows a strong pattern. Is something wrong with the model?"

# ╔═╡ 46e2f50b-aa60-5b7e-955b-6e68dc18977e
residual_plots(grades_lm, grades.final)

# ╔═╡ 8146b2e6-4393-582e-9df3-d37231cfcece
md" ###### Figure 8.2. The same plots for fake data, simulated from the model with `a = 65`, `b = 0.7` and `σ = 15`. The pattern in the right plot is there too, although the model is true: residuals should be plotted against the predicted values."

# ╔═╡ 300563d6-ce2f-594c-aff0-0ca7d856f178
let
	Random.seed!(83)
	fake_grades = DataFrame(midterm=grades.midterm)
	fake_grades.final = 65 .+ 0.7 .* grades.midterm .+ rand(Normal(0, 15), nrow(grades))
	residual_plots(lm(@formula(final ~ midterm), fake_grades), fake_grades.final; title="Fake data: ")
end

# ╔═╡ b356102c-6c03-5063-a59a-0c51b1a18543
md"### 8.3 Simulating from the fitted model and comparing to actual data."

# ╔═╡ f6404d0e-853d-5b07-b70d-96eb92d52ece
md" ##### Newcomb's measurements of the speed of light. The model is a normal distribution without predictors, and `y_rep` is a replicated dataset."

# ╔═╡ e853c81d-1c0d-560b-8504-3dc9589b5bd2
light = CSV.read(arm_datadir("lightspeed", "lightspeed.csv"), DataFrame)

# ╔═╡ 1e7e243b-9d9e-570e-ac2e-6c08fe6144e0
light_stan = "
data {
	int<lower=1> N;
	vector[N] y;
}
parameters {
	real mu;
	real<lower=0> sigma;
}
model {
	y ~ normal(mu, sigma);
}
generated quantities {
	array[N] real y_rep = normal_rng(rep_vector(mu, N), sigma);
}";

# ╔═╡ adac1100-6015-5ffe-b9fd-f33944816072
begin
	struct Light
		y::Vector{Float64}
	end

	(m::Light)(θ) = sum(logpdf.(Normal(θ.mu, θ.sigma), m.y))
end

# ╔═╡ 5ac26b5d-d296-57a5-8858-6c84104eabe5
t_light = as((mu=asℝ, sigma=asℝ₊))

# ╔═╡ f0078cc0-2981-5d36-87a4-52c244c821f7
light_lm = lm(@formula(y ~ 1), light)

# ╔═╡ 6a00f7fe-4c47-5a3e-ace9-6d78a83ba034
begin
	fit_light = dhmc_sample(Light(light.y), t_light)
	# The `generated quantities` block: a replicated dataset for each draw
	post_light = posterior_df(θ -> (; y_rep=rand(Normal(θ.mu, θ.sigma), nrow(light))), fit_light)
	compare_estimates(light_lm, post_light, [:mu]; label="dhmc")
end

# ╔═╡ ce320075-526d-5e7b-ab51-62f71b80393f
light_rep = Matrix(post_light[:, filter(startswith("y_rep."), names(post_light))]);   # one replicated dataset per row

# ╔═╡ 90e9da53-931b-5ed2-b4ea-1230194dc9a9
md" ###### Figure 8.4. Twenty replicated datasets. The data range from -44 to 40."

# ╔═╡ 02ca79d7-906f-5ecc-8595-1ea1b303a246
let
	f = Figure(; size=(1000, 900))
	for s in 1:20
		ax = Axis(f[fldmod1(s, 4)...]; title="Replication #$s", limits=((-46, 70), nothing))
		hideydecorations!(ax)
		hist!(ax, light_rep[200s, :]; bins=-45:5:70, color=:lightgray, strokewidth=1)
	end
	f
end

# ╔═╡ 8d829219-a534-5ace-8165-d5be5e4810c9
md" ###### Figure 8.5. The smallest measurement, -44, is far below the smallest value in any replicated dataset: the normal model does not describe the outliers."

# ╔═╡ f12bbc3a-0146-56fd-afab-77ee8ad2c17e
let
	smallest = vec(minimum(light_rep; dims=2))
	f = Figure(; size=(800, 400))
	ax = Axis(f[1, 1]; title="Observed T(y) and distribution of T(y_rep)", xlabel="Smallest value")
	hideydecorations!(ax)
	hist!(ax, smallest; bins=30, color=:lightgray, strokewidth=1)
	vlines!(ax, minimum(light.y); color=:darkred, linewidth=3)
	f
end

# ╔═╡ c55760aa-9788-5d13-903a-c7cc477252f5
md" ##### Zeros in the roach data. The Poisson regression is that of section 6.2."

# ╔═╡ d7e619e4-37af-55c8-ae78-aa4d119c61ed
begin
	roaches = CSV.read(arm_datadir("roaches", "roachdata.csv"), DataFrame)
	roaches.roach100 = roaches.roach1 ./ 100
	roaches.log_exposure = log.(roaches.exposure2)
	roaches
end

# ╔═╡ fa711f87-0d9f-5619-abac-f186f1cdbcd5
pois_lm = glm(@formula(y ~ roach100 + treatment + senior), roaches, Poisson(), LogLink(); offset=roaches.log_exposure)

# ╔═╡ ae268e12-3ff4-5289-8055-cced6829ecc2
pois_stan = "
data {
	int<lower=1> N;
	int<lower=1> K;       // number of predictors, without the intercept
	matrix[N, K] X;
	vector[N] log_exposure;
	array[N] int<lower=0> y;
}
transformed data {
	row_vector[K] x_mean;
	matrix[N, K] Q;
	matrix[K, K] R_inv;
	for (k in 1:K) x_mean[k] = mean(X[, k]);
	{
		matrix[N, K] X_c = X - rep_matrix(x_mean, N);
		Q = qr_thin_Q(X_c) * sqrt(N - 1.0);
		R_inv = inverse(qr_thin_R(X_c) / sqrt(N - 1.0));
	}
}
parameters {
	real a_c;             // intercept at the means of the predictors
	vector[K] theta;      // coefficients of Q
}
model {
	y ~ poisson_log_glm(Q, log_exposure + a_c, theta);
}
generated quantities {
	vector[K] b = R_inv * theta;
	real a = a_c - x_mean * b;
}";

# ╔═╡ fa31736e-5c0d-5421-8bb1-78c857ecd266
begin
	struct PoissonReg
		y::Vector{Int}
		log_exposure::Vector{Float64}
		Q::Matrix{Float64}
		R_inv::Matrix{Float64}
		x_mean::Vector{Float64}
	end

	# The `transformed data` block
	function PoissonReg(y, X::AbstractMatrix, log_exposure)
		x_mean = vec(mean(X; dims=1))
		F = qr(X .- x_mean')
		s = sqrt(size(X, 1) - 1)
		PoissonReg(y, log_exposure, Matrix(F.Q) .* s, inv(F.R ./ s), x_mean)
	end

	# `poisson_log_lpmf` takes the logarithm of the mean, as Stan's `poisson_log`
	(m::PoissonReg)(θ) = sum(poisson_log_lpmf.(m.y, m.log_exposure .+ θ.a_c .+ m.Q * θ.theta))
end

# ╔═╡ c4bbe419-02ed-5861-bc5b-71265f0ffe27
t_pois(K) = as((a_c=asℝ, theta=as(Vector, K)))

# ╔═╡ eec0074f-855a-5756-8c25-55847a4c142a
# The draws of a fit of `model`, with `b` and `a`, the generated quantities of the Stan programs
function regression_df(model, fit)
	posterior_df(fit) do θ
		b = model.R_inv * θ.theta
		(; b, a=θ.a_c - dot(model.x_mean, b))
	end
end

# ╔═╡ 517ceca9-1452-5f53-bf0a-41798e4bec4e
roach_X = modelmatrix(pois_lm)[:, 2:end];

# ╔═╡ 04ca3fb3-ec65-581a-9bfd-77c20c3209d7
begin
	pois = PoissonReg(roaches.y, roach_X, roaches.log_exposure)
	fit_pois = dhmc_sample(pois, t_pois(3))
	post_pois = regression_df(pois, fit_pois)
	compare_estimates(pois_lm, post_pois; label="dhmc")
end

# ╔═╡ 42893a2c-08fe-566c-af4b-76b3204f96ea
begin
	# Expected counts for one posterior draw, a row of `post`
	expected_roaches(r) = exp.(roaches.log_exposure .+ r.a .+ roach_X * [r["b.1"], r["b.2"], r["b.3"]])
	share_zero(y) = mean(y .== 0)

	Random.seed!(84)
	zeros_pois = [share_zero(rand.(Poisson.(expected_roaches(r)))) for r in eachrow(post_pois)]
	(observed=round(share_zero(roaches.y); digits=3), replicated=round.(extrema(zeros_pois); digits=3),
		p_value=mean(zeros_pois .> share_zero(roaches.y)))
end

# ╔═╡ e604d986-5083-5b9c-b9d2-5551eed36680
md"In the data 36% of the apartments have no roaches, but in the replicated datasets almost none. The Poisson model does not fit."

# ╔═╡ 53241a8f-d055-525d-826f-c23aa2918051
md" ##### The overdispersed model. As in the script, the variance is `ω` times the mean, with a negative binomial distribution. The first version follows the script: normal draws of the coefficients, with the standard errors and `ω` of the `quasipoisson` fit. The second one estimates `ω` together with the coefficients."

# ╔═╡ 83cf3116-fe8c-5640-a948-8507ac0f3f9d
begin
	# Negative binomial distribution with mean `mu` and variance `omega * mu`
	overdispersed(mu, omega) = NegativeBinomial(mu / (omega - 1), 1 / omega)

	Random.seed!(85)
	yhat_pois = fitted(pois_lm)
	omega_quasi = sum((roaches.y .- yhat_pois) .^ 2 ./ yhat_pois) / (nrow(roaches) - length(coef(pois_lm)))
	draws_quasi = rand(MvNormal(coef(pois_lm), Symmetric(omega_quasi .* vcov(pois_lm))), 4000)
	zeros_quasi = map(eachcol(draws_quasi)) do b
		mu = exp.(roaches.log_exposure .+ modelmatrix(pois_lm) * b)
		share_zero(rand.(overdispersed.(mu, omega_quasi)))
	end
	(omega=round(omega_quasi; digits=1), p_value=mean(zeros_quasi .> share_zero(roaches.y)))
end

# ╔═╡ 1326ab45-9337-59ca-9b60-7a9fbf04e61c
over_stan = "
data {
	int<lower=1> N;
	int<lower=1> K;       // number of predictors, without the intercept
	matrix[N, K] X;
	vector[N] log_exposure;
	array[N] int<lower=0> y;
}
transformed data {
	row_vector[K] x_mean;
	matrix[N, K] Q;
	matrix[K, K] R_inv;
	for (k in 1:K) x_mean[k] = mean(X[, k]);
	{
		matrix[N, K] X_c = X - rep_matrix(x_mean, N);
		Q = qr_thin_Q(X_c) * sqrt(N - 1.0);
		R_inv = inverse(qr_thin_R(X_c) / sqrt(N - 1.0));
	}
}
parameters {
	real a_c;             // intercept at the means of the predictors
	vector[K] theta;      // coefficients of Q
	real<lower=1> omega;  // variance divided by mean
}
model {
	vector[N] eta = log_exposure + a_c + Q * theta;
	y ~ neg_binomial_2_log(eta, exp(eta) / (omega - 1));
}
generated quantities {
	vector[K] b = R_inv * theta;
	real a = a_c - x_mean * b;
}";

# ╔═╡ a3ac0523-ff13-5901-929b-1d4d7468b249
begin
	struct Overdispersed
		y::Vector{Int}
		log_exposure::Vector{Float64}
		Q::Matrix{Float64}
		R_inv::Matrix{Float64}
		x_mean::Vector{Float64}
	end

	# The `transformed data` block
	function Overdispersed(y, X::AbstractMatrix, log_exposure)
		x_mean = vec(mean(X; dims=1))
		F = qr(X .- x_mean')
		s = sqrt(size(X, 1) - 1)
		Overdispersed(y, log_exposure, Matrix(F.Q) .* s, inv(F.R ./ s), x_mean)
	end

	function (m::Overdispersed)(θ)
		eta = m.log_exposure .+ θ.a_c .+ m.Q * θ.theta
		sum(neg_binomial_2_log_lpmf.(m.y, eta, exp.(eta) ./ (θ.omega - 1)))
	end
end

# ╔═╡ 41fc9dd7-98b3-5669-ac72-469aa03e0aac
# `omega` is larger than 1
t_over(K) = as((a_c=asℝ, theta=as(Vector, K), omega=as(Real, 1, ∞)))

# ╔═╡ 276518d8-a8ac-5ce4-a32c-d82be0f8b77d
begin
	over = Overdispersed(roaches.y, roach_X, roaches.log_exposure)
	fit_over = dhmc_sample(over, t_over(3))
	post_over = regression_df(over, fit_over)
	model_summary(post_over, ["a", "b.1", "b.2", "b.3", "omega"])
end

# ╔═╡ 1a1e802c-7ea0-55e1-bcc9-b41ff804b704
begin
	Random.seed!(86)
	zeros_over = [share_zero(rand.(overdispersed.(expected_roaches(r), r.omega))) for r in eachrow(post_over)]
	(p_value=mean(zeros_over .> share_zero(roaches.y)),)
end

# ╔═╡ bdae021d-cce7-5aba-a8cd-d68c34cb7595
md" ###### The share of apartments without roaches in the replicated datasets. The red line is the share in the data. Both overdispersed models are consistent with it. The estimate of `ω` is larger in the full model than with `quasipoisson`, because the model uses the whole negative binomial distribution and not only its variance."

# ╔═╡ bc49b8f8-3441-5e4e-8c28-636409b14e6f
let
	f = Figure(; size=(1000, 350))
	for (i, (title, z)) in enumerate(["Poisson" => zeros_pois, "Overdispersed, quasipoisson" => zeros_quasi, "Overdispersed, DynamicHMC" => zeros_over])
		ax = Axis(f[1, i]; title, xlabel="Share of zeros", limits=((-0.02, 0.6), nothing))
		hideydecorations!(ax)
		hist!(ax, z; bins=0:0.01:0.6, color=:gray)
		vlines!(ax, share_zero(roaches.y); color=:darkred, linewidth=2)
	end
	f
end

# ╔═╡ f0c05e21-e9c0-5e94-b075-39fa57b341d6
md"### 8.4 Using predictive simulation to check the fit of a time-series model."

# ╔═╡ ef4c4909-19da-5fcb-b950-fe552ce65244
unemployment = CSV.read(arm_datadir("unemployment", "unemployment.csv"), DataFrame)

# ╔═╡ 0a7f1fde-da01-5bbc-bdb3-f50bd4da01bb
# The unemployment rate over the years, in the axis `ax`
function plot_unemployment!(ax, y)
	lines!(ax, unemployment.year, y; color=:black)
	ylims!(ax, 0, 1.05 * max(maximum(y), maximum(unemployment.unemployed_pct)))
end

# ╔═╡ fe52a5c4-0707-50ab-a2a0-c1d413d6b184
md" ###### The unemployment rate in the U.S."

# ╔═╡ f69a0c51-75a8-5c74-ae7d-74102255e386
let
	f = Figure(; size=(800, 400))
	plot_unemployment!(Axis(f[1, 1]; xlabel="Year", ylabel="Unemployment (%)"), unemployment.unemployed_pct)
	f
end

# ╔═╡ 6c583677-6072-5570-806e-be880df060d3
md"A first-order autoregression: the rate in a year given the rate in the year before. `y_rep` is a replicated series that starts at the first value of the data. It includes the uncertainty in the parameters."

# ╔═╡ b47d60a6-c845-512a-a70b-509aca9a57de
begin
	unemployment_lag = DataFrame(y=unemployment.unemployed_pct[2:end], y_lag=unemployment.unemployed_pct[1:end-1])
	ar_lm = lm(@formula(y ~ y_lag), unemployment_lag)
end

# ╔═╡ fdf5a64b-b3b7-517e-a402-2ecd13523c3b
ar_stan = "
data {
	int<lower=2> N;
	vector[N] y;
}
transformed data {
	real y_mean = mean(y);
}
parameters {
	real a_c;             // intercept at the mean of y
	real b;
	real<lower=0> sigma;
}
model {
	y[2:N] ~ normal(a_c + b * (y[1:(N - 1)] - y_mean), sigma);
}
generated quantities {
	real a = a_c - b * y_mean;
	vector[N] y_rep;
	y_rep[1] = y[1];
	for (t in 2:N) y_rep[t] = normal_rng(a + b * y_rep[t - 1], sigma);
}";

# ╔═╡ 84155507-671b-50a3-8bef-bac70a1418c8
begin
	struct Autoregression
		y::Vector{Float64}
	end

	function (m::Autoregression)(θ)
		(; a_c, b, sigma) = θ
		y_lag = m.y[1:end-1] .- mean(m.y)
		sum(logpdf.(Normal.(a_c .+ b .* y_lag, sigma), m.y[2:end]))
	end
end

# ╔═╡ 34955ae9-a1ce-586c-a3cb-7ee7904c69b9
t_ar = as((a_c=asℝ, b=asℝ, sigma=asℝ₊))

# ╔═╡ a9a9bc73-0bce-5f16-9aef-2d950bc02151
begin
	fit_ar = dhmc_sample(Autoregression(unemployment.unemployed_pct), t_ar)
	# The `generated quantities` block
	post_ar = posterior_df(fit_ar) do θ
		y = unemployment.unemployed_pct
		a = θ.a_c - θ.b * mean(y)
		y_rep = copy(y)
		for t in 2:length(y)
			y_rep[t] = rand(Normal(a + θ.b * y_rep[t-1], θ.sigma))
		end
		(; a, y_rep)
	end
	compare_estimates(ar_lm, post_ar, [:a, :b]; label="dhmc")
end

# ╔═╡ 5176e8dd-ef99-540d-9caa-d25fe2c054e1
ar_rep = Matrix(post_ar[:, filter(startswith("y_rep."), names(post_ar))]);   # one replicated series per row

# ╔═╡ 44d46637-5e31-5599-a3e9-53a937735690
md" ###### Fifteen replicated series."

# ╔═╡ 17beb104-84e4-5893-89d8-3deb43f800e9
let
	f = Figure(; size=(1000, 1000))
	for s in 1:15
		plot_unemployment!(Axis(f[fldmod1(s, 3)...]; title="Simulation #$s"), ar_rep[250s, :])
	end
	f
end

# ╔═╡ fbb27f6a-51b0-5d7c-90b0-0bb054e46917
md" ##### The replicated series look more jagged than the data. A numerical check: the number of years in which the rate changes direction, from rising to falling or the other way round."

# ╔═╡ 9ad9f137-2b53-5e5d-bede-5064b64ab697
# Number of times that the direction of the change is different from the one before
n_switches(y) = sum(sign.(diff(y))[2:end] .!= sign.(diff(y))[1:end-1])

# ╔═╡ 76e1965e-9a54-53dd-8ffd-cc8a33761b00
begin
	switches_rep = n_switches.(eachrow(ar_rep))
	(observed=n_switches(unemployment.unemployed_pct), p_value=mean(switches_rep .> n_switches(unemployment.unemployed_pct)),
		quantiles=quantile(switches_rep, [0.05, 0.5, 0.95]))
end

# ╔═╡ 4cc2224d-6b7c-519d-b565-49bbbfa607e5
md"The data have 23 changes of direction, fewer than almost all replicated series: the model misses some of the smoothness of the real series."



# ╔═╡ f305b11d-664d-5c58-b6e7-cf1e6aca2d01
md" ### Comparison with Stan."

# ╔═╡ e7e86b17-2a21-5e41-8823-8f3364363792
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ 6232b48b-a356-5358-a652-18c2df0e2075
stan_results = if compare_stan
	linreg_data(m) = (N=length(response(m)), K=size(modelmatrix(m), 2) - 1, X=modelmatrix(m)[:, 2:end], y=response(m))
	roach_data = (N=nrow(roaches), K=3, X=roach_X, log_exposure=roaches.log_exposure, y=roaches.y)
	# `theta` is left out, because its sign depends on the QR decomposition, and so are the replicated data.
	# The fake data are left out too: five points give a posterior without a finite variance.
	[
		compare_with_stan("grades", linreg_stan, linreg_data(grades_lm), post_grades; params=[:a, :b, :sigma]),
		compare_with_stan("speed of light", light_stan, (N=nrow(light), y=Float64.(light.y)), post_light; params=[:mu, :sigma]),
		compare_with_stan("roaches, Poisson", pois_stan, roach_data, post_pois; params=[:a, :b]),
		compare_with_stan("roaches, overdispersed", over_stan, roach_data, post_over; params=[:a, :b, :omega]),
		compare_with_stan("unemployment", ar_stan, (N=nrow(unemployment), y=unemployment.unemployed_pct), post_ar;
			params=[:a, :b, :sigma]),
	]
end;

# ╔═╡ 5bbc8a4c-bf68-53f1-922d-a49dcba0ee60
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ 5cb32268-a044-54a1-8c2a-e8d396fa4c27
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ dbb5ed03-a80d-5fa8-b178-4682774ff6d6
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─c9449be3-23f5-580e-b90d-d98307965a9e
# ╟─e6ec0e64-8cde-5c48-a5d4-b21d7f811432
# ╠═ecb6fd03-471a-5683-a5e6-f97f6bae4704
# ╟─e054719a-9381-572e-9b46-92b8c5bf26bf
# ╠═44f6b610-89c3-5550-90b2-ac073fc25068
# ╠═385739ab-8372-5a02-8e85-bd6a037ad8ad
# ╠═58641c63-9548-57b6-bc3f-11e43fdadcb6
# ╟─2be54084-a29f-556f-a80b-70cdbcfd98ba
# ╠═f58d622d-72ec-5669-aeb3-7a97d1c96e53
# ╠═e67cf9cc-543d-5f0e-a3ed-fd35e0cf5157
# ╟─e9750393-8e5f-5bd7-b28f-81b587bbbf13
# ╟─89cd913f-8e2d-51ee-a806-2f0d4235c934
# ╟─21105e0b-9ba4-582d-aed2-bcdb57bfe3e1
# ╠═1c7869f4-573f-5c91-a253-9bb0aa7bbf8b
# ╠═a4fe892b-3093-5f18-9999-28a46cc6687b
# ╠═553cc5dd-c34a-5714-9b9c-540aff3aad4c
# ╠═d633a525-6752-550a-92af-72a4690b6f07
# ╠═d354b450-55a9-5d4a-8cc5-080a5bfdbc27
# ╠═f488248e-3296-5ea8-9322-f4814b053797
# ╠═34d749ff-bcf5-551e-bb67-b08dcc50f55c
# ╠═5ea2cc61-44c3-512b-8036-e1afe1b9ffe5
# ╠═5da33c01-5d62-575f-ba07-123abfd21d67
# ╟─efaaec44-98fe-5016-a715-1e68491f780d
# ╠═451d59c6-e83b-5358-97a3-50560efbe213
# ╟─999cc837-c4e1-55c2-9623-ee09ff935fd4
# ╠═30590044-a88f-5e92-9876-d10abf72b03e
# ╟─616ae42f-5aeb-5f9f-b328-af9f141a711e
# ╠═d629f672-9a81-5d12-8870-217e8ebce6e8
# ╟─70f18592-629b-50cd-996b-2bfdbcbd0e08
# ╟─08b5a8b6-058e-5c62-8644-bf58fd74bab9
# ╠═f343bfee-f3d9-5b72-8ea9-0d6b8c395b97
# ╠═3b2fae7f-8a23-5d0b-a80d-32a5f75bb3b7
# ╠═39762b7b-4540-5fdf-bac8-bfeeb67627c8
# ╠═8fbfc72c-7ef3-5463-86d8-79aebbf82e7a
# ╟─5433d997-0629-5bc5-91c1-29e127b55fba
# ╠═46e2f50b-aa60-5b7e-955b-6e68dc18977e
# ╟─8146b2e6-4393-582e-9df3-d37231cfcece
# ╠═300563d6-ce2f-594c-aff0-0ca7d856f178
# ╟─b356102c-6c03-5063-a59a-0c51b1a18543
# ╟─f6404d0e-853d-5b07-b70d-96eb92d52ece
# ╠═e853c81d-1c0d-560b-8504-3dc9589b5bd2
# ╠═1e7e243b-9d9e-570e-ac2e-6c08fe6144e0
# ╠═adac1100-6015-5ffe-b9fd-f33944816072
# ╠═5ac26b5d-d296-57a5-8858-6c84104eabe5
# ╠═f0078cc0-2981-5d36-87a4-52c244c821f7
# ╠═6a00f7fe-4c47-5a3e-ace9-6d78a83ba034
# ╠═ce320075-526d-5e7b-ab51-62f71b80393f
# ╟─90e9da53-931b-5ed2-b4ea-1230194dc9a9
# ╠═02ca79d7-906f-5ecc-8595-1ea1b303a246
# ╟─8d829219-a534-5ace-8165-d5be5e4810c9
# ╠═f12bbc3a-0146-56fd-afab-77ee8ad2c17e
# ╟─c55760aa-9788-5d13-903a-c7cc477252f5
# ╠═d7e619e4-37af-55c8-ae78-aa4d119c61ed
# ╠═fa711f87-0d9f-5619-abac-f186f1cdbcd5
# ╠═ae268e12-3ff4-5289-8055-cced6829ecc2
# ╠═fa31736e-5c0d-5421-8bb1-78c857ecd266
# ╠═c4bbe419-02ed-5861-bc5b-71265f0ffe27
# ╠═eec0074f-855a-5756-8c25-55847a4c142a
# ╠═517ceca9-1452-5f53-bf0a-41798e4bec4e
# ╠═04ca3fb3-ec65-581a-9bfd-77c20c3209d7
# ╠═42893a2c-08fe-566c-af4b-76b3204f96ea
# ╟─e604d986-5083-5b9c-b9d2-5551eed36680
# ╟─53241a8f-d055-525d-826f-c23aa2918051
# ╠═83cf3116-fe8c-5640-a948-8507ac0f3f9d
# ╠═1326ab45-9337-59ca-9b60-7a9fbf04e61c
# ╠═a3ac0523-ff13-5901-929b-1d4d7468b249
# ╠═41fc9dd7-98b3-5669-ac72-469aa03e0aac
# ╠═276518d8-a8ac-5ce4-a32c-d82be0f8b77d
# ╠═1a1e802c-7ea0-55e1-bcc9-b41ff804b704
# ╟─bdae021d-cce7-5aba-a8cd-d68c34cb7595
# ╠═bc49b8f8-3441-5e4e-8c28-636409b14e6f
# ╟─f0c05e21-e9c0-5e94-b075-39fa57b341d6
# ╠═ef4c4909-19da-5fcb-b950-fe552ce65244
# ╠═0a7f1fde-da01-5bbc-bdb3-f50bd4da01bb
# ╟─fe52a5c4-0707-50ab-a2a0-c1d413d6b184
# ╠═f69a0c51-75a8-5c74-ae7d-74102255e386
# ╟─6c583677-6072-5570-806e-be880df060d3
# ╠═b47d60a6-c845-512a-a70b-509aca9a57de
# ╠═fdf5a64b-b3b7-517e-a402-2ecd13523c3b
# ╠═84155507-671b-50a3-8bef-bac70a1418c8
# ╠═34955ae9-a1ce-586c-a3cb-7ee7904c69b9
# ╠═a9a9bc73-0bce-5f16-9aef-2d950bc02151
# ╠═5176e8dd-ef99-540d-9caa-d25fe2c054e1
# ╟─44d46637-5e31-5599-a3e9-53a937735690
# ╠═17beb104-84e4-5893-89d8-3deb43f800e9
# ╟─fbb27f6a-51b0-5d7c-90b0-0bb054e46917
# ╠═9ad9f137-2b53-5e5d-bede-5064b64ab697
# ╠═76e1965e-9a54-53dd-8ffd-cc8a33761b00
# ╟─4cc2224d-6b7c-519d-b565-49bbbfa607e5
# ╟─f305b11d-664d-5c58-b6e7-cf1e6aca2d01
# ╟─e7e86b17-2a21-5e41-8823-8f3364363792
# ╠═6232b48b-a356-5358-a652-18c2df0e2075
# ╠═5bbc8a4c-bf68-53f1-922d-a49dcba0ee60
# ╟─5cb32268-a044-54a1-8c2a-e8d396fa4c27
# ╠═dbb5ed03-a80d-5fa8-b178-4682774ff6d6
