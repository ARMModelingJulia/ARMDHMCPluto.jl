### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 47671cbb-3293-50fa-917c-fe0bbcbbd9ca
using Pkg

# ╔═╡ 4418c452-c291-5326-8358-7a5addac0599
Pkg.activate(expanduser("~/.julia/dev/ARMDHMCPluto"))

# ╔═╡ b8dbaa3d-db84-5245-a165-05c2cbd0da23
begin
    # Specific to this notebook
    using GLM
    using Random
    using Statistics

    # Graphics related
    using CairoMakie

    # Include basic packages
    using ARMModeling, DynamicHMC, TransformVariables
end

# ╔═╡ 47b65120-0844-51c3-8762-f21fed74ebb1
md"## 06-Generalized linear models."

# ╔═╡ c51715f8-83e0-50e0-8bf1-163d65e54060
md" ###### Widen the cells."

# ╔═╡ 14e63868-0e36-519c-b294-71d662d0dba7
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

# ╔═╡ ecb7443f-3772-5329-869d-b92b7220919b
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ 88828d10-6ebe-591c-8a43-07ae0c235dfd
md"""
This is the DynamicHMC version of the chapter 6 notebook in ARMCmdStanPluto.jl. Below each Stan program is its translation: a struct with the data, a method that returns the log density, and a transformation with the constraints of the parameters.

The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation.
"""

# ╔═╡ 765d675b-c13a-5f30-a3ed-e84eac8f31f9
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ 93fb852f-57c1-51a6-b187-4833a3f8f955
if compare_stan
	using CmdStan
end

# ╔═╡ 86fa3e89-eb3a-57ce-8be6-b75bb67da59b
md"""
This notebook follows the R scripts `6.2_Poisson, exposure & overdispersion.R` to `6.8_Constructive choice models.R`.

Two datasets of this chapter are not available: the police stops of section 6.2 and the storable votes of section 6.5. The notebook shows the same models with other data: the roach data of chapter 8, and simulated votes.

There are no R scripts for section 6.3 (logistic-binomial model) and section 6.6 (robust regression).
"""

# ╔═╡ 171b7370-dc1c-5983-8098-54c28c08a10d
md"""
### 6.2 Poisson regression, exposure, and overdispersion.

The book models the number of police stops, with the number of arrests as the exposure. Here the outcome is the number of roaches caught in 262 apartments. The traps were not all in place for the same time, so the exposure is the number of trap days (`exposure2`). The predictors are the roach level before the experiment (in units of 100), the treatment, and an indicator for buildings for the elderly.
"""

# ╔═╡ 0715af9f-b412-5417-a814-74c6971d349d
begin
	roaches = CSV.read(arm_datadir("roaches", "roachdata.csv"), DataFrame)
	roaches.roach100 = roaches.roach1 ./ 100
	roaches.log_exposure = log.(roaches.exposure2)
	roaches
end

# ╔═╡ 17722472-b38a-5bd4-ae0e-e552e7ddbdb7
md" ##### Poisson regression with an offset, fitted three times as in the script: a constant term only, one predictor, and all predictors."

# ╔═╡ 68bd5514-f124-51da-9535-efd5cc5ae73c
const_lm = glm(@formula(y ~ 1), roaches, Poisson(); offset=roaches.log_exposure)

# ╔═╡ 894b35cd-5a30-5962-ae05-93fe2cd0cccb
treat_lm = glm(@formula(y ~ treatment), roaches, Poisson(); offset=roaches.log_exposure)

# ╔═╡ 32dd1d0f-51bc-547a-a0b9-44edb2e9efac
pois_lm = glm(@formula(y ~ roach100 + treatment + senior), roaches, Poisson(); offset=roaches.log_exposure)

# ╔═╡ 469a9370-1bf7-584d-b0ae-e87f565552a6
[round(deviance(m); digits=1) for m in (const_lm, treat_lm, pois_lm)]

# ╔═╡ 040c6f67-053d-50a0-922b-b32e468dba6d
md"""
The same model in Stan, and its translation. The predictors enter as the matrix `X`, and `Q` and `R_inv` are its QR decomposition. That only makes the sampling faster: `a` and `b` are the intercept and the coefficients of the original predictors. There are no explicit priors, so all parameters have flat priors.
"""

# ╔═╡ 565a39ba-3d94-5d33-99bc-a57c84ce19cc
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

# ╔═╡ eb6a9919-52fc-5f76-8240-eb06cb59f86f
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

# ╔═╡ e0c10f32-51ba-525d-8dd6-a3b5d7a28fd8
t_pois(K) = as((a_c=asℝ, theta=as(Vector, K)))

# ╔═╡ 9a53c057-05e9-54af-8529-a5d208a84803
# The draws of a fit of `model`, with `b` and `a`, the generated quantities of the Stan programs
function regression_df(model, fit)
	posterior_df(fit) do θ
		b = model.R_inv * θ.theta
		(; b, a=θ.a_c - dot(model.x_mean, b))
	end
end

# ╔═╡ 48d9f86b-fdce-5c7f-9f3c-74f5e33f9062
begin
	pois = PoissonReg(roaches.y, modelmatrix(pois_lm)[:, 2:end], roaches.log_exposure)
	fit_pois = dhmc_sample(pois, t_pois(3))
	post_pois = regression_df(pois, fit_pois)
	compare_estimates(pois_lm, post_pois; label="dhmc")
end

# ╔═╡ 3521001b-919e-5f43-bca2-c4224af551ec
md" ##### Overdispersion. If the Poisson model were true, the standardized residuals would have standard deviation 1, and the average of their squares, the overdispersion ratio, would be close to 1."

# ╔═╡ b970c881-3729-5ecd-9ab0-25bd4d1a2fde
begin
	yhat_pois = fitted(pois_lm)
	z_pois = (roaches.y .- yhat_pois) ./ sqrt.(yhat_pois)
	n_minus_k = nrow(roaches) - length(coef(pois_lm))   # `dof_residual` is one too high for a Poisson model in GLM.jl
	overdispersion = sum(abs2, z_pois) / n_minus_k
	(overdispersion=round(overdispersion; digits=1), p_value=ccdf(Chisq(n_minus_k), sum(abs2, z_pois)))
end

# ╔═╡ 22491de1-7426-5414-b087-5d985c3f3eb5
let
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; xscale=log10, xlabel="Predicted value", ylabel="Raw residual")
	scatter!(ax1, yhat_pois, roaches.y .- yhat_pois; color=:black, markersize=5)
	hlines!(ax1, 0; color=:gray)
	ax2 = Axis(f[1, 2]; xscale=log10, xlabel="Predicted value", ylabel="Standardized residual")
	scatter!(ax2, yhat_pois, z_pois; color=:black, markersize=5)
	hlines!(ax2, 0; color=:gray)
	hlines!(ax2, [-2, 2]; color=:gray, linestyle=:dash)
	f
end

# ╔═╡ 4da2d6bf-d064-5235-9a5e-70077688a1e6
md" ##### The `quasipoisson` family in R multiplies the standard errors by the square root of the overdispersion ratio. The estimates don't change."

# ╔═╡ 471bebc8-cdc5-59ea-91b9-8ad553d7ec11
quasi = DataFrame(coefficient=coefnames(pois_lm), estimate=round.(coef(pois_lm); digits=3),
	se_poisson=round.(stderror(pois_lm); digits=3),
	se_quasipoisson=round.(sqrt(overdispersion) .* stderror(pois_lm); digits=3))

# ╔═╡ 603ea56b-5d17-51a8-9e8b-324a3d0f9492
md"The overdispersion can also be part of the model, with a negative binomial distribution. A small `phi` means much overdispersion: the variance is `mu + mu^2 / phi`."

# ╔═╡ 8d58ca24-a782-52c0-8d85-66492f217639
nb_stan = "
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
	real<lower=0> phi;
}
model {
	phi ~ exponential(1);
	y ~ neg_binomial_2_log_glm(Q, log_exposure + a_c, theta, phi);
}
generated quantities {
	vector[K] b = R_inv * theta;
	real a = a_c - x_mean * b;
}";

# ╔═╡ 32403de9-ef16-5d6c-8ba6-03b0922ab24b
begin
	struct NegBinomialReg
		y::Vector{Int}
		log_exposure::Vector{Float64}
		Q::Matrix{Float64}
		R_inv::Matrix{Float64}
		x_mean::Vector{Float64}
	end

	# The `transformed data` block
	function NegBinomialReg(y, X::AbstractMatrix, log_exposure)
		x_mean = vec(mean(X; dims=1))
		F = qr(X .- x_mean')
		s = sqrt(size(X, 1) - 1)
		NegBinomialReg(y, log_exposure, Matrix(F.Q) .* s, inv(F.R ./ s), x_mean)
	end

	function (m::NegBinomialReg)(θ)
		(; a_c, theta, phi) = θ
		logpdf(Exponential(1), phi) +
			sum(neg_binomial_2_log_lpmf.(m.y, m.log_exposure .+ a_c .+ m.Q * theta, phi))
	end
end

# ╔═╡ 21c0f18e-52db-51c0-936b-0a80a7dd9521
t_nb(K) = as((a_c=asℝ, theta=as(Vector, K), phi=asℝ₊))

# ╔═╡ 39c9380c-0de8-5bc0-976c-28fb54a416da
begin
	nb = NegBinomialReg(roaches.y, modelmatrix(pois_lm)[:, 2:end], roaches.log_exposure)
	fit_nb = dhmc_sample(nb, t_nb(3))
	post_nb = regression_df(nb, fit_nb)
	model_summary(post_nb, ["a", "b.1", "b.2", "b.3", "phi"])
end

# ╔═╡ af9c9dff-ae8f-50a4-af27-555fb43af49e
md" ### 6.4 Probit regression: normally distributed latent data."

# ╔═╡ 296ef33d-552f-53f7-8aaf-c3e8e112ee79
wells = CSV.read(arm_datadir("wells", "wells.csv"), DataFrame)

# ╔═╡ db69dc8a-687f-5733-ad54-f25f8f95ba55
probit_lm = glm(@formula(switch ~ dist100), wells, Binomial(), ProbitLink())

# ╔═╡ c5c47431-6697-5df3-9fec-32b3e3acc7f7
probit_stan = "
data {
	int<lower=1> N;
	vector[N] x;
	array[N] int<lower=0, upper=1> y;
}
parameters {
	real a;
	real b;
}
model {
	y ~ bernoulli(Phi(a + b * x));
}";

# ╔═╡ 48dad3da-59b8-55da-96de-bbe0320c8d8b
begin
	struct Probit
		x::Vector{Float64}
		y::Vector{Int}
	end

	# The logarithm of Stan's `Phi(z)` and `1 - Phi(z)`, which stays finite far from the data
	function (m::Probit)(θ)
		z = θ.a .+ θ.b .* m.x
		sum(ifelse.(m.y .== 1, logcdf.(Normal(), z), logccdf.(Normal(), z)))
	end
end

# ╔═╡ b0e1418e-0363-5d2b-9feb-646721a190ab
t_ab = as((a=asℝ, b=asℝ))

# ╔═╡ 5b6a5bd0-6cb0-526d-870d-cbe7c725e1e3
begin
	fit_probit = dhmc_sample(Probit(wells.dist100, wells.switch), t_ab)
	post_probit = posterior_df(fit_probit)
	compare_estimates(probit_lm, post_probit, [:a, :b]; label="dhmc")
end

# ╔═╡ bed0b5af-b13f-53ed-babd-449e075eec94
md"The probit coefficients are those of the logistic regression divided by about 1.6, because the latent errors have standard deviation 1 instead of about 1.6:"

# ╔═╡ 7961857c-f0ef-5431-b313-a262f173afa5
logit_lm = glm(@formula(switch ~ dist100), wells, Binomial())

# ╔═╡ f2175c58-3119-5a4c-afd4-f5d3b904fbc1
round.(coef(logit_lm) ./ coef(probit_lm); digits=2)

# ╔═╡ 9250facd-7a31-5738-89e6-cd60d26fa72f
md" ###### Figure 6.2. The normal density of the latent errors, as in the R script."

# ╔═╡ d5b44802-76a3-599b-8b1a-dcc4233a8701
let
	f = Figure(; size=(700, 350))
	ax = Axis(f[1, 1]; xlabel="ϵ")
	lines!(ax, -6:0.05:6, x -> pdf(Normal(), x); color=:black)
	f
end

# ╔═╡ fbc842c1-691d-5444-9081-1fda4a23654b
md" ### 6.5 Ordered and unordered categorical regression."

# ╔═╡ 171ed1bb-ae31-514f-9a86-a43359867a89
md"""
In the storable votes experiment a player sees a value `x` between 1 and 100 and decides to spend 1, 2 or 3 votes. The model has two cutpoints, `c1.5` and `c2.5`, and a scale `σ` that says how sharp the decisions are:

`Pr(y > 1) = invlogit((x - c1.5) / σ)` and `Pr(y > 2) = invlogit((x - c2.5) / σ)`

The data are not available, so these are 100 simulated decisions of one player, with known cutpoints.
"""

# ╔═╡ 81016e08-65f1-5162-b005-5e48b80c8c86
begin
	Random.seed!(65)
	votes_true = (c15=40.0, c25=75.0, sigma=8.0)
	votes = DataFrame(x=rand(1:100, 100))
	votes.y = map(votes.x) do x
		u = rand()
		1 + (u < logistic((x - votes_true.c15) / votes_true.sigma)) + (u < logistic((x - votes_true.c25) / votes_true.sigma))
	end
	votes
end

# ╔═╡ 84651f56-95f4-5189-8df2-15fd2396b7e3
votes_stan = "
data {
	int<lower=1> N;
	vector[N] x;
	array[N] int<lower=1, upper=3> y;
}
parameters {
	ordered[2] c;
	real<lower=0> sigma;
}
model {
	c ~ normal(50, 50);
	sigma ~ normal(0, 25);
	y ~ ordered_logistic(x / sigma, c / sigma);
}";

# ╔═╡ bb15deff-2df3-57c5-be3f-eaacafecceae
begin
	struct Votes
		x::Vector{Float64}
		y::Vector{Int}
	end

	function (m::Votes)(θ)
		(; c, sigma) = θ
		sum(logpdf.(Normal(50, 50), c)) + logpdf(Normal(0, 25), sigma) +
			sum(ordered_logistic_lpmf(m.y[i], m.x[i] / sigma, c ./ sigma) for i in eachindex(m.y))
	end
end

# ╔═╡ 14f6dd78-27ab-5c5d-9bb1-ffdf0ce2c054
# `OrderedVector` is Stan's `ordered`
t_votes = as((c=OrderedVector(2), sigma=asℝ₊))

# ╔═╡ afb3e8e7-ca37-536d-b19a-68a4259da1bf
begin
	# The chains start near the data: the cutpoints are far from zero
	fit_votes = dhmc_sample(Votes(votes.x, votes.y), t_votes; init=(c=[40.0, 60.0], sigma=10.0))
	post_votes = posterior_df(fit_votes)
	insertcols!(model_summary(post_votes, ["c.1", "c.2", "sigma"]), 2, :true_value => collect(votes_true))
end

# ╔═╡ adc35ad0-5a03-5579-96ff-308f297bc581
# Expected number of votes, as `expected` in the R script
function expected_votes(x, c15, c25, sigma)
	p15 = logistic((x - c15) / sigma)
	p25 = logistic((x - c25) / sigma)
	1 * (1 - p15) + 2 * (p15 - p25) + 3 * p25
end

# ╔═╡ 55d8db70-ea83-57e1-a215-47523b41f0db
md" ###### The simulated votes, the cutpoints and the expected number of votes, in the style of figure 6.4. The grey lines are 20 draws from the posterior distribution."

# ╔═╡ 8c8b4910-4148-5c6f-aac9-5bf5229c9dc6
let
	f = Figure(; size=(800, 400))
	ax = Axis(f[1, 1]; limits=(0, 100, 0.9, 3.1), yticks=1:3, xlabel="Value", ylabel="Vote")
	for r in eachrow(post_votes[1:200:4000, :])
		lines!(ax, 0:100, x -> expected_votes(x, r["c.1"], r["c.2"], r.sigma); color=:lightgray)
	end
	c15, c25, sigma = [mean(post_votes[!, p]) for p in ("c.1", "c.2", "sigma")]
	lines!(ax, 0:100, x -> expected_votes(x, c15, c25, sigma); color=:darkred)
	lines!(ax, [c15, c15], [1, 2]; color=:black)
	lines!(ax, [c25, c25], [2, 3]; color=:black)
	scatter!(ax, votes.x, votes.y; color=:black, markersize=7)
	f
end

# ╔═╡ 4645a322-85d1-55a3-94ff-8fb343517497
md" ### 6.7 Building more complex generalized linear models."

# ╔═╡ 10582418-382f-51a6-baf9-d98ac92c2bb9
md"Earnings are a mix of zeros and positive values. The first model is a logistic regression for having any earnings, and the second a linear regression of the logarithm of the earnings that are positive."

# ╔═╡ 43de04a9-00a1-5e55-92f5-b5abe3535c16
begin
	heights = CSV.read(arm_datadir("earnings", "heights.csv"), DataFrame; missingstring="NA")
	heights = dropmissing(heights[:, [:earn, :height, :sex]])
	heights.male = 2 .- heights.sex
	heights.earn_pos = Int.(heights.earn .> 0)
	heights_pos = heights[heights.earn .> 0, :]
	(everyone=nrow(heights), with_earnings=nrow(heights_pos))
end

# ╔═╡ d510f69e-7ac6-5105-a779-c4011681423b
pos_lm = glm(@formula(earn_pos ~ height + male), heights, Binomial())

# ╔═╡ 000be143-ad6a-53a9-ab3f-e410caf427c1
amount_lm = lm(@formula(log(earn) ~ height + male), heights_pos)

# ╔═╡ 8f10a198-7c48-53b4-9d0a-60a22c966dcd
md"""
Both parts can be fitted together in one model. Because they have no parameters in common, the result is the same as that of two separate fits. The predictors are centered, which makes the sampling faster.
"""

# ╔═╡ d6435dbf-2afa-57e4-a895-2f470ffe2418
mixed_stan = "
data {
	int<lower=1> N;
	vector[N] height;
	vector[N] male;
	vector<lower=0>[N] earn;
}
transformed data {
	real h_mean = mean(height);
	vector[N] h = height - h_mean;
}
parameters {
	real a1_c;
	real b1_height;
	real b1_male;
	real a2_c;
	real b2_height;
	real b2_male;
	real<lower=0> sigma;
}
model {
	for (n in 1:N) {
		// Does this person have any earnings?
		(earn[n] > 0) ~ bernoulli_logit(a1_c + b1_height * h[n] + b1_male * male[n]);
		// If so, how much?
		if (earn[n] > 0)
			earn[n] ~ lognormal(a2_c + b2_height * h[n] + b2_male * male[n], sigma);
	}
}
generated quantities {
	real a1 = a1_c - b1_height * h_mean;
	real a2 = a2_c - b2_height * h_mean;
}";

# ╔═╡ d6f50be5-2260-58d9-8f47-f86c73d4fd43
begin
	struct Mixed
		h::Vector{Float64}
		male::Vector{Int}
		earn::Vector{Float64}
	end

	function (m::Mixed)(θ)
		(; a1_c, b1_height, b1_male, a2_c, b2_height, b2_male, sigma) = θ
		sum(eachindex(m.earn)) do n
			# Does this person have any earnings?
			lp = logpdf(BernoulliLogit(a1_c + b1_height * m.h[n] + b1_male * m.male[n]), m.earn[n] > 0)
			# If so, how much?
			m.earn[n] > 0 ?
				lp + logpdf(LogNormal(a2_c + b2_height * m.h[n] + b2_male * m.male[n], sigma), m.earn[n]) : lp
		end
	end
end

# ╔═╡ 803931b8-7925-5f35-b1bd-7951cccecc9c
t_mixed = as((a1_c=asℝ, b1_height=asℝ, b1_male=asℝ, a2_c=asℝ, b2_height=asℝ, b2_male=asℝ, sigma=asℝ₊))

# ╔═╡ 0c7e9045-d937-5b1e-8068-6210e04be355
begin
	h_mean = mean(heights.height)
	fit_mixed = dhmc_sample(Mixed(heights.height .- h_mean, heights.male, heights.earn), t_mixed)
	post_mixed = posterior_df(θ -> (a1=θ.a1_c - θ.b1_height * h_mean, a2=θ.a2_c - θ.b2_height * h_mean), fit_mixed)
	compare_estimates(pos_lm, post_mixed, [:a1, :b1_height, :b1_male]; label="dhmc")
end

# ╔═╡ 1f6bc59f-e2b6-5f9f-a6f5-ab3849921393
compare_estimates(amount_lm, post_mixed, [:a2, :b2_height, :b2_male]; label="dhmc")

# ╔═╡ c927327b-8dc7-59ea-aa17-e966a66ca7fb
md"The two parts are combined to predict earnings in section 7.4."

# ╔═╡ d6cc2d80-173c-51c8-a08c-fd9e8b8fc28b
md" ### 6.8 Constructive choice models."

# ╔═╡ 28338dd4-d307-560d-b122-d5b473cf884f
md"""
The logistic regression of switching on distance can be read as a model of decisions. Household `i` switches if the benefit `a_i` of a safe well is greater than the cost `c_i * dist`, so if the distance is less than `d_i = a_i / c_i`. If the thresholds `d_i` have a logistic distribution over the households, the result is this regression, with the center of that distribution at `-a / b` and its scale at `-1 / b`:
"""

# ╔═╡ 65941ef1-da39-51c3-a1ff-14b9f3b1c869
logit_lm

# ╔═╡ 3c4e11fa-87f6-5fc5-bbcd-e7595d497ec4
logit_stan = "
data {
	int<lower=1> N;
	vector[N] x;
	array[N] int<lower=0, upper=1> y;
}
parameters {
	real a;
	real b;
}
model {
	y ~ bernoulli_logit(a + b * x);
}";

# ╔═╡ 4a8ceb9a-7be8-5600-a20c-0b2ec6e91461
begin
	struct Logit
		x::Vector{Float64}
		y::Vector{Int}
	end

	(m::Logit)(θ) = sum(logpdf.(BernoulliLogit.(θ.a .+ θ.b .* m.x), m.y))
end

# ╔═╡ f887d0e6-21ec-558a-93ac-cba84bbf62cb
begin
	fit_logit = dhmc_sample(Logit(wells.dist100, wells.switch), t_ab)
	post_logit = posterior_df(fit_logit)
	compare_estimates(logit_lm, post_logit, [:a, :b]; label="dhmc")
end

# ╔═╡ 63e4e48a-ff26-540a-a89b-7aab7a5b3003
begin
	thresholds = DataFrame(center=-post_logit.a ./ post_logit.b, scale=-1 ./ post_logit.b)
	model_summary(thresholds, [:center, :scale]; digits=2)
end

# ╔═╡ cd471bb9-6165-5a31-a3c1-4d0e9c53a802
md"The center is about 98 meters: half of the households would go further than that for a safe well. The part of the distribution below zero belongs to households that would not switch at any distance."

# ╔═╡ ffb0e60a-1aa5-59ea-a88f-12d4af4b7424
let
	f = Figure(; size=(800, 400))
	ax = Axis(f[1, 1]; xlabel="Threshold distance (in 100 meters)", ylabel="Density over the households")
	d = Logistic(mean(thresholds.center), mean(thresholds.scale))
	xs = -8:0.05:10
	band!(ax, xs[xs .<= 0], zeros(count(xs .<= 0)), pdf.(d, xs[xs .<= 0]); color=:lightgray)
	lines!(ax, xs, pdf.(d, xs); color=:black)
	vlines!(ax, 0; color=:gray)
	f
end



# ╔═╡ 42697132-b665-578a-8572-64e6d96c4af2
md" ### Comparison with Stan."

# ╔═╡ 186facc2-4fa9-55e4-9eeb-68002e61dee4
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ 86d0b34c-a15e-5e59-a5be-cd322469ead8
stan_results = if compare_stan
	exposure_data = (N=nrow(roaches), K=3, X=modelmatrix(pois_lm)[:, 2:end], log_exposure=roaches.log_exposure, y=roaches.y)
	wells_data = (N=nrow(wells), x=wells.dist100, y=wells.switch)
	# `theta` is left out: its sign depends on the QR decomposition
	[
		compare_with_stan("roaches, Poisson", pois_stan, exposure_data, post_pois; params=[:a, :b]),
		compare_with_stan("roaches, negative binomial", nb_stan, exposure_data, post_nb; params=[:a, :b, :phi]),
		compare_with_stan("switch ~ dist100, probit", probit_stan, wells_data, post_probit),
		compare_with_stan("votes", votes_stan, (N=nrow(votes), x=votes.x, y=votes.y), post_votes),
		compare_with_stan("earnings", mixed_stan,
			(N=nrow(heights), height=heights.height, male=heights.male, earn=heights.earn), post_mixed),
		compare_with_stan("switch ~ dist100, logit", logit_stan, wells_data, post_logit),
	]
end;

# ╔═╡ 4a68ceaa-e789-5ac6-9a2b-f7ccebdd4f98
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ cb79e4c6-dbac-5743-84f8-e90685291853
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ a6cdfd24-34f1-5718-b4e8-9ae1c7faf7eb
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─47b65120-0844-51c3-8762-f21fed74ebb1
# ╟─c51715f8-83e0-50e0-8bf1-163d65e54060
# ╠═14e63868-0e36-519c-b294-71d662d0dba7
# ╟─ecb7443f-3772-5329-869d-b92b7220919b
# ╠═47671cbb-3293-50fa-917c-fe0bbcbbd9ca
# ╠═4418c452-c291-5326-8358-7a5addac0599
# ╠═b8dbaa3d-db84-5245-a165-05c2cbd0da23
# ╟─88828d10-6ebe-591c-8a43-07ae0c235dfd
# ╠═765d675b-c13a-5f30-a3ed-e84eac8f31f9
# ╠═93fb852f-57c1-51a6-b187-4833a3f8f955
# ╟─86fa3e89-eb3a-57ce-8be6-b75bb67da59b
# ╟─171b7370-dc1c-5983-8098-54c28c08a10d
# ╠═0715af9f-b412-5417-a814-74c6971d349d
# ╟─17722472-b38a-5bd4-ae0e-e552e7ddbdb7
# ╠═68bd5514-f124-51da-9535-efd5cc5ae73c
# ╠═894b35cd-5a30-5962-ae05-93fe2cd0cccb
# ╠═32dd1d0f-51bc-547a-a0b9-44edb2e9efac
# ╠═469a9370-1bf7-584d-b0ae-e87f565552a6
# ╟─040c6f67-053d-50a0-922b-b32e468dba6d
# ╠═565a39ba-3d94-5d33-99bc-a57c84ce19cc
# ╠═eb6a9919-52fc-5f76-8240-eb06cb59f86f
# ╠═e0c10f32-51ba-525d-8dd6-a3b5d7a28fd8
# ╠═9a53c057-05e9-54af-8529-a5d208a84803
# ╠═48d9f86b-fdce-5c7f-9f3c-74f5e33f9062
# ╟─3521001b-919e-5f43-bca2-c4224af551ec
# ╠═b970c881-3729-5ecd-9ab0-25bd4d1a2fde
# ╠═22491de1-7426-5414-b087-5d985c3f3eb5
# ╟─4da2d6bf-d064-5235-9a5e-70077688a1e6
# ╠═471bebc8-cdc5-59ea-91b9-8ad553d7ec11
# ╟─603ea56b-5d17-51a8-9e8b-324a3d0f9492
# ╠═8d58ca24-a782-52c0-8d85-66492f217639
# ╠═32403de9-ef16-5d6c-8ba6-03b0922ab24b
# ╠═21c0f18e-52db-51c0-936b-0a80a7dd9521
# ╠═39c9380c-0de8-5bc0-976c-28fb54a416da
# ╟─af9c9dff-ae8f-50a4-af27-555fb43af49e
# ╠═296ef33d-552f-53f7-8aaf-c3e8e112ee79
# ╠═db69dc8a-687f-5733-ad54-f25f8f95ba55
# ╠═c5c47431-6697-5df3-9fec-32b3e3acc7f7
# ╠═48dad3da-59b8-55da-96de-bbe0320c8d8b
# ╠═b0e1418e-0363-5d2b-9feb-646721a190ab
# ╠═5b6a5bd0-6cb0-526d-870d-cbe7c725e1e3
# ╟─bed0b5af-b13f-53ed-babd-449e075eec94
# ╠═7961857c-f0ef-5431-b313-a262f173afa5
# ╠═f2175c58-3119-5a4c-afd4-f5d3b904fbc1
# ╟─9250facd-7a31-5738-89e6-cd60d26fa72f
# ╠═d5b44802-76a3-599b-8b1a-dcc4233a8701
# ╟─fbc842c1-691d-5444-9081-1fda4a23654b
# ╟─171ed1bb-ae31-514f-9a86-a43359867a89
# ╠═81016e08-65f1-5162-b005-5e48b80c8c86
# ╠═84651f56-95f4-5189-8df2-15fd2396b7e3
# ╠═bb15deff-2df3-57c5-be3f-eaacafecceae
# ╠═14f6dd78-27ab-5c5d-9bb1-ffdf0ce2c054
# ╠═afb3e8e7-ca37-536d-b19a-68a4259da1bf
# ╠═adc35ad0-5a03-5579-96ff-308f297bc581
# ╟─55d8db70-ea83-57e1-a215-47523b41f0db
# ╠═8c8b4910-4148-5c6f-aac9-5bf5229c9dc6
# ╟─4645a322-85d1-55a3-94ff-8fb343517497
# ╟─10582418-382f-51a6-baf9-d98ac92c2bb9
# ╠═43de04a9-00a1-5e55-92f5-b5abe3535c16
# ╠═d510f69e-7ac6-5105-a779-c4011681423b
# ╠═000be143-ad6a-53a9-ab3f-e410caf427c1
# ╟─8f10a198-7c48-53b4-9d0a-60a22c966dcd
# ╠═d6435dbf-2afa-57e4-a895-2f470ffe2418
# ╠═d6f50be5-2260-58d9-8f47-f86c73d4fd43
# ╠═803931b8-7925-5f35-b1bd-7951cccecc9c
# ╠═0c7e9045-d937-5b1e-8068-6210e04be355
# ╠═1f6bc59f-e2b6-5f9f-a6f5-ab3849921393
# ╟─c927327b-8dc7-59ea-aa17-e966a66ca7fb
# ╟─d6cc2d80-173c-51c8-a08c-fd9e8b8fc28b
# ╟─28338dd4-d307-560d-b122-d5b473cf884f
# ╠═65941ef1-da39-51c3-a1ff-14b9f3b1c869
# ╠═3c4e11fa-87f6-5fc5-bbcd-e7595d497ec4
# ╠═4a8ceb9a-7be8-5600-a20c-0b2ec6e91461
# ╠═f887d0e6-21ec-558a-93ac-cba84bbf62cb
# ╠═63e4e48a-ff26-540a-a89b-7aab7a5b3003
# ╟─cd471bb9-6165-5a31-a3c1-4d0e9c53a802
# ╠═ffb0e60a-1aa5-59ea-a88f-12d4af4b7424
# ╟─42697132-b665-578a-8572-64e6d96c4af2
# ╟─186facc2-4fa9-55e4-9eeb-68002e61dee4
# ╠═86d0b34c-a15e-5e59-a5be-cd322469ead8
# ╠═4a68ceaa-e789-5ac6-9a2b-f7ccebdd4f98
# ╟─cb79e4c6-dbac-5743-84f8-e90685291853
# ╠═a6cdfd24-34f1-5718-b4e8-9ae1c7faf7eb
