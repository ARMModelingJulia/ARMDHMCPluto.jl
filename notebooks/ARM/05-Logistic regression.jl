### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 5084b8f0-65ac-4704-b1fc-2a9008132bd7
using Pkg

# ╔═╡ d7753cf6-7452-421a-a3ec-76e07646f808
Pkg.activate(expanduser("~/.julia/dev/ARMDHMCPluto"))

# ╔═╡ 550371ad-d411-4e66-9d63-7329322c6ea1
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

# ╔═╡ eb7ea04a-da52-4e69-ac3e-87dc7f014652
md"## 05-Logistic regression."

# ╔═╡ cf39df58-3371-4535-88e4-f3f6c0404500
md" ###### Widen the cells."

# ╔═╡ 0616ece8-ccf8-4281-bfed-9c1192edf88e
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

# ╔═╡ 4755dab0-d228-41d3-934a-56f2863a5652
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ 45c2cc20-99de-52a8-baf0-7b8b9d610de3
md"""
This is the DynamicHMC version of the chapter 5 notebook in ARMCmdStanPluto.jl. Below each Stan program is its translation: a struct with the data, a method that returns the log density, and a transformation with the constraints of the parameters.

The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation.
"""

# ╔═╡ d58bd4e8-e6a1-5b14-9f93-3d14338c94dc
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ fa79c489-2bd8-5540-a170-6e283f66340b
if compare_stan
	using CmdStan
end

# ╔═╡ 0391fc17-09b7-47d7-b799-6dc6de13e82b
md"### 5.1  Logistic regression with one predictor."

# ╔═╡ ff959f21-c153-45b5-b0f5-10dd33e361ef
nes = CSV.read(arm_datadir("nes", "nes.csv"), DataFrame)

# ╔═╡ ebdcdfaa-4f80-4143-b322-9b4869ed63e0
begin
	lr = DataFrame(year=nes.year, income=Float64.(nes.income), rvote=nes.rvote, dvote=nes.dvote)
	lr = filter(x -> !(x.year < 1992 || x.year > 1992), lr)
	lr = filter(x -> !(x.dvote == 1 && x.rvote == 1), lr)
	lr = filter(x -> !(x.rvote == "NA" || x.dvote == "NA"), lr)
	lr.rvote = Meta.parse.(String.(lr.rvote))
	lr.dvote = Meta.parse.(String.(lr.dvote))
	lr = filter(x -> !(x.dvote == 0 && x.rvote == 0), lr)
	lrd = filter(x -> !(x.rvote == 1 && x.dvote == 0), lr)
	lrr = filter(x -> !(x.dvote == 1 && x.rvote == 0), lr)
	lr
end

# ╔═╡ 14d10efd-9877-439d-bdb7-d6ca4bfa31f1
lr[3, :rvote] == "NA"

# ╔═╡ 9716541d-b8a0-40f8-864e-998307a6538c
unique(lr.income)

# ╔═╡ 9d96ce6f-e39a-48a9-a8cc-519f236e6e94
unique(lr.year)

# ╔═╡ c5cf5bb3-c592-446f-89ea-47de31b50d6d
nes_lm = glm(@formula(rvote ~ 1 + income), lr, Binomial(2.0), LogitLink())

# ╔═╡ 057d0272-6bd5-4157-842d-f3f9527d937f
coef(nes_lm)

# ╔═╡ 0566ccb6-abd6-4236-8d8c-53d2cb0dd106
deviance(nes_lm)

# ╔═╡ 8938b5a8-88a7-400e-bf1f-e238d6215d1a
let
	fig = Figure(;size=default_figure_resolution)
	xlabel = "Income"
	ylabel = "Presidential vote"
	let
		ax = Axis(fig[1, 1]; xlabel, ylabel)
		scatter!(jitter.(Float64.(lrd.income), 0.1), jitter.(Float64.(lrd.rvote), 0.1), markersize=3,
			color=:darkblue)
		scatter!(jitter.(Float64.(lrr.income), 0.1), jitter.(Float64.(lrr.rvote), 0.1), markersize=3,
			color=:darkred)
	end
	fig
end

# ╔═╡ 241ecb94-3e40-4956-9a4c-da9dd2f011c2
logit(x) = log(x/(1-x))

# ╔═╡ 482f1759-d9d5-40ac-9eac-664ad600180f
invlogit(x) = exp(x) / (1 + exp(x))

# ╔═╡ ea229fa3-a0bd-421f-928f-6e52f5cf8fab
invlogit2(x) = 1 / (1 + exp(-x))

# ╔═╡ 1cc0814b-ba60-48bf-9257-520adf279484
let
	fig = Figure(; size=default_figure_resolution)
	xlabel = "x"
	ylabel = "invlogit(x)"
	x = -10:0.1:10
	ax = Axis(fig[1, 1]; xlabel, ylabel)
	lines!(x, [invlogit(x[i]) for i in 1:length(x)])
	lines!(x, [invlogit2(x[i]) for i in 1:length(x)], linestyle=:dash)
	fig
end

# ╔═╡ cd0b637d-a08a-467d-8b01-04681ca3d63d
logit(0.5)

# ╔═╡ 3f08cc02-f0c2-4462-b123-860c919adc08
invlogit(0)

# ╔═╡ a90b80ce-2109-4c97-a726-cf5f269f1cb6
invlogit2(0)

# ╔═╡ f426c57d-174c-4c90-a525-ea6e7007f3cf
stan01 = "
data {
  int<lower=0> N;
  vector[N] x;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  real alpha;
  real beta;
}
model {
  y ~ bernoulli_logit(alpha + beta * x);
}";

# ╔═╡ 30b47ea0-d990-5dfe-8b08-6207afce7f60
begin
	struct PresVote
		x::Vector{Float64}
		y::Vector{Int}
	end

	(m::PresVote)(θ) = sum(logpdf.(BernoulliLogit.(θ.alpha .+ θ.beta .* m.x), m.y))
end

# ╔═╡ 9735ffb8-d16d-5882-ba8c-2b1abab1a387
t_presvote = as((alpha=asℝ, beta=asℝ))

# ╔═╡ c778d877-5e1a-4830-a038-969c1589fff5
begin
	nes_fit = dhmc_sample(PresVote(lr.income, lr.rvote), t_presvote)
	nes_df = posterior_df(nes_fit)
	nes_ms = model_summary(nes_df, [:alpha, :beta])
	dhmc_summary(nes_fit)
end

# ╔═╡ 6377f893-f9a4-49a3-a778-9d3f4138b008
let
	fig = Figure(;size=default_figure_resolution)
	xlabel = "Income"
	ylabel = "Presidential vote"
	let
		x = -5:0.1:10
		x1 = 0.5:0.1:5.5
		ax = Axis(fig[1, 1]; xlabel, ylabel)
		scatter!(jitter.(Float64.(lrd.income), 0.1), jitter.(Float64.(lrd.rvote), 0.05), markersize=3,
			color=:darkblue)
		scatter!(jitter.(Float64.(lrr.income), 0.1), jitter.(Float64.(lrr.rvote), 0.05), markersize=3,
			color=:darkred)

		ylims!(0, 1)
		for i in 1:400:4000
			lines!(x, [invlogit(nes_df.alpha[i] + nes_df.beta[i] * x[j]) for j in 1:length(x)], color=:lightgrey)
		end			
		lines!(x, [invlogit(mean(nes_df.alpha) + mean(nes_df.beta) * x[j]) for j in 1:length(x)], color=:darkblue)
		lines!(x1, [invlogit(mean(nes_df.alpha) + mean(nes_df.beta) * x1[j]) for j in 1:length(x1)], linewidth=4, 
			color=:darkblue)
		lines!(x1, [invlogit(coef(nes_lm)[1] + coef(nes_lm)[2] * x1[j]) for j in 1:length(x1)], linewidth=4, 
			color=:darkred)

		x = 0.5:0.1:5.5
		x1 = 1:0.1:5
		ax = Axis(fig[1, 2]; xlabel, ylabel, xticks=(1:2:5, ["poor", "medium", "rich"]))
		scatter!(jitter.(Float64.(lrd.income), 0.1), jitter.(Float64.(lrd.rvote), 0.05), markersize=3,
			color=:darkblue)
		scatter!(jitter.(Float64.(lrr.income), 0.1), jitter.(Float64.(lrr.rvote), 0.05), markersize=3,
			color=:darkred)

		ylims!(0, 1)
		for i in 1:400:4000
			lines!(x, [invlogit(nes_df.alpha[i] + nes_df.beta[i] * x[j]) for j in 1:length(x)], color=:lightgrey)
		end			
		lines!(x, [invlogit(mean(nes_df.alpha) + mean(nes_df.beta) * x[j]) for j in 1:length(x)], color=:darkblue)
		lines!(x1, [invlogit(mean(nes_df.alpha) + mean(nes_df.beta) * x1[j]) for j in 1:length(x1)], linewidth=4, 
			color=:darkblue)
		lines!(x1, [invlogit(coef(nes_lm)[1] + coef(nes_lm)[2] * x1[j]) for j in 1:length(x1)], linewidth=4, 
			color=:darkred)

	end
	fig
end

# ╔═╡ 85438f53-668d-4a1d-9767-7791102c3ee4
md" ### 5.2 Interpreting the logistic regression coefficients."

# ╔═╡ f24bd557-f10c-4873-ae59-6e418e996ce6
round(invlogit(-1.4 + 0.33*3); digits=2)

# ╔═╡ 36d9e0e7-355a-4e37-bdab-dc30c5b1f177
[round(-1.4 + 0.33 * i; digits=2) for i in 1:5]

# ╔═╡ 0d5894dc-5576-4962-986b-d776e2145abd
[round(invlogit(-1.4 + 0.33*i); digits=2) for i in 1:5]

# ╔═╡ 432d993f-e2c7-49c8-854f-ca80bef7f0fd
nes_ms

# ╔═╡ 15e3b592-e7de-4e13-b8aa-a6a6d71e5e5b
round.([summary_value(nes_ms, :beta, :mean) - 2summary_value(nes_ms, :beta, :std), summary_value(nes_ms, :beta, :mean) + 2summary_value(nes_ms, :beta, :std)]; digits=2)

# ╔═╡ 21fe1b1a-e9f4-49af-91e6-fafa33121526
"Predicted probability of supporting Bush Pr(ỹ₅)=$(round(invlogit(-1.4 + 0.33 * 5); digits=2))"

# ╔═╡ 365e0470-7697-4720-a397-dd6b829dde92
"Predicted probability of supporting Bush Pr(ỹ₁)=$(round(invlogit(-1.4 + 0.33 * 1); digits=2))"

# ╔═╡ 26d71001-8a17-4c66-9b61-622d90f5036c
function select_year(df::DataFrame, yr::Int)
	lr = DataFrame(year=df.year, income=Float64.(df.income), rvote=df.rvote, dvote=df.dvote)
	lr = filter(x -> !(x.year < yr || x.year > yr), lr)
	lr = filter(x -> !(x.dvote == 1 && x.rvote == 1), lr)
	lr = filter(x -> !(x.rvote == "NA" || x.dvote == "NA"), lr)
	lr.rvote = Meta.parse.(String.(lr.rvote))
	lr.dvote = Meta.parse.(String.(lr.dvote))
	lr = filter(x -> !(x.dvote == 0 && x.rvote == 0), lr)
	lrd = filter(x -> !(x.rvote == 1 && x.dvote == 0), lr)
	lrr = filter(x -> !(x.dvote == 1 && x.rvote == 0), lr)
	return lr
end

# ╔═╡ 3b5a3e9f-a47f-4b60-af52-c17ead4a3c29
let
	years = 1952:4:2000
	b_mean = Float64[]
	b_std = Float64[]
	for yr in years
		lr = select_year(nes, yr)
		fit_yr = dhmc_sample(PresVote(lr.income, lr.rvote), t_presvote)
		df = posterior_df(fit_yr)
		ms = model_summary(df, [:alpha, :beta])
		append!(b_mean, summary_value(ms, :beta, :mean))
		append!(b_std, summary_value(ms, :beta, :std))
	end
	f = Figure(;size = default_figure_resolution)
	ax = Axis(f[1, 1]; title="Figure 5.4", xlabel="Year", ylabel="Coefficient of income", xticks=(1952:4:2000, ["$i" for i in 1952:4:2000]))
	scatter!(years, b_mean; color=:darkred)
	for (ind, yr) in enumerate(years)
		lines!([yr, yr], [b_mean[ind]-b_std[ind], b_mean[ind]+b_std[ind]]; color=:gray)
	end
	hlines!(0.0; linestyle=:dot)
	f
end

# ╔═╡ 36f02b83-26ef-4b0d-b1ac-d41f574ae430
md" ### 5.3 Latent-data formulation."

# ╔═╡ 8cad6fcf-7d6b-5a91-8f5c-18bb3d883ae8
md"""
The logistic regression can be written with a continuous latent variable: `y = 1` when `z = α + β x + ϵ` is positive, where `ϵ` has a logistic distribution. There is no R script for this section. For a voter in income category 1, the probability of `z > 0` is `invlogit(-1.40 + 0.33) = 0.26`.

The logistic distribution is close to a normal distribution with standard deviation 1.6.
"""

# ╔═╡ 081c8343-a3ec-5e91-a1c8-700c7a4972c3
let
	f = Figure(; size=(1000, 400))
	ax1 = Axis(f[1, 1]; title="Logistic distribution, and normal(0, 1.6) (dashed)", xlabel="ϵ")
	lines!(ax1, -6:0.05:6, x -> pdf(Logistic(), x); color=:black)
	lines!(ax1, -6:0.05:6, x -> pdf(Normal(0, 1.6), x); color=:darkred, linestyle=:dash)
	ax2 = Axis(f[1, 2]; title="Latent variable z for income category 1", xlabel="z")
	d = Logistic(-1.40 + 0.33)
	band!(ax2, 0:0.05:6, zeros(121), pdf.(d, 0:0.05:6); color=:lightgray)
	lines!(ax2, -6:0.05:6, x -> pdf(d, x); color=:black)
	vlines!(ax2, 0; color=:gray)
	f
end

# ╔═╡ c2e1202c-71bd-54a0-a252-1a00d46d501e
(area_above_zero=round(ccdf(Logistic(-1.40 + 0.33), 0); digits=2), invlogit=round(invlogit(-1.40 + 0.33); digits=2))

# ╔═╡ d2df1e48-632e-46b6-a798-590879044f5f
md" ### 5.4 Building a logistic regression model: wells in Bangladesh."

# ╔═╡ 8b7b6c0a-021c-4ec3-8556-70f81132c30a
wells = CSV.read(arm_datadir("wells", "wells.csv"), DataFrame)

# ╔═╡ 6c6837c6-7eba-4ffb-ba77-e3d893a23dbb
wells_01_lm = glm(@formula(switch ~ 1 + dist), wells, Binomial(2.0), LogitLink())

# ╔═╡ a0b0577c-b60d-450c-90a0-b7d414a2c1e1
deviance(wells_01_lm)

# ╔═╡ c2a7909b-dfc1-4ae1-9a3e-cadfc7c866ed
wells_01_stan = "
data {
  int<lower=0> N;
  array[N] int<lower=0, upper=1> switched;
  vector[N] dist;
}
transformed data {
  matrix[N, 1] x = [dist']';
}
parameters {
  real alpha;
  vector[1] beta;
}
model {
  switched ~ bernoulli_logit_glm(x, alpha, beta);
}";

# ╔═╡ 9e66fd99-ce0d-59cd-b81b-cd90b5f52a25
begin
	struct Wells01
		switched::Vector{Int}
		dist::Vector{Float64}
	end

	(m::Wells01)(θ) = sum(logpdf.(BernoulliLogit.(θ.alpha .+ θ.beta[1] .* m.dist), m.switched))
end

# ╔═╡ 505dc381-959f-58e7-9cd7-a1976977a227
t_wells_01 = as((alpha=asℝ, beta=as(Vector, 1)))

# ╔═╡ 9bfa94e8-1bae-4379-a9af-a14a0a851edf
begin
	wells_01_fit = dhmc_sample(Wells01(wells.switch, wells.dist), t_wells_01)
	wells_01_df = posterior_df(wells_01_fit)
	wells_01_ms = model_summary(wells_01_df, [:alpha, Symbol("beta.1")])
	dhmc_summary(wells_01_fit)
end

# ╔═╡ a749aee0-e3f5-47e9-8f06-3763888f8729
wells_01_df

# ╔═╡ ba6efd56-a256-576c-b7a3-45d8de438f81
md" ###### Figure 5.8. Distance to the nearest safe well."

# ╔═╡ 29cadfd6-5bf8-5bec-a281-1d7b33eb541e
let
	f = Figure(; size=(800, 400))
	ax = Axis(f[1, 1]; xlabel="Distance (in meters) to the nearest safe well", ylabel="Households")
	hist!(ax, wells.dist; bins=0:10:350, color=:lightgray, strokewidth=1)
	f
end

# ╔═╡ 33423dbd-4f65-567b-afe5-6817e293a1ce
md"""
This Stan program is used for the logistic regressions in the rest of sections 5.4 to 5.7. The predictors enter as the matrix `X`, and `Q` and `R_inv` are its QR decomposition. That only makes the sampling faster: `a` and `b` are the intercept and the coefficients of the original predictors. There are no explicit priors, so all parameters have flat priors.
"""

# ╔═╡ e522dbed-1306-59ce-9c96-a98414a575e0
logit_stan = "
data {
	int<lower=1> N;
	int<lower=1> K;       // number of predictors, without the intercept
	matrix[N, K] X;
	array[N] int<lower=0, upper=1> y;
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
	y ~ bernoulli_logit_glm(Q, a_c, theta);
}
generated quantities {
	vector[K] b = R_inv * theta;
	real a = a_c - x_mean * b;
}";

# ╔═╡ 456edcd0-8300-5b99-8bba-100f1e8e10f3
begin
	struct Logit
		y::Vector{Int}
		Q::Matrix{Float64}
		R_inv::Matrix{Float64}
		x_mean::Vector{Float64}
	end

	# The `transformed data` block
	function Logit(y, X::AbstractMatrix)
		x_mean = vec(mean(X; dims=1))
		F = qr(X .- x_mean')
		s = sqrt(size(X, 1) - 1)
		Logit(y, Matrix(F.Q) .* s, inv(F.R ./ s), x_mean)
	end

	(m::Logit)(θ) = sum(logpdf.(BernoulliLogit.(θ.a_c .+ m.Q * θ.theta), m.y))
end

# ╔═╡ 59f67e12-8f7c-5761-abe6-40b463615e17
t_logit(K) = as((a_c=asℝ, theta=as(Vector, K)))

# ╔═╡ 0e9163f8-f92e-5ef9-8efc-98ffb4149fc3
# Sample the model of a logistic regression, with the same predictors and outcome.
# ReverseDiff is faster than the default ForwardDiff for this model.
function fit_logit(m)
	X = modelmatrix(m)[:, 2:end]
	dhmc_sample(Logit(response(m), X), t_logit(size(X, 2)); ad=:ReverseDiff)
end

# ╔═╡ 1a31eebd-6239-5522-9e7e-77278d695238
# The draws with `b` and `a`, the generated quantities of the Stan program
function logit_df(m, fit)
	(; R_inv, x_mean) = Logit(response(m), modelmatrix(m)[:, 2:end])
	posterior_df(fit) do θ
		b = R_inv * θ.theta
		(; b, a=θ.a_c - dot(x_mean, b))
	end
end

# ╔═╡ 6f87252c-27bd-5be6-8bc5-fb6f2900ee46
md" ##### Distance in units of 100 meters, which gives a coefficient that is easier to read."

# ╔═╡ e937c652-0bdd-5ebd-b29b-d3a7e96e99ec
d100_lm = glm(@formula(switch ~ dist100), wells, Binomial())

# ╔═╡ 46344f7e-3f9c-52d2-8eea-55969776010f
begin
	fit_d100 = fit_logit(d100_lm)
	post_d100 = logit_df(d100_lm, fit_d100)
	compare_estimates(d100_lm, post_d100; label="dhmc")
end

# ╔═╡ cbb2ae7f-6b27-5650-82a2-aa70cc7bfd2e
md" ###### Figure 5.9. The fitted model. The grey lines are 20 draws from the posterior distribution, and the data are jittered."

# ╔═╡ 1383c137-ce22-522d-a301-1bb3279bc3de
let
	Random.seed!(59)
	f = Figure(; size=(800, 450))
	ax = Axis(f[1, 1]; limits=(0, 350, 0, 1), xlabel="Distance (in meters) to nearest safe well", ylabel="Pr(switching)")
	scatter!(ax, wells.dist, jitter_binary.(wells.switch); color=:black, markersize=3)
	for r in eachrow(post_d100[1:200:4000, :])
		lines!(ax, 0:350, x -> invlogit(r.a + r["b.1"] * x / 100); color=:lightgray)
	end
	lines!(ax, 0:350, x -> invlogit(mean(post_d100.a) + mean(post_d100[!, "b.1"]) * x / 100); color=:darkred)
	f
end

# ╔═╡ 9a35a499-ec5f-5b55-a371-e1ce4f490ca8
md" ###### Figure 5.10. Arsenic levels of the unsafe wells."

# ╔═╡ 5d2a7a56-56f9-57b6-b333-6e6eac278bd8
let
	f = Figure(; size=(800, 400))
	ax = Axis(f[1, 1]; xlabel="Arsenic concentration in well water", ylabel="Households")
	hist!(ax, wells.arsenic; bins=0:0.25:10, color=:lightgray, strokewidth=1)
	f
end

# ╔═╡ 852e91bc-6d7c-5ff4-9097-1e962b2dbafe
md" ##### Adding the arsenic level."

# ╔═╡ 6b252c1f-29a6-5c6f-ba35-94fdafd81da1
d100_as_lm = glm(@formula(switch ~ dist100 + arsenic), wells, Binomial())

# ╔═╡ 8f2112bb-9b7f-586c-a71d-694fdadf0285
begin
	fit_d100_as = fit_logit(d100_as_lm)
	post_d100_as = logit_df(d100_as_lm, fit_d100_as)
	compare_estimates(d100_as_lm, post_d100_as; label="dhmc")
end

# ╔═╡ 0aa1cecc-38b4-587d-b481-5e0ad50d6199
# Posterior means of the intercept and the coefficients
post_means(post) = [mean(post[!, p]) for p in ["a"; filter(startswith("b."), names(post))]]

# ╔═╡ 59e34f9d-733c-5d57-ad69-0e1dfc801dc9
# Pr(switching) against distance (at two arsenic levels) and against arsenic (at two
# distances); `pr(d, as)` takes the distance in units of 100 meters
function plot_switching(pr)
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; limits=(0, 350, 0, 1), xlabel="Distance (in meters) to nearest safe well", ylabel="Pr(switching)")
	scatter!(ax1, wells.dist, jitter_binary.(wells.switch); color=:gray, markersize=3)
	for (as, color) in ((0.5, :darkblue), (1.0, :darkred))
		lines!(ax1, 0:350, x -> pr(x / 100, as); color, linewidth=2, label="As = $as")
	end
	axislegend(ax1)
	ax2 = Axis(f[1, 2]; limits=(0, 10, 0, 1), xlabel="Arsenic concentration in well water", ylabel="Pr(switching)")
	scatter!(ax2, wells.arsenic, jitter_binary.(wells.switch); color=:gray, markersize=3)
	for (d, color) in ((0, :darkblue), (50, :darkred))
		lines!(ax2, 0.5:0.05:10, x -> pr(d / 100, x); color, linewidth=2, label="dist = $d")
	end
	axislegend(ax2; position=:rc)
	f
end

# ╔═╡ 0e94940a-6f6a-5f55-bb3f-9f4260c83c67
md" ###### Figure 5.11."

# ╔═╡ d3903f7a-e394-56a0-8fd4-aea853cbed0b
let
	a, b_d, b_as = post_means(post_d100_as)
	plot_switching((d, as) -> invlogit(a + b_d * d + b_as * as))
end

# ╔═╡ 805c3a02-2852-5f1f-bb94-f038e6ab1e22
md" ### 5.5 Logistic regression with interactions."

# ╔═╡ 9407b972-30db-5357-bba2-da79449ab641
inter_lm = glm(@formula(switch ~ dist100 + arsenic + dist100 & arsenic), wells, Binomial())

# ╔═╡ 0f66b453-9c39-5f40-9c71-eb724b1d4b81
begin
	fit_inter = fit_logit(inter_lm)
	post_inter = logit_df(inter_lm, fit_inter)
	compare_estimates(inter_lm, post_inter; label="dhmc")
end

# ╔═╡ 65647915-8bbd-5e52-b46c-95c92b013b7a
md" ##### Centering the inputs makes the main effects easier to read: each is the slope at the average of the other input."

# ╔═╡ 609f6bc7-bd6d-5d26-8c5d-a0483b64b3b7
begin
	wells.c_dist100 = wells.dist100 .- mean(wells.dist100)
	wells.c_arsenic = wells.arsenic .- mean(wells.arsenic)
	wells.educ4 = wells.educ ./ 4
	wells.c_educ4 = wells.educ4 .- mean(wells.educ4)
	wells.log_arsenic = log.(wells.arsenic)
	wells.c_log_arsenic = wells.log_arsenic .- mean(wells.log_arsenic)
	wells
end

# ╔═╡ f52f6396-a397-54cf-b86a-a6af5ea0a4f6
inter_c_lm = glm(@formula(switch ~ c_dist100 + c_arsenic + c_dist100 & c_arsenic), wells, Binomial())

# ╔═╡ adf6580d-5486-54e5-9c95-f3103c792088
begin
	fit_inter_c = fit_logit(inter_c_lm)
	post_inter_c = logit_df(inter_c_lm, fit_inter_c)
	compare_estimates(inter_c_lm, post_inter_c; label="dhmc")
end

# ╔═╡ 4d4abb1f-a122-5136-aa62-1354fd702d83
md" ###### Figure 5.12. The lines are not parallel on the logit scale: they cross at a distance of about 300 meters."

# ╔═╡ 16d07799-3df5-50ab-a228-8f05acc9061b
let
	a, b_d, b_as, b_d_as = post_means(post_inter)
	plot_switching((d, as) -> invlogit(a + b_d * d + b_as * as + b_d_as * d * as))
end

# ╔═╡ 09572948-11e3-56d4-bbee-99b40aa89d01
md" ##### Adding social predictors: membership of community associations, and education (in units of 4 years)."

# ╔═╡ 52374175-dae6-54b4-9fbb-5d58290d8e52
assoc_lm = glm(@formula(switch ~ c_dist100 + c_arsenic + c_dist100 & c_arsenic + assoc + educ4), wells, Binomial())

# ╔═╡ e5667657-9bf0-57ec-a834-a01dc60b4cdc
begin
	fit_assoc = fit_logit(assoc_lm)
	post_assoc = logit_df(assoc_lm, fit_assoc)
	compare_estimates(assoc_lm, post_assoc; label="dhmc")
end

# ╔═╡ 092b5817-7f91-5a8f-8810-03c7cfa8feaf
md"The coefficient of `assoc` is small, has an unexpected sign and is not clearly different from zero, so it is left out."

# ╔═╡ dd956b30-7025-5b92-b60a-f5f3465bcef6
educ_lm = glm(@formula(switch ~ c_dist100 + c_arsenic + c_dist100 & c_arsenic + educ4), wells, Binomial())

# ╔═╡ fe381a81-36d5-5c6e-ae5f-e36a25451c95
begin
	fit_educ = fit_logit(educ_lm)
	post_educ = logit_df(educ_lm, fit_educ)
	compare_estimates(educ_lm, post_educ; label="dhmc")
end

# ╔═╡ 7dda2390-459e-5e40-8ee1-46cbab62769b
md" ##### Adding further interactions."

# ╔═╡ a9cc0047-20c3-5459-baab-e246da7c8f1d
educ_inter_lm = glm(@formula(switch ~ c_dist100 + c_arsenic + c_educ4 + c_dist100 & c_arsenic + c_dist100 & c_educ4 + c_arsenic & c_educ4), wells, Binomial())

# ╔═╡ af381871-1058-57e6-8190-d955cb3492a2
begin
	fit_educ_inter = fit_logit(educ_inter_lm)
	post_educ_inter = logit_df(educ_inter_lm, fit_educ_inter)
	compare_estimates(educ_inter_lm, post_educ_inter; label="dhmc")
end

# ╔═╡ c6117cec-ceda-599b-a00e-8bcf00da87c2
md" ### 5.6 Evaluating, checking, and comparing fitted logistic regressions."

# ╔═╡ 28dcc838-aa87-521e-8e7c-e2f9e0452e63
# Posterior mean of Pr(switching) for each household
function predicted_pr(m, post)
	X = modelmatrix(m)
	pars = ["a"; ["b.$i" for i in 1:(size(X, 2) - 1)]]
	vec(mean(invlogit.(X * Matrix(post[1:4:end, pars])'); dims=2))
end

# ╔═╡ 1cb65fbb-6a67-530a-b836-910cd53358da
function plot_binned(ax, x, resid)
	b = binned_residuals(x, resid; nbins=40)
	hlines!(ax, 0; color=:gray)
	lines!(ax, b.xbar, b.se2; color=:gray)
	lines!(ax, b.xbar, -b.se2; color=:gray)
	scatter!(ax, b.xbar, b.ybar; color=:black, markersize=7)
end

# ╔═╡ 742ea06c-27fe-583b-9a18-6832cc19c864
md" ###### Figure 5.13. A plot of the residuals of the last model is hard to read; averages of the residuals in 40 bins show more. The grey lines are two standard errors from zero."

# ╔═╡ 54d9a25d-cf8e-5f7a-9fdb-263e66c10520
begin
	pr_educ_inter = predicted_pr(educ_inter_lm, post_educ_inter)
	resid_educ_inter = wells.switch .- pr_educ_inter
	let
		f = Figure(; size=default_figure_resolution)
		ax1 = Axis(f[1, 1]; title="Residual plot", xlabel="Estimated Pr(switching)", ylabel="Observed - estimated")
		hlines!(ax1, 0; color=:gray)
		scatter!(ax1, pr_educ_inter, resid_educ_inter; color=:black, markersize=3)
		ax2 = Axis(f[1, 2]; title="Binned residual plot", xlabel="Estimated Pr(switching)", ylabel="Average residual")
		plot_binned(ax2, pr_educ_inter, resid_educ_inter)
		f
	end
end

# ╔═╡ 00a033dd-5958-582f-9756-a8cd220374ef
md" ###### Figure 5.14. Binned residuals against two inputs. The arsenic plot has a pattern: the residuals are negative at the lowest levels, positive in the middle and negative again at the highest."

# ╔═╡ a90850a4-a585-595f-b977-9a32d5f62273
let
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; xlabel="Distance to nearest safe well", ylabel="Average residual")
	plot_binned(ax1, wells.dist, resid_educ_inter)
	ax2 = Axis(f[1, 2]; xlabel="Arsenic level", ylabel="Average residual")
	plot_binned(ax2, wells.arsenic, resid_educ_inter)
	f
end

# ╔═╡ f9660041-d5a9-5a9a-9cbb-221ea8c4c7ff
md" ##### The logarithm of arsenic instead."

# ╔═╡ 3f199fb2-63e5-58e4-bdf5-bb5565f0047c
log_as_lm = glm(@formula(switch ~ c_dist100 + c_log_arsenic + c_educ4 + c_dist100 & c_log_arsenic + c_dist100 & c_educ4 + c_log_arsenic & c_educ4), wells, Binomial())

# ╔═╡ 3d2d63cc-88a2-59af-bc48-aae6730fcac1
begin
	fit_log_as = fit_logit(log_as_lm)
	post_log_as = logit_df(log_as_lm, fit_log_as)
	compare_estimates(log_as_lm, post_log_as; label="dhmc")
end

# ╔═╡ e05d4ebb-a04d-55a6-94a2-99fa4193c00f
md" ###### Figure 5.15. The model on the log scale at average education, and its binned residuals."

# ╔═╡ ce657c9e-5a31-58ac-ba85-77108dadbb84
begin
	pr_log_as = predicted_pr(log_as_lm, post_log_as)
	let
		f = Figure(; size=default_figure_resolution)
		b = post_means(post_log_as)
		ax1 = Axis(f[1, 1]; limits=(0, 10, 0, 1), xlabel="Arsenic concentration in well water", ylabel="Pr(switching)")
		scatter!(ax1, wells.arsenic, jitter_binary.(wells.switch); color=:gray, markersize=3)
		for (dist, color) in ((0, :darkblue), (50, :darkred))
			d = dist / 100 - mean(wells.dist100)
			las = log.(0.5:0.05:10) .- mean(wells.log_arsenic)
			pr = @. invlogit(b[1] + b[2] * d + b[3] * las + b[5] * d * las)
			lines!(ax1, 0.5:0.05:10, pr; color, linewidth=2, label="dist = $dist")
		end
		axislegend(ax1; position=:rc)
		ax2 = Axis(f[1, 2]; title="Model with log(arsenic)", xlabel="Arsenic level", ylabel="Average residual")
		plot_binned(ax2, wells.arsenic, wells.switch .- pr_log_as)
		f
	end
end

# ╔═╡ 4554bd80-442a-56e6-ac0f-d2ec55545e21
md" ##### Error rates: the share of households for which the more likely outcome is not what happened. The null model predicts that everyone switches."

# ╔═╡ 3904ae42-fe0f-5e8d-a536-335541036403
let
	error_rate(pr) = round(mean((pr .> 0.5) .!= (wells.switch .== 1)); digits=3)
	(arsenic=error_rate(pr_educ_inter), log_arsenic=error_rate(pr_log_as), null=round(1 - mean(wells.switch); digits=3))
end

# ╔═╡ 47be44ba-a46f-5165-bbe0-cbd5009f532d
md" ### 5.7 Average predictive comparisons on the probability scale."

# ╔═╡ 93ee752d-566d-550c-82cb-3b4e164b855d
avg_lm = glm(@formula(switch ~ dist100 + arsenic + educ4), wells, Binomial())

# ╔═╡ 763b3827-5891-52f7-9a19-9a2d1eb0e60b
begin
	fit_avg = fit_logit(avg_lm)
	post_avg = logit_df(avg_lm, fit_avg)
	compare_estimates(avg_lm, post_avg; label="dhmc")
end

# ╔═╡ 3b1b08bc-6b38-5da3-bd90-07c3896127b2
# Average difference in Pr(switching) when input `v` changes from `lo` to `hi` and the other
# inputs keep their observed values: posterior mean and standard deviation
function avg_difference(m, post, v, lo, hi)
	pars = ["a"; ["b.$i" for i in 1:(length(coef(m)) - 1)]]
	function X(value)
		df = copy(wells)
		df[!, v] .= float(value)
		modelcols(formula(m).rhs, df)
	end
	B = Matrix(post[1:4:end, pars])'
	delta = vec(mean(invlogit.(X(hi) * B) .- invlogit.(X(lo) * B); dims=1))
	(mean=round(mean(delta); digits=3), sd=round(std(delta); digits=3))
end

# ╔═╡ 558b54ac-607a-53d2-a650-d3994b2cc8c9
md"Households 100 meters from the nearest safe well compared with those next to one, an arsenic level of 1.0 compared with 0.5, and 12 years of education compared with none:"

# ╔═╡ 058e9775-921e-5bb2-b4c8-534da68c3f3c
DataFrame(map([(:dist100, 0, 1), (:arsenic, 0.5, 1), (:educ4, 0, 3)]) do (v, lo, hi)
	(input=v, lo=lo, hi=hi, avg_difference(avg_lm, post_avg, v, lo, hi)...)
end)

# ╔═╡ 07804b69-313d-5340-b300-06805537e917
md" ##### With an interaction, for distance."

# ╔═╡ 86a87af5-2583-5cc5-8ac9-4dde94958ea5
avg_inter_lm = glm(@formula(switch ~ dist100 + arsenic + educ4 + dist100 & arsenic), wells, Binomial())

# ╔═╡ 972b3397-db55-5e73-8f12-212206576673
begin
	fit_avg_inter = fit_logit(avg_inter_lm)
	post_avg_inter = logit_df(avg_inter_lm, fit_avg_inter)
	compare_estimates(avg_inter_lm, post_avg_inter; label="dhmc")
end

# ╔═╡ 4b2fa91b-d9c7-57b0-b9f1-a29a5f48abe4
avg_difference(avg_inter_lm, post_avg_inter, :dist100, 0, 1)

# ╔═╡ cd4adfab-5c74-5c3f-b258-bda44e68e0a5
md" ### 5.8 Identifiability and separation."

# ╔═╡ 508ee04b-efe3-5d60-8900-3fc64c391a23
md"The outcome is 1 exactly when `x` is above 2, so `x` predicts it perfectly. The likelihood then keeps increasing with the slope and has no maximum. R's `glm` stops at some large slope, with a warning."

# ╔═╡ a88af0da-21c2-59c1-8dd5-9def012a9874
begin
	Random.seed!(58)
	x_sep = rand(Normal(1, 2), 60)
	y_sep = Int.(x_sep .>= 2)
	# Halfway between the largest x with y = 0 and the smallest with y = 1
	threshold = (maximum(x_sep[y_sep .== 0]) + minimum(x_sep[y_sep .== 1])) / 2
	map([1, 5, 25, 125, 625]) do slope
		eta = slope .* (x_sep .- threshold)
		(slope=slope, log_likelihood=sum(@. ifelse(y_sep == 1, -log1pexp(-eta), -log1pexp(eta))))
	end |> DataFrame
end

# ╔═╡ 65dc29b9-8c54-5c07-a48a-1f873c4ea0d5
md"With flat priors the posterior distribution is not proper either, and a sampler can't handle it. Weak priors solve this. Here the coefficients have `normal(0, 2.5)` priors:"

# ╔═╡ c20f0a96-905e-597f-ac30-6752dd9c343a
logit_prior_stan = "
data {
	int<lower=1> N;
	int<lower=1> K;
	matrix[N, K] X;
	array[N] int<lower=0, upper=1> y;
}
parameters {
	real a;
	vector[K] b;
}
model {
	a ~ normal(0, 10);
	b ~ normal(0, 2.5);
	y ~ bernoulli_logit_glm(X, a, b);
}";

# ╔═╡ 3d2b6aaa-4814-5c3d-893e-7d22310f6edc
begin
	struct LogitPrior
		X::Matrix{Float64}
		y::Vector{Int}
	end

	function (m::LogitPrior)(θ)
		(; a, b) = θ
		logpdf(Normal(0, 10), a) + sum(logpdf.(Normal(0, 2.5), b)) +
			sum(logpdf.(BernoulliLogit.(a .+ m.X * b), m.y))
	end
end

# ╔═╡ f3c843ff-cf58-5342-92ba-5a65095e0e4e
t_logit_prior(K) = as((a=asℝ, b=as(Vector, K)))

# ╔═╡ a809650f-0db1-5146-b00f-53422478bade
begin
	fit_sep = dhmc_sample(LogitPrior(reshape(x_sep, :, 1), y_sep), t_logit_prior(1))
	post_sep = posterior_df(fit_sep)
	dhmc_summary(fit_sep)
end

# ╔═╡ 75ba3ad9-4ccd-5d24-9518-069dd2beb8ca
let
	f = Figure(; size=(800, 400))
	ax = Axis(f[1, 1]; limits=(-6, 6, -0.05, 1.05), xlabel="x", ylabel="y")
	scatter!(ax, x_sep, y_sep; color=:black)
	for r in eachrow(post_sep[1:200:4000, :])
		lines!(ax, -6:0.05:6, x -> invlogit(r.a + r["b.1"] * x); color=:lightgray)
	end
	lines!(ax, -6:0.05:6, x -> mean(invlogit.(post_sep.a .+ post_sep[!, "b.1"] .* x)); color=:darkred)
	f
end

# ╔═╡ fa3702c8-52b8-5868-8b11-b056ee10e9f9
md" ### Exercise 5.11."

# ╔═╡ 02a4d2bd-93ed-5dc1-b305-f06963e4bbdd
md"Separation in real data: vote choice given sex, race and income in four elections. In 1964 none of the black respondents in the survey supported the Republican candidate. The `glm` coefficient of `black` then has no maximum: the estimate for 1964 is a large negative number that depends on when the algorithm stops, with an enormous standard error. With the `normal(0, 2.5)` priors the posterior mean is large but finite."

# ╔═╡ 2ead7856-893b-58ad-afe8-74c54c802f35
begin
	nes_511 = let
		df = CSV.read(arm_datadir("nes", "nes.csv"), DataFrame; missingstring="NA")
		df = dropmissing(df[!, [:year, :presvote, :female, :black, :income]])
		df = df[df.presvote .∈ Ref((1, 2)), :]
		df.rvote = Int.(df.presvote .== 2)
		df
	end
	combine(groupby(nes_511[nes_511.year .∈ Ref(1960:4:1972), :], [:year, :black]), nrow => :n, :rvote => sum => :rvotes)
end

# ╔═╡ aad5fc52-4142-5cda-9527-cf23681fe52b
begin
	black_lm = Dict(yr => glm(@formula(rvote ~ female + black + income), nes_511[nes_511.year .== yr, :], Binomial()) for yr in 1960:4:1972)
	black_fits = Dict(yr => begin
		X = modelmatrix(m)[:, 2:end]
		dhmc_sample(LogitPrior(X, response(m)), t_logit_prior(3))
	end for (yr, m) in black_lm)
	reduce(vcat, map(1960:4:1972) do yr
		insertcols!(compare_estimates(black_lm[yr], posterior_df(black_fits[yr]); label="dhmc"), 1, :year => yr)
	end)
end

# ╔═╡ c12f66b7-bbf5-4f5d-bf02-98ddcceec483
md" ### Appendix A: Comparing models."

# ╔═╡ e02787f9-c8a8-4d6a-bba4-2e2c1238db75
wells_a_stan = "
data {
	int<lower=0> N;                   // Number of data ponts
	int<lower=0> P;                   // Number of predictors (including intercept)
	matrix[N, P] X;                   // Predictors
	array[N] int<lower=0, upper=1> y; //Binary outcome
}
parameters {
	vector[P] beta;
}
model {
	beta ~ normal(0, 1);
	y ~ bernoulli_logit(X * beta);
}
generated quantities {
	vector[N] log_lik;
	for (n in 1:N) {
		log_lik[n] = bernoulli_logit_lpmf(y[n] | X[n] * beta);
	}
}";

# ╔═╡ f3a3f496-a09c-561e-92bd-4c082318af1d
begin
	struct WellsA
		X::Matrix{Float64}
		y::Vector{Int}
	end

	# The log likelihood of each household: `log_lik` in the Stan program
	log_lik_terms(m::WellsA, θ) = logpdf.(BernoulliLogit.(m.X * θ.beta), m.y)

	(m::WellsA)(θ) = sum(logpdf.(Normal(0, 1), θ.beta)) + sum(log_lik_terms(m, θ))
end

# ╔═╡ 36accf11-ec74-5035-85b8-cccc98cfe60f
t_wells_a = as((; beta=as(Vector, 3)))

# ╔═╡ a63d3ef8-be51-421f-820f-203b6096e09a
begin
	wells_a = WellsA([ones(nrow(wells)) wells.dist100 wells.arsenic], wells.switch)
	wells_a_fit = dhmc_sample(wells_a, t_wells_a)
	dhmc_summary(wells_a_fit)
end

# ╔═╡ 88d4a195-9d7a-4335-8742-84f03b7e53eb
wells_a_df = posterior_df(wells_a_fit)

# ╔═╡ eabc2a95-9ad6-4a8f-9df3-050612893b1f
beta = Matrix(wells_a_df)

# ╔═╡ 50b08d0f-a9fe-44f0-bb13-dd187fe8d121
log_lik = loglik(θ -> log_lik_terms(wells_a, θ), wells_a_fit)

# ╔═╡ 15a4591f-a7a8-4e2a-8cbc-dfe0d0add687
size(log_lik)

# ╔═╡ d0532199-1ef4-4f42-9535-d9df253ce35d
waic(log_lik)

# ╔═╡ c4d1ee58-cf18-4518-bb6f-c2397a3a1830
begin
	loo, loos, pk = psisloo(log_lik)
	loo
end

# ╔═╡ ccdebb27-95ab-4664-b9f3-51c8bef63cc5
loos

# ╔═╡ 60466c98-8794-4790-92f1-6076c150364c
sum(loos)

# ╔═╡ ed04eef5-1f20-472f-8f0a-690b0d7749f1
pk

# ╔═╡ d21a88f3-5665-4a76-91ac-80408a9abe49
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="PSIS diagnostic plot")
	scatter!(pk)
	hlines!([0.5, 0.7]; color=[:darkred, :darkblue])
	f
end

# ╔═╡ b282b31c-ff82-4dd6-b3c8-fe6dc88745a8
pk_qualify(pk)

# ╔═╡ 924b5c4f-7eda-4c0b-b036-301ffeeb4317
begin
	wells_la = WellsA([ones(nrow(wells)) wells.dist100 log.(wells.arsenic)], wells.switch)
	wells_la_fit = dhmc_sample(wells_la, t_wells_a)
	dhmc_summary(wells_la_fit)
end

# ╔═╡ ea459aea-0280-40a9-8fb3-4a0803c63be8
waic(loglik(θ -> log_lik_terms(wells_la, θ), wells_la_fit))

# ╔═╡ ebdac8fb-a112-5d20-8939-2d3184d240f2
md" ### Comparison with Stan."

# ╔═╡ 3c87771b-63dc-5b0f-b200-247fb2025d90
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ 2789b935-f3a0-5957-8d54-8172d9f31737
stan_results = if compare_stan
	nes_res = compare_with_stan("rvote ~ income, 1992", stan01,
		(N=nrow(lr), x=lr.income, y=lr.rvote), nes_df)
	wells_res = compare_with_stan("switch ~ dist", wells_01_stan,
		(N=nrow(wells), dist=wells.dist, switched=wells.switch), wells_01_df)
	# `theta` is left out: its sign depends on the QR decomposition
	logit_sm = StanModel("logit", logit_stan)
	logit_res = map([
		"d100" => (d100_lm, post_d100),
		"d100_as" => (d100_as_lm, post_d100_as),
		"inter" => (inter_lm, post_inter),
		"inter_c" => (inter_c_lm, post_inter_c),
		"assoc" => (assoc_lm, post_assoc),
		"educ" => (educ_lm, post_educ),
		"educ_inter" => (educ_inter_lm, post_educ_inter),
		"log_as" => (log_as_lm, post_log_as),
		"avg" => (avg_lm, post_avg),
		"avg_inter" => (avg_inter_lm, post_avg_inter),
	]) do (name, (m, post))
		X = modelmatrix(m)[:, 2:end]
		compare_with_stan(name, logit_sm, (N=size(X, 1), K=size(X, 2), X=X, y=Int.(response(m))), post; params=[:a, :b])
	end
	sep_res = compare_with_stan("separation", logit_prior_stan,
		(N=60, K=1, X=reshape(x_sep, :, 1), y=y_sep), post_sep)
	black_res = map(1960:4:1972) do yr
		X = modelmatrix(black_lm[yr])[:, 2:end]
		compare_with_stan("exercise 5.11, $yr", sep_res.model,
			(N=size(X, 1), K=3, X=X, y=Int.(response(black_lm[yr]))), posterior_df(black_fits[yr]))
	end
	a_res = compare_with_stan("appendix", wells_a_stan,
		(X=wells_a.X, y=wells_a.y, N=nrow(wells), P=3), wells_a_df; params=[:beta])
	la_res = compare_with_stan("appendix, log(arsenic)", a_res.model,
		(X=wells_la.X, y=wells_la.y, N=nrow(wells), P=3), posterior_df(wells_la_fit); params=[:beta])
	[nes_res; wells_res; logit_res; sep_res; black_res; a_res; la_res]
end;

# ╔═╡ ff7b50d7-3919-5a35-9fe1-eb814072404b
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ e5c831e4-dfdf-595f-84fb-ba813d6611e8
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ eb3ecc85-309a-5997-89e7-6f6e721a40ae
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─eb7ea04a-da52-4e69-ac3e-87dc7f014652
# ╟─cf39df58-3371-4535-88e4-f3f6c0404500
# ╠═0616ece8-ccf8-4281-bfed-9c1192edf88e
# ╟─4755dab0-d228-41d3-934a-56f2863a5652
# ╠═5084b8f0-65ac-4704-b1fc-2a9008132bd7
# ╠═d7753cf6-7452-421a-a3ec-76e07646f808
# ╠═550371ad-d411-4e66-9d63-7329322c6ea1
# ╟─45c2cc20-99de-52a8-baf0-7b8b9d610de3
# ╠═d58bd4e8-e6a1-5b14-9f93-3d14338c94dc
# ╠═fa79c489-2bd8-5540-a170-6e283f66340b
# ╠═0391fc17-09b7-47d7-b799-6dc6de13e82b
# ╠═ff959f21-c153-45b5-b0f5-10dd33e361ef
# ╠═ebdcdfaa-4f80-4143-b322-9b4869ed63e0
# ╠═14d10efd-9877-439d-bdb7-d6ca4bfa31f1
# ╠═9716541d-b8a0-40f8-864e-998307a6538c
# ╠═9d96ce6f-e39a-48a9-a8cc-519f236e6e94
# ╠═c5cf5bb3-c592-446f-89ea-47de31b50d6d
# ╠═057d0272-6bd5-4157-842d-f3f9527d937f
# ╠═0566ccb6-abd6-4236-8d8c-53d2cb0dd106
# ╠═8938b5a8-88a7-400e-bf1f-e238d6215d1a
# ╠═241ecb94-3e40-4956-9a4c-da9dd2f011c2
# ╠═482f1759-d9d5-40ac-9eac-664ad600180f
# ╠═ea229fa3-a0bd-421f-928f-6e52f5cf8fab
# ╠═1cc0814b-ba60-48bf-9257-520adf279484
# ╠═cd0b637d-a08a-467d-8b01-04681ca3d63d
# ╠═3f08cc02-f0c2-4462-b123-860c919adc08
# ╠═a90b80ce-2109-4c97-a726-cf5f269f1cb6
# ╠═f426c57d-174c-4c90-a525-ea6e7007f3cf
# ╠═30b47ea0-d990-5dfe-8b08-6207afce7f60
# ╠═9735ffb8-d16d-5882-ba8c-2b1abab1a387
# ╠═c778d877-5e1a-4830-a038-969c1589fff5
# ╠═6377f893-f9a4-49a3-a778-9d3f4138b008
# ╟─85438f53-668d-4a1d-9767-7791102c3ee4
# ╠═f24bd557-f10c-4873-ae59-6e418e996ce6
# ╠═36d9e0e7-355a-4e37-bdab-dc30c5b1f177
# ╠═0d5894dc-5576-4962-986b-d776e2145abd
# ╠═432d993f-e2c7-49c8-854f-ca80bef7f0fd
# ╠═15e3b592-e7de-4e13-b8aa-a6a6d71e5e5b
# ╠═21fe1b1a-e9f4-49af-91e6-fafa33121526
# ╠═365e0470-7697-4720-a397-dd6b829dde92
# ╠═26d71001-8a17-4c66-9b61-622d90f5036c
# ╠═3b5a3e9f-a47f-4b60-af52-c17ead4a3c29
# ╟─36f02b83-26ef-4b0d-b1ac-d41f574ae430
# ╟─8cad6fcf-7d6b-5a91-8f5c-18bb3d883ae8
# ╠═081c8343-a3ec-5e91-a1c8-700c7a4972c3
# ╠═c2e1202c-71bd-54a0-a252-1a00d46d501e
# ╟─d2df1e48-632e-46b6-a798-590879044f5f
# ╠═8b7b6c0a-021c-4ec3-8556-70f81132c30a
# ╠═6c6837c6-7eba-4ffb-ba77-e3d893a23dbb
# ╠═a0b0577c-b60d-450c-90a0-b7d414a2c1e1
# ╠═c2a7909b-dfc1-4ae1-9a3e-cadfc7c866ed
# ╠═9e66fd99-ce0d-59cd-b81b-cd90b5f52a25
# ╠═505dc381-959f-58e7-9cd7-a1976977a227
# ╠═9bfa94e8-1bae-4379-a9af-a14a0a851edf
# ╠═a749aee0-e3f5-47e9-8f06-3763888f8729
# ╟─ba6efd56-a256-576c-b7a3-45d8de438f81
# ╠═29cadfd6-5bf8-5bec-a281-1d7b33eb541e
# ╟─33423dbd-4f65-567b-afe5-6817e293a1ce
# ╠═e522dbed-1306-59ce-9c96-a98414a575e0
# ╠═456edcd0-8300-5b99-8bba-100f1e8e10f3
# ╠═59f67e12-8f7c-5761-abe6-40b463615e17
# ╠═0e9163f8-f92e-5ef9-8efc-98ffb4149fc3
# ╠═1a31eebd-6239-5522-9e7e-77278d695238
# ╟─6f87252c-27bd-5be6-8bc5-fb6f2900ee46
# ╠═e937c652-0bdd-5ebd-b29b-d3a7e96e99ec
# ╠═46344f7e-3f9c-52d2-8eea-55969776010f
# ╟─cbb2ae7f-6b27-5650-82a2-aa70cc7bfd2e
# ╠═1383c137-ce22-522d-a301-1bb3279bc3de
# ╟─9a35a499-ec5f-5b55-a371-e1ce4f490ca8
# ╠═5d2a7a56-56f9-57b6-b333-6e6eac278bd8
# ╟─852e91bc-6d7c-5ff4-9097-1e962b2dbafe
# ╠═6b252c1f-29a6-5c6f-ba35-94fdafd81da1
# ╠═8f2112bb-9b7f-586c-a71d-694fdadf0285
# ╠═0aa1cecc-38b4-587d-b481-5e0ad50d6199
# ╠═59e34f9d-733c-5d57-ad69-0e1dfc801dc9
# ╟─0e94940a-6f6a-5f55-bb3f-9f4260c83c67
# ╠═d3903f7a-e394-56a0-8fd4-aea853cbed0b
# ╟─805c3a02-2852-5f1f-bb94-f038e6ab1e22
# ╠═9407b972-30db-5357-bba2-da79449ab641
# ╠═0f66b453-9c39-5f40-9c71-eb724b1d4b81
# ╟─65647915-8bbd-5e52-b46c-95c92b013b7a
# ╠═609f6bc7-bd6d-5d26-8c5d-a0483b64b3b7
# ╠═f52f6396-a397-54cf-b86a-a6af5ea0a4f6
# ╠═adf6580d-5486-54e5-9c95-f3103c792088
# ╟─4d4abb1f-a122-5136-aa62-1354fd702d83
# ╠═16d07799-3df5-50ab-a228-8f05acc9061b
# ╟─09572948-11e3-56d4-bbee-99b40aa89d01
# ╠═52374175-dae6-54b4-9fbb-5d58290d8e52
# ╠═e5667657-9bf0-57ec-a834-a01dc60b4cdc
# ╟─092b5817-7f91-5a8f-8810-03c7cfa8feaf
# ╠═dd956b30-7025-5b92-b60a-f5f3465bcef6
# ╠═fe381a81-36d5-5c6e-ae5f-e36a25451c95
# ╟─7dda2390-459e-5e40-8ee1-46cbab62769b
# ╠═a9cc0047-20c3-5459-baab-e246da7c8f1d
# ╠═af381871-1058-57e6-8190-d955cb3492a2
# ╟─c6117cec-ceda-599b-a00e-8bcf00da87c2
# ╠═28dcc838-aa87-521e-8e7c-e2f9e0452e63
# ╠═1cb65fbb-6a67-530a-b836-910cd53358da
# ╟─742ea06c-27fe-583b-9a18-6832cc19c864
# ╠═54d9a25d-cf8e-5f7a-9fdb-263e66c10520
# ╟─00a033dd-5958-582f-9756-a8cd220374ef
# ╠═a90850a4-a585-595f-b977-9a32d5f62273
# ╟─f9660041-d5a9-5a9a-9cbb-221ea8c4c7ff
# ╠═3f199fb2-63e5-58e4-bdf5-bb5565f0047c
# ╠═3d2d63cc-88a2-59af-bc48-aae6730fcac1
# ╟─e05d4ebb-a04d-55a6-94a2-99fa4193c00f
# ╠═ce657c9e-5a31-58ac-ba85-77108dadbb84
# ╟─4554bd80-442a-56e6-ac0f-d2ec55545e21
# ╠═3904ae42-fe0f-5e8d-a536-335541036403
# ╟─47be44ba-a46f-5165-bbe0-cbd5009f532d
# ╠═93ee752d-566d-550c-82cb-3b4e164b855d
# ╠═763b3827-5891-52f7-9a19-9a2d1eb0e60b
# ╠═3b1b08bc-6b38-5da3-bd90-07c3896127b2
# ╟─558b54ac-607a-53d2-a650-d3994b2cc8c9
# ╠═058e9775-921e-5bb2-b4c8-534da68c3f3c
# ╟─07804b69-313d-5340-b300-06805537e917
# ╠═86a87af5-2583-5cc5-8ac9-4dde94958ea5
# ╠═972b3397-db55-5e73-8f12-212206576673
# ╠═4b2fa91b-d9c7-57b0-b9f1-a29a5f48abe4
# ╟─cd4adfab-5c74-5c3f-b258-bda44e68e0a5
# ╟─508ee04b-efe3-5d60-8900-3fc64c391a23
# ╠═a88af0da-21c2-59c1-8dd5-9def012a9874
# ╟─65dc29b9-8c54-5c07-a48a-1f873c4ea0d5
# ╠═c20f0a96-905e-597f-ac30-6752dd9c343a
# ╠═3d2b6aaa-4814-5c3d-893e-7d22310f6edc
# ╠═f3c843ff-cf58-5342-92ba-5a65095e0e4e
# ╠═a809650f-0db1-5146-b00f-53422478bade
# ╠═75ba3ad9-4ccd-5d24-9518-069dd2beb8ca
# ╟─fa3702c8-52b8-5868-8b11-b056ee10e9f9
# ╟─02a4d2bd-93ed-5dc1-b305-f06963e4bbdd
# ╠═2ead7856-893b-58ad-afe8-74c54c802f35
# ╠═aad5fc52-4142-5cda-9527-cf23681fe52b
# ╠═c12f66b7-bbf5-4f5d-bf02-98ddcceec483
# ╠═e02787f9-c8a8-4d6a-bba4-2e2c1238db75
# ╠═f3a3f496-a09c-561e-92bd-4c082318af1d
# ╠═36accf11-ec74-5035-85b8-cccc98cfe60f
# ╠═a63d3ef8-be51-421f-820f-203b6096e09a
# ╠═88d4a195-9d7a-4335-8742-84f03b7e53eb
# ╠═eabc2a95-9ad6-4a8f-9df3-050612893b1f
# ╠═50b08d0f-a9fe-44f0-bb13-dd187fe8d121
# ╠═15a4591f-a7a8-4e2a-8cbc-dfe0d0add687
# ╠═d0532199-1ef4-4f42-9535-d9df253ce35d
# ╠═c4d1ee58-cf18-4518-bb6f-c2397a3a1830
# ╠═ccdebb27-95ab-4664-b9f3-51c8bef63cc5
# ╠═60466c98-8794-4790-92f1-6076c150364c
# ╠═ed04eef5-1f20-472f-8f0a-690b0d7749f1
# ╠═d21a88f3-5665-4a76-91ac-80408a9abe49
# ╠═b282b31c-ff82-4dd6-b3c8-fe6dc88745a8
# ╠═924b5c4f-7eda-4c0b-b036-301ffeeb4317
# ╠═ea459aea-0280-40a9-8fb3-4a0803c63be8
# ╟─ebdac8fb-a112-5d20-8939-2d3184d240f2
# ╟─3c87771b-63dc-5b0f-b200-247fb2025d90
# ╠═2789b935-f3a0-5957-8d54-8172d9f31737
# ╠═ff7b50d7-3919-5a35-9fe1-eb814072404b
# ╟─e5c831e4-dfdf-595f-84fb-ba813d6611e8
# ╠═eb3ecc85-309a-5997-89e7-6f6e721a40ae
