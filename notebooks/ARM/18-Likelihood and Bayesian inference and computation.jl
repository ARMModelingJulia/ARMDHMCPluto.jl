### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 6c05216f-37ed-5375-bb1a-d51bcb19bdc0
using Pkg

# ╔═╡ 7855404a-4cb9-5717-a9c0-681bb8d470b2
Pkg.activate(expanduser("~/.julia/dev/ARMDHMCPluto"))

# ╔═╡ ba1650cc-97a6-5149-bf9a-834a5e9826ea
begin
    # Specific to this notebook
    using GLM
    using LinearAlgebra
    using MixedModels
    using Optim: Optim, optimize
    using Random

    # Graphics related
    using CairoMakie

    # Include basic packages
    using ARMModeling, DynamicHMC, TransformVariables
end

# ╔═╡ d047a4cc-70f4-5d7f-97b4-563d4742a833
md"## 18-Likelihood and Bayesian inference and computation."

# ╔═╡ 716f3a92-d95d-5a42-940c-7c02c735e996
md" ###### Widen the cells."

# ╔═╡ 40a42842-041c-5399-bc87-215fce5dc57a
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

# ╔═╡ 92db62ac-4ef8-56d7-a278-df85de71fb2a
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ 493322a3-d50e-500c-92ad-7d91458b2624
md"""
This is the DynamicHMC version of the chapter 18 notebook in ARMCmdStanPluto.jl. Below each Stan program is its translation: a struct with the data, a method that returns the log density, and a transformation with the constraints of the parameters.

The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation.
"""

# ╔═╡ ff268b08-3189-56f7-832d-4eb6c75b1f62
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ 2da26b2f-5570-56e5-86bb-e714a2d9f36a
if compare_stan
	using CmdStan
end

# ╔═╡ f4483515-7701-5f60-a102-47bc4f992501
md"""
This notebook follows the R scripts of chapter 18: `18.3_Bayes for classical & multilevel regression.R`, `18.4_Gibbs sampler for mlm.R`, `18.5_Likelihood, Bayes & Gibbs for censored data.R` and `18.7_Programming Gibbs & Metropolis in R.R`. The Gibbs and Metropolis samplers are written in Julia and compared with DynamicHMC.jl. The social network data of section 18.7 are not available, so that section uses simulated data. There are no R scripts for sections 18.1, 18.2 and 18.6.
"""

# ╔═╡ be7ab053-c152-59d7-8173-e3b1c7a2faa1
md"### 18.3 Bayesian inference for classical and multilevel regression."

# ╔═╡ a8e09f97-9379-5619-a049-13d757455f0e
houses, counties = minnesota_radon();

# ╔═╡ fc17650d-1c0d-56ca-bd45-b5be1c2f71a6
houses.log_uranium = counties.log_uranium[houses.county];

# ╔═╡ c091358e-8ed1-550d-a7cf-572be1e41aa0
md" ##### No pooling: an indicator for each county. The first coefficient is the slope of `floor`."

# ╔═╡ 2a938d07-f0dc-5ebe-b68d-35d4a4d6cb59
unpooled_lm = lm(Float64.([houses.floor houses.county .== (1:85)']), houses.log_radon);

# ╔═╡ 2fe1193b-65cc-502e-a362-8e6fc284b8fc
md" ##### Multilevel models without and with uranium as a county-level predictor."

# ╔═╡ 82ceb00a-b1c7-57fc-93ce-c9173a29fb03
m1 = fit(MixedModel, @formula(log_radon ~ floor + (1 | county)), houses; REML=true)

# ╔═╡ efdeea8e-9da1-5f55-a9f8-e985f68d499f
m2 = fit(MixedModel, @formula(log_radon ~ floor + log_uranium + (1 | county)), houses; REML=true)

# ╔═╡ 3cf05171-06bb-5135-93c1-29c01ca07690
radon_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of counties
	int<lower=1> L;                          // number of county-level predictors, with the constant
	array[N] int<lower=1, upper=J> county;
	vector[N] x;                             // floor
	matrix[J, L] U;                          // county-level predictors; the first column is 1
	vector[N] y;
}
parameters {
	real b;
	vector[L] g;
	real<lower=0> sigma_a;
	real<lower=0> sigma_y;
	vector[J] eta;
}
transformed parameters {
	vector[J] a = U * g + sigma_a * eta;
}
model {
	eta ~ std_normal();                      // so a ~ normal(U * g, sigma_a)
	y ~ normal(a[county] + b * x, sigma_y);
}";

# ╔═╡ 09aeb572-2daa-5e79-977b-c5ce88fdd029
begin
	struct Radon
		county::Vector{Int}
		x::Vector{Float64}
		U::Matrix{Float64}
		y::Vector{Float64}
	end

	# The `transformed parameters` block
	county_intercepts(m::Radon, θ) = m.U * θ.g .+ θ.sigma_a .* θ.eta

	function (m::Radon)(θ)
		a = county_intercepts(m, θ)
		sum(logpdf.(Normal(), θ.eta)) +          # so a ~ normal(U * g, sigma_a)
			sum(logpdf.(Normal.(a[m.county] .+ θ.b .* m.x, θ.sigma_y), m.y))
	end
end

# ╔═╡ ad11726d-5f08-5ce5-9297-4a022864735e
t_radon(L) = as((b=asℝ, g=as(Vector, L), sigma_a=asℝ₊, sigma_y=asℝ₊, eta=as(Vector, 85)))

# ╔═╡ 5d1f1c84-9009-5b7a-b6c3-4ffbe09c7809
begin
	radon_1 = Radon(houses.county, houses.floor, ones(85, 1), houses.log_radon)
	# ReverseDiff is faster than the default ForwardDiff for models with many parameters
	fit_1 = dhmc_sample(radon_1, t_radon(1); ad=:ReverseDiff)
	post_1 = posterior_df(θ -> (; a=county_intercepts(radon_1, θ)), fit_1)
	dhmc_summary(fit_1, [:g, :b, :sigma_a, :sigma_y])
end

# ╔═╡ 1b320b56-b5c1-5554-a64c-49cbc9af91b0
begin
	U = [ones(85) counties.log_uranium]
	radon_2 = Radon(houses.county, houses.floor, U, houses.log_radon)
	fit_2 = dhmc_sample(radon_2, t_radon(2); delta=0.95, ad=:ReverseDiff)
	post_2 = posterior_df(θ -> (; a=county_intercepts(radon_2, θ)), fit_2)
	dhmc_summary(fit_2, [:g, :b, :sigma_a, :sigma_y])
end

# ╔═╡ 63d44f63-9ed2-50e6-a0bc-92ccc1838353
md"The posterior distribution of a county intercept combines two sources of information: the houses in the county (the likelihood) and the distribution of the intercepts of all counties (the prior). The next figure shows them for four counties, in order of their number of houses."

# ╔═╡ 370f7d34-49f7-5a43-8d59-44c9d8ef433f
function plot_three(m, post; group_mean)
	shown = [36, 35, 21, 61]
	slope = length(coef(m)) == 3 ? coef(m)[3] .* counties.log_uranium : zeros(85)
	a_hat = coef(m)[1] .+ slope .+ vec(only(ranef(m)))      # estimate of each intercept
	a_se = [sqrt(v[1, 1, 1]) for v in eachslice(only(condVar(m)); dims=3)]
	sigma_a = only(first(VarCorr(m).σρ).σ)
	x = range(-0.5, 4.5; length=300)
	f = Figure(; size=(1100, 600))
	for (i, j) in enumerate(shown)
		title = "$(counties.name[j]), $(counties.n[j]) houses"
		ax = Axis(f[1, i]; title, ylabel="likelihood", yticksvisible=false, yticklabelsvisible=false)
		lines!(ax, x, pdf.(Normal(coef(unpooled_lm)[j + 1], stderror(unpooled_lm)[j + 1]), x); color=:black)
		ax = Axis(f[2, i]; ylabel="prior", yticksvisible=false, yticklabelsvisible=false)
		lines!(ax, x, pdf.(Normal(group_mean[j], sigma_a), x); color=:black)
		ax = Axis(f[3, i]; xlabel="county intercept", ylabel="posterior", yticksvisible=false, yticklabelsvisible=false)
		hist!(ax, post[:, "a.$j"]; bins=30, normalization=:pdf, color=(:darkred, 0.3))
		lines!(ax, x, pdf.(Normal(a_hat[j], a_se[j]), x); color=:black)
		xlims!(ax, -0.5, 4.5)
	end
	f
end

# ╔═╡ c95b5f7b-3065-587e-9e0c-06e778a25bbf
md" ###### Figure 18.5. Likelihood, prior and posterior without a county-level predictor. The lines in the bottom row are the estimates of MixedModels.jl. The histograms are the draws of DynamicHMC.jl, which also have the uncertainty about the other parameters."

# ╔═╡ a9cab138-ab73-563d-9ff4-7e4a58c76f1e
plot_three(m1, post_1; group_mean=fill(coef(m1)[1], 85))

# ╔═╡ a98239e2-c570-5ab3-ad00-f18957b9abf1
md" ###### Figure 18.6. The same with uranium. Each county now has its own prior mean, and the priors are narrower."

# ╔═╡ 3e941792-64af-574b-bafa-0c49b548dd62
plot_three(m2, post_2; group_mean=coef(m2)[1] .+ coef(m2)[3] .* counties.log_uranium)

# ╔═╡ 0120e339-0b91-5280-ae91-bd12a075da35
md"### 18.4 Gibbs sampler for multilevel linear models."

# ╔═╡ 91c077b8-cd52-51ce-88b4-b7aaf6f5952d
md"A Gibbs sampler draws each group of parameters in turn from its distribution given the data and all other parameters. The first one is for the model `y ~ normal(a[county], sigma_y)`, `a ~ normal(mu_a, sigma_a)`, without predictors."

# ╔═╡ 0fa54695-ea3a-5162-8a37-08dced59c6b2
begin
	county_houses = [findall(==(j), houses.county) for j in 1:85]

	# One draw of the county intercepts: a precision-weighted average of the county mean and the prior mean
	function a_update(y, prior_mean, sigma_y, sigma_a)
		map(1:85) do j
			k = county_houses[j]
			precision = length(k) / sigma_y^2 + 1 / sigma_a^2
			a_hat = (sum(y[k]) / sigma_y^2 + prior_mean[j] / sigma_a^2) / precision
			rand(Normal(a_hat, 1 / sqrt(precision)))
		end
	end

	# One draw of a standard deviation with a flat prior, given the errors
	sigma_update(errors) = sqrt(sum(abs2, errors) / rand(Chisq(length(errors) - 1)))
end;

# ╔═╡ f1f4df27-3423-58e1-8618-512171e7c794
function gibbs_1(y, n_iter)
	mu_a, sigma_y, sigma_a = rand(Normal(mean(y), std(y))), rand(Uniform(0, std(y))), rand(Uniform(0, std(y)))
	draws = zeros(n_iter, 88)
	for t in 1:n_iter
		a = a_update(y, fill(mu_a, 85), sigma_y, sigma_a)
		mu_a = rand(Normal(mean(a), sigma_a / sqrt(85)))
		sigma_y = sigma_update(y .- a[houses.county])
		sigma_a = sigma_update(a .- mu_a)
		draws[t, :] = [a; mu_a; sigma_y; sigma_a]
	end
	draws
end

# ╔═╡ 2d755eb7-601f-5e73-b824-734bb9da2cd5
# Summary of the second half of the draws; `chains` has a matrix per chain, with a column per parameter
function summarize(chains, names)
	n = size(first(chains), 1) ÷ 2
	halves = [c[(n + 1):end, :] for c in chains]
	parts = [h[k, :] for h in halves for k in (1:(n ÷ 2), (n ÷ 2 + 1):n)]       # each chain split in two
	all_draws = reduce(vcat, halves)
	W = mean(vec(var(p; dims=1)) for p in parts)                                # within the chains
	B = vec(var(reduce(vcat, [mean(p; dims=1) for p in parts]); dims=1))        # between the chains
	DataFrame(name=names, mean=round.(vec(mean(all_draws; dims=1)); digits=3), sd=round.(vec(std(all_draws; dims=1)); digits=3),
		R_hat=round.(sqrt.(1 .+ B ./ W); digits=3))
end

# ╔═╡ 99b5a4cf-b60a-5c6b-b89e-742d8df0afdb
begin
	Random.seed!(184)
	chains_1 = [gibbs_1(houses.log_radon, 2000) for _ in 1:3]
	gibbs_summary_1 = summarize(chains_1, [["a[$j]" for j in 1:85]; "mu_a"; "sigma_y"; "sigma_a"])
	gibbs_summary_1[[1:3; 86:88], :]
end

# ╔═╡ 955ff7f8-2e27-5e3d-91ad-a959f0b0c51e
md" ##### The same model with MixedModels.jl."

# ╔═╡ 91103ba3-03dd-59b4-b058-9a4fc60b831b
m0 = fit(MixedModel, @formula(log_radon ~ 1 + (1 | county)), houses; REML=true)

# ╔═╡ 15ce40d6-b29c-582e-895b-44efb8b900a7
md" ###### The three chains for `mu_a` and `sigma_a`, first 200 iterations."

# ╔═╡ 31551c14-0f88-53d0-9d31-6358af8ca6a1
let
	f = Figure(; size=(1000, 300))
	for (i, (k, name)) in enumerate(((86, "mu_a"), (88, "sigma_a")))
		ax = Axis(f[1, i]; title=name, xlabel="iteration")
		for (chain, color) in zip(chains_1, (:black, :darkblue, :darkred))
			lines!(ax, chain[1:200, k]; color, linewidth=0.8)
		end
	end
	f
end

# ╔═╡ c08bf2df-73bb-5e02-bb91-46959336b42d
md" ##### A Gibbs sampler with predictors for the houses (`X`) and the counties (`U`)."

# ╔═╡ ae0bbd4f-e353-5385-a905-b81fcc2bcfeb
md"The script draws `b` and `g` with `sim`, which also draws a new residual standard deviation. Here they are drawn given the current `sigma_y` and `sigma_a`, as a Gibbs sampler requires. The script has only the functions; this runs them for the model with floor and uranium."

# ╔═╡ 156a391b-5271-5e3f-8b9a-09ba4f37e262
begin
	# One draw of regression coefficients with a flat prior, given the residual standard deviation
	function coef_update(y, X, sigma)
		C = cholesky(Symmetric(X'X))
		C \ (X'y) .+ sigma .* (C.U \ randn(size(X, 2)))
	end

	function gibbs_2(y, X, U, n_iter)
		b, g, sigma_y, sigma_a = randn(size(X, 2)), randn(size(U, 2)), rand(), rand()
		draws = zeros(n_iter, length(b) + length(g) + 2)
		for t in 1:n_iter
			a = a_update(y .- X * b, U * g, sigma_y, sigma_a)
			b = coef_update(y .- a[houses.county], X, sigma_y)
			g = coef_update(a, U, sigma_a)
			sigma_y = sigma_update(y .- a[houses.county] .- X * b)
			sigma_a = sigma_update(a .- U * g)
			draws[t, :] = [b; g; sigma_y; sigma_a]
		end
		draws
	end
end

# ╔═╡ 28c8bae5-2921-511e-8d3d-15bb294449ab
begin
	Random.seed!(185)
	chains_2 = [gibbs_2(houses.log_radon, Float64.(houses.floor[:, :]), U, 10_000) for _ in 1:3]
	gibbs_summary_2 = summarize(chains_2, ["b", "g[1]", "g[2]", "sigma_y", "sigma_a"])
end

# ╔═╡ 616e085a-e32a-5540-9015-fb7177c7b553
md" ##### The Gibbs sampler, DynamicHMC.jl and MixedModels.jl together."

# ╔═╡ 073cc469-5b65-528f-a674-e542abb62948
let
	# In the order of `gibbs_summary_2`, which has the names `g[1]` and `g[2]`, and DynamicHMC.jl `g.1` and `g.2`
	s = dhmc_summary(fit_2, [:b, :g, :sigma_y, :sigma_a])
	vc = VarCorr(m2)
	DataFrame(name=gibbs_summary_2.name, gibbs_mean=gibbs_summary_2.mean, gibbs_sd=gibbs_summary_2.sd, dhmc_mean=round.(s.mean; digits=3),
		dhmc_sd=round.(s.std; digits=3), mixed_models=round.([coef(m2)[2], coef(m2)[1], coef(m2)[3], m2.σ, only(first(vc.σρ).σ)]; digits=3))
end

# ╔═╡ 1a09b5be-716f-5852-86a6-556ac9e624af
md"`sigma_a` is small in this model. Then the Gibbs sampler moves slowly, because `a` and `sigma_a` depend strongly on each other: a small `sigma_a` keeps all `a` close to the regression line, which keeps `sigma_a` small. That is why it runs for 10,000 iterations."

# ╔═╡ bbbb1f7f-eb57-5b7f-aea7-2d3d9d986189
md"### 18.5 Likelihood inference, Bayesian inference, and the Gibbs sampler: the case of censored data."

# ╔═╡ 56c29d5d-efa6-5c64-a763-817d14940699
md"Weight given height. The weights are known, but the example treats the 245 weights of 200 pounds and more as censored: only `weight >= 200` is known."

# ╔═╡ a541e7d0-174a-50e0-9fa6-d9570592a9d7
begin
	hw = dropmissing(CSV.read(arm_datadir("earnings", "heightweight.csv"), DataFrame))
	hw = hw[(hw.weight .< 998) .& (hw.feet .< 7) .& (hw.inches .< 12), :]
	C = 200
	hw.height = 12 .* hw.feet .+ hw.inches
	hw.c_height = hw.height .- mean(hw.height)
	hw.censored = hw.weight .>= C
	hw.y = min.(hw.weight, C)
	(n=nrow(hw), censored=sum(hw.censored))
end

# ╔═╡ 218ac541-3cde-53b3-b8bf-0cd4ddbadbcf
md" ###### Figure 18.8. The censored weights (left), and against height (right)."

# ╔═╡ d4d8639c-7f70-516c-9822-06b92832a745
let
	f = Figure(; size=(1000, 400))
	ax = Axis(f[1, 1]; xlabel="weight measurement", ylabel="number of people")
	hist!(ax, hw.y; bins=77.5:5:202.5, color=:lightgray, strokewidth=1)
	ax = Axis(f[1, 2]; xlabel="height", ylabel="weight measurement")
	scatter!(ax, hw.height .+ rand(Uniform(-0.15, 0.15), nrow(hw)), hw.y .+ rand(Uniform(-1.5, 1.5), nrow(hw)); color=:black, markersize=3)
	f
end

# ╔═╡ c8d01227-3cc7-5051-b7ed-573c65f5531a
md" ##### Three regressions: the complete data, without the censored observations, and with 200 as their weight. The last two underestimate the slope."

# ╔═╡ 8c1e02ca-5711-5d28-a754-052c8b374657
complete_lm = lm(@formula(weight ~ c_height), hw)

# ╔═╡ 46790bd8-a27d-5d45-88c3-c504f954661a
without_lm = lm(@formula(y ~ c_height), hw[.!hw.censored, :])

# ╔═╡ 9562050c-064b-5d28-b9d9-a5cce26fb1c6
naive_lm = lm(@formula(y ~ c_height), hw)

# ╔═╡ 07053ee5-b2f1-5c62-a8c8-212eb9ae9fe7
md" ##### Maximum likelihood."

# ╔═╡ a6252ea1-3bcd-5a99-a005-75bfddcccf3d
md"An observed weight contributes its normal density to the likelihood, and a censored one the probability of a weight above `C`: `normal_lccdf` in Stan, `logccdf` here. Without priors, the maximum of the log density is the maximum likelihood estimate. Optim.jl finds it."

# ╔═╡ eac53543-8c9a-5fbd-bc14-9a66a109de16
censored_stan = "
data {
	int<lower=1> N_obs;
	int<lower=1> N_cens;
	vector[N_obs] x_obs;
	vector[N_obs] y_obs;
	vector[N_cens] x_cens;
	real C;                                  // the censoring point
}
parameters {
	real a;
	real b;
	real<lower=0> sigma_y;
}
model {
	y_obs ~ normal(a + b * x_obs, sigma_y);
	target += normal_lccdf(C | a + b * x_cens, sigma_y);
}";

# ╔═╡ 383dea85-3aeb-533a-b043-6732c78e52cc
begin
	struct Censored
		x_obs::Vector{Float64}
		y_obs::Vector{Float64}
		x_cens::Vector{Float64}
		C::Float64                               # the censoring point
	end

	function (m::Censored)(θ)
		(; a, b, sigma_y) = θ
		sum(logpdf.(Normal.(a .+ b .* m.x_obs, sigma_y), m.y_obs)) +
			sum(logccdf.(Normal.(a .+ b .* m.x_cens, sigma_y), m.C))
	end
end

# ╔═╡ 22b05951-dc02-551b-8766-6aa384b28900
censored = Censored(hw.c_height[.!hw.censored], hw.y[.!hw.censored], hw.c_height[hw.censored], C);

# ╔═╡ 551d1b19-55ae-50af-8539-83dc3eb3c112
mle = let
	# The scale parameter is optimized as its logarithm, so it stays positive
	r = optimize(v -> -censored((a=v[1], b=v[2], sigma_y=exp(v[3]))), [150.0, 4.0, log(20.0)])
	a, b, log_sigma = Optim.minimizer(r)
	(; a, b, sigma_y=exp(log_sigma))
end

# ╔═╡ 19975be5-54f8-5d5a-9cc4-193355722a8a
md" ##### The same likelihood as a Julia function. It is lower at points near the maximum."

# ╔═╡ 128d6780-d9e1-5784-8338-b6fce278cecb
function log_likelihood(a, b, sigma)
	sum(eachrow(hw)) do r
		d = Normal(a + b * r.c_height, sigma)
		r.censored ? logccdf(d, C) : logpdf(d, r.y)
	end
end

# ╔═╡ 9b53874d-1350-5c30-af08-96b2531398b6
let
	points = [(mle.a, mle.b, mle.sigma_y), (mle.a + 0.5, mle.b, mle.sigma_y), (mle.a, mle.b + 0.2, mle.sigma_y), (mle.a, mle.b, mle.sigma_y + 0.5)]
	DataFrame(point=["maximum", "a + 0.5", "b + 0.2", "sigma_y + 0.5"], log_likelihood=[round(log_likelihood(p...); digits=2) for p in points])
end

# ╔═╡ eddc177d-5289-5db2-bb6c-b09aa6e589e2
md" ##### Bayesian inference, in the form of `censoring.bug`: the censored weights are parameters `z`, with a lower bound of `C`."

# ╔═╡ 1f374984-bb05-5248-a04e-54b81f7dcdb7
censoring_stan = "
data {
	int<lower=1> N_obs;
	int<lower=1> N_cens;
	vector[N_obs] x_obs;
	vector[N_obs] y_obs;
	vector[N_cens] x_cens;
	real C;
}
parameters {
	real a;
	real b;
	real<lower=0> sigma_y;
	vector<lower=C>[N_cens] z;               // the censored weights
}
model {
	y_obs ~ normal(a + b * x_obs, sigma_y);
	z ~ normal(a + b * x_cens, sigma_y);
}";

# ╔═╡ a571114c-3900-546d-adc7-9859a494454b
begin
	struct Censoring
		x_obs::Vector{Float64}
		y_obs::Vector{Float64}
		x_cens::Vector{Float64}
	end

	function (m::Censoring)(θ)
		(; a, b, sigma_y, z) = θ
		sum(logpdf.(Normal.(a .+ b .* m.x_obs, sigma_y), m.y_obs)) +
			sum(logpdf.(Normal.(a .+ b .* m.x_cens, sigma_y), z))
	end
end

# ╔═╡ 7ff4b1fb-6509-52f2-8671-96178c6eac29
# `as(Real, C, ∞)` is Stan's `<lower=C>`
t_censoring = as((a=asℝ, b=asℝ, sigma_y=asℝ₊, z=as(Vector, as(Real, C, ∞), sum(hw.censored))))

# ╔═╡ 5cc37f9c-6fd5-5f02-b381-fd843f434a7c
begin
	fit_cens = dhmc_sample(Censoring(censored.x_obs, censored.y_obs, censored.x_cens), t_censoring; ad=:ReverseDiff,
		init=(a=150.0, b=4.0, sigma_y=20.0, z=fill(C + 10.0, sum(hw.censored))))
	dhmc_summary(fit_cens, [:a, :b, :sigma_y])
end

# ╔═╡ b2746050-c50d-5b4b-9ac1-81acb2a00496
md" ##### The model with `logccdf` gives the same posterior distribution, without the 245 extra parameters."

# ╔═╡ 62db0d5d-cb2b-57ab-88eb-88d41779821b
begin
	fit_lccdf = dhmc_sample(censored, as((a=asℝ, b=asℝ, sigma_y=asℝ₊)); init=(a=150.0, b=4.0, sigma_y=20.0))
	dhmc_summary(fit_lccdf)
end

# ╔═╡ a8af0305-8778-5d54-928c-40421ebfee30
md" ##### Gibbs sampler: draw the parameters of the regression given the completed data, and then the censored weights given the parameters."

# ╔═╡ fdbc83d7-2891-5c5f-8420-98703d4e1e83
function gibbs_censored(n_iter)
	X = [ones(nrow(hw)) hw.c_height]
	z = Float64.(hw.y)
	z[hw.censored] = rand(Uniform(C, 2C), sum(hw.censored))
	draws = zeros(n_iter, 3)
	for t in 1:n_iter
		beta_hat = X \ z
		sigma = sqrt(sum(abs2, z .- X * beta_hat) / rand(Chisq(nrow(hw) - 2)))
		a, b = coef_update(z, X, sigma)
		z[hw.censored] = [rand(truncated(Normal(a + b * x, sigma); lower=C)) for x in hw.c_height[hw.censored]]
		draws[t, :] = [a, b, sigma]
	end
	draws
end

# ╔═╡ 1c81489d-b164-5b44-bd50-a16e2868cbfa
begin
	Random.seed!(1851)
	gibbs_cens_summary = summarize([gibbs_censored(1000) for _ in 1:3], ["a", "b", "sigma_y"])
end

# ╔═╡ e17c4bd1-2ad5-5e78-8b69-4046b44c17a0
md" ###### The regression lines. The lines that account for the censoring are close to that of the complete data."

# ╔═╡ 9ae27967-872b-5bd3-b2e9-afe47c3b2ff3
let
	f = Figure(; size=(900, 500))
	ax = Axis(f[1, 1]; xlabel="height", ylabel="weight")
	scatter!(ax, jitter.(hw.height, 0.3), jitter.(Float64.(hw.weight), 1.0); color=[x ? (:orange, 0.5) : (:gray, 0.4) for x in hw.censored], markersize=4)
	hlines!(ax, C; color=:orange, linestyle=:dot)
	x = collect(extrema(hw.height))
	s = dhmc_summary(fit_cens, [:a, :b])
	for (label, a, b, color, linestyle) in (("complete data", coef(complete_lm)..., :black, :solid), ("without the censored", coef(without_lm)..., :darkgreen, :dash),
			("200 for the censored", coef(naive_lm)..., :darkblue, :dash), ("censoring model", s.mean..., :darkred, :solid))
		lines!(ax, x, a .+ b .* (x .- mean(hw.height)); color, linestyle, label, linewidth=2)
	end
	Legend(f[1, 2], ax)
	f
end

# ╔═╡ 1d211328-e8e3-51c9-8d76-3be554aafccc
md"### 18.7 Specifying computational algorithms: overdispersed counts for social networks."

# ╔═╡ 82f35b95-4fe6-5e00-8d28-0a858a57c7ae
md"The survey asked how many people the respondents know in several groups, such as people with a certain first name. `y[i, k]` has a negative binomial distribution with mean `exp(a[i] + b[k])` and overdispersion `o[k]`: the variance is `o[k]` times the mean. Here `a[i]` is the log size of the network of person `i`, and `b[k]` the log share of group `k` in the population. The data are not available, so this simulates 300 respondents and 12 groups."

# ╔═╡ 6ea882fc-e743-5f78-8b86-d510c4e200da
network = let
	Random.seed!(187)
	a = rand(Normal(6, 0.6), 300)
	b = log.(rand(Uniform(0.001, 0.008), 12))
	o = 1 ./ rand(Uniform(0.1, 0.9), 12)
	y = [rand(NegativeBinomial(exp(a[i] + b[k]) / (o[k] - 1), 1 / o[k])) for i in 1:300, k in 1:12]
	(; y, a, b, o)
end;

# ╔═╡ 79cf1133-b31d-55c3-b9b4-ca1b6a3b32cf
md"The model has one redundant parameter: adding a constant to all `a` and subtracting it from all `b` gives the same likelihood. The script fixes this with the known sizes of some of the groups (`renorm.network`). Here the known total size of the first six groups sets the constant after each iteration."

# ╔═╡ 7dd200dc-2483-5c1e-8dff-38f7fab1e799
known_share = sum(exp.(network.b[1:6]))

# ╔═╡ bf2c3de5-64f1-5629-bb80-020f9e8f5e36
begin
	# Log likelihood of each count
	function network_loglik(y, a, b, o)
		theta = exp.(a .+ b')
		logpdf.(NegativeBinomial.(theta ./ (o' .- 1), 1 ./ o'), y)
	end

	# Metropolis step for a vector of parameters whose log posterior densities don't depend on each other
	function metropolis!(logpost, x, scale)
		proposal = x .+ scale .* randn(length(x))
		p_accept = min.(1, exp.(logpost(proposal) .- logpost(x)))
		accept = rand(length(x)) .< p_accept
		x[accept] = proposal[accept]
		p_accept
	end
end

# ╔═╡ 3690eab6-b370-547b-9b4c-5394838a8dfd
md"The Gibbs steps draw the means and standard deviations. Each `a[i]`, `b[k]` and `o[k]` has a Metropolis step: a normally distributed proposal is accepted with a probability that depends on the ratio of the posterior densities. During the first half of the iterations, the scale of the proposals adapts to an acceptance rate of 44%, as in `PSMetropolis` of the script."

# ╔═╡ c74951c0-94be-5d5f-9c0e-72b1b4b03be8
function sample_network(y, n_iter)
	n, m = size(y)
	a, b, o = randn(n), randn(m), rand(Uniform(1.01, 50), m)
	mu_a, mu_b, sigma_a, sigma_b = randn(), randn(), rand(), rand()
	scales = [ones(n), ones(m), ones(m)]
	draws = zeros(n_iter, 2m + 4)
	for t in 1:n_iter
		p_a = metropolis!(a -> vec(sum(network_loglik(y, a, b, o); dims=2)) .+ logpdf.(Normal(mu_a, sigma_a), a), a, scales[1])
		p_b = metropolis!(b -> vec(sum(network_loglik(y, a, b, o); dims=1)) .+ logpdf.(Normal(mu_b, sigma_b), b), b, scales[2])
		p_o = metropolis!(o, scales[3]) do o
			valid = ifelse.(o .> 1, o, 2.0)              # any allowed value; the density is set to 0 below
			ifelse.(o .> 1, vec(sum(network_loglik(y, a, b, valid); dims=1)) .- 2 .* log.(valid), -Inf)
		end
		if t <= n_iter ÷ 2
			for (s, p) in zip(scales, (p_a, p_b, p_o))
				s .*= exp.((p .- 0.44) ./ sqrt(t))
			end
		end
		mu_a = rand(Normal(mean(a), sigma_a / sqrt(n)))
		mu_b = rand(Normal(mean(b), sigma_b / sqrt(m)))
		sigma_a = sigma_update(a .- mu_a)
		sigma_b = sigma_update(b .- mu_b)
		shift = log(sum(exp.(b[1:6])) / known_share)     # set the total size of the first six groups
		a .+= shift; mu_a += shift
		b .-= shift; mu_b -= shift
		draws[t, :] = [b; o; mu_a; mu_b; sigma_a; sigma_b]
	end
	draws
end

# ╔═╡ 7c317a05-6e99-54ba-8946-ea492524dbbb
begin
	Random.seed!(1871)
	chains_net = [sample_network(network.y, 4000) for _ in 1:3]
	net_summary = summarize(chains_net, [["b[$k]" for k in 1:12]; ["o[$k]" for k in 1:12]; "mu_a"; "mu_b"; "sigma_a"; "sigma_b"])
end

# ╔═╡ 733bd6c8-eef5-5018-899c-ade50073a5cf
md" ##### The same model with DynamicHMC.jl. The `b_raw` add up to 0, which removes the redundant parameter, and the constant that sets the total size of the first six groups is applied afterwards. The prior on `o` is the same as in the script: uniform for `1 / o`."

# ╔═╡ 8b6f476d-2b27-58e2-9f39-96f842d7d03d
network_stan = "
data {
	int<lower=1> N;
	int<lower=1> K;
	array[N, K] int<lower=0> y;
	real known_share;                        // total size of the first six groups
}
parameters {
	real mu_a_raw;
	real mu_b_raw;
	real<lower=0> sigma_a;
	real<lower=0> sigma_b;
	vector[N] a_raw;
	sum_to_zero_vector[K] b_raw;
	vector<lower=0, upper=1>[K] inv_o;
}
transformed parameters {
	vector<lower=1>[K] o = inv(inv_o);
}
model {
	a_raw ~ normal(mu_a_raw, sigma_a);
	b_raw ~ normal(mu_b_raw, sigma_b);
	for (k in 1:K) {
		vector[N] theta = exp(a_raw + b_raw[k]);
		y[, k] ~ neg_binomial_2(theta, theta / (o[k] - 1));
	}
}
generated quantities {
	real shift = log(sum(exp(b_raw[1:6])) / known_share);
	vector[K] b = b_raw - shift;
	real mu_a = mu_a_raw + shift;
	real mu_b = mu_b_raw - shift;
}";

# ╔═╡ 34dbb1b2-6721-5c71-8809-156f5dc6e9b0
begin
	struct Network
		y::Matrix{Int}
	end

	# Stan's `sum_to_zero_vector`: the last element follows from the others
	sum_to_zero(b_free) = [b_free; -sum(b_free)]

	function (m::Network)(θ)
		(; mu_a_raw, mu_b_raw, sigma_a, sigma_b, a_raw, b_free, inv_o) = θ
		b_raw = sum_to_zero(b_free)
		sum(logpdf.(Normal.(mu_a_raw, sigma_a), a_raw)) + sum(logpdf.(Normal.(mu_b_raw, sigma_b), b_raw)) +
			sum(eachindex(b_raw)) do k
				eta = a_raw .+ b_raw[k]
				# The precision `phi` is theta / (o[k] - 1), with theta = exp(eta) the mean
				sum(neg_binomial_2_log_lpmf.(m.y[:, k], eta, exp.(eta) ./ (1 / inv_o[k] - 1)))
			end
	end
end

# ╔═╡ ff134478-8cd5-53fb-8860-34dc0bbc66bd
t_network(N, K) = as((mu_a_raw=asℝ, mu_b_raw=asℝ, sigma_a=asℝ₊, sigma_b=asℝ₊, a_raw=as(Vector, N), b_free=as(Vector, K - 1),
	inv_o=as(Vector, as_interval(0, 1), K)))

# ╔═╡ cf00b1b0-4c0a-5b9e-9db3-0d6617bfb6fe
begin
	fit_net = dhmc_sample(Network(network.y), t_network(300, 12); ad=:ReverseDiff)
	# The `generated quantities` block
	post_net = posterior_df(fit_net) do θ
		b_raw = sum_to_zero(θ.b_free)
		shift = log(sum(exp.(b_raw[1:6])) / known_share)
		(o=1 ./ θ.inv_o, b=b_raw .- shift, mu_a=θ.mu_a_raw + shift, mu_b=θ.mu_b_raw - shift)
	end
	dhmc_summary(post_net, [:b, :o, :mu_a, :mu_b, :sigma_a, :sigma_b])
end

# ╔═╡ 093bd345-602f-5121-835a-6b1da1b14676
md" ###### The log shares and the overdispersions of the 12 groups against the values used in the simulation, with 95% intervals: Metropolis (black) and DynamicHMC.jl (red)."

# ╔═╡ d8ac83ad-b5eb-5805-acc3-4fe9fe41796a
let
	own = reduce(vcat, [chain[2001:end, :] for chain in chains_net])
	f = Figure(; size=(1000, 420))
	for (i, (title, truth, offset, v, d)) in enumerate((("log share b", network.b, 0, "b", 0.015), ("overdispersion o", network.o, 12, "o", 0.06)))
		ax = Axis(f[1, i]; title, xlabel="simulation", ylabel="estimate")
		for (label, draws, shift, color) in (("Metropolis", [own[:, offset + k] for k in 1:12], -d, :black), ("DynamicHMC", [post_net[:, "$v.$k"] for k in 1:12], d, :darkred))
			rangebars!(ax, truth .+ shift, quantile.(draws, 0.025), quantile.(draws, 0.975); color)
			scatter!(ax, truth .+ shift, median.(draws); color, label, markersize=7)
		end
		ablines!(ax, 0, 1; color=:gray, linestyle=:dash)
		i == 1 && axislegend(ax; position=:lt)
	end
	f
end



# ╔═╡ 31a02731-9128-546c-9a9d-07c64648145f
md" ### Comparison with Stan."

# ╔═╡ eb65e18f-2e53-5c1b-b25d-85c6e8307b5c
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ 62524c02-1eb7-5dca-b8a5-3fcf30800cf2
stan_results = if compare_stan
	radon_data(U) = (N=nrow(houses), J=85, L=size(U, 2), county=houses.county, x=houses.floor, U, y=houses.log_radon)
	censored_data = (N_obs=sum(.!hw.censored), N_cens=sum(hw.censored), censored.x_obs, censored.y_obs, censored.x_cens, C)
	censored_init = (a=150, b=4, sigma_y=20)
	params = [:g, :b, :sigma_a, :sigma_y, :a]
	result_1 = compare_with_stan("radon", radon_stan, radon_data(ones(85, 1)), post_1; params)
	[
		result_1,
		compare_with_stan("radon, uranium", result_1.model, radon_data(U), post_2; params, method=Sample(; delta=0.95)),
		compare_with_stan("censored weights as parameters", censoring_stan, censored_data, posterior_df(fit_cens); init=censored_init),
		compare_with_stan("censored weights, logccdf", censored_stan, censored_data, posterior_df(fit_lccdf); init=censored_init),
		compare_with_stan("network", network_stan, (N=300, K=12, y=network.y, known_share), post_net;
			params=[:b, :o, :mu_a, :mu_b, :sigma_a, :sigma_b]),
	]
end;

# ╔═╡ e4f27a69-2b6a-5365-a73b-0adc60d39189
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ 5b6313d4-6f5f-59ca-b0d8-4f8597ba7052
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ a7389607-c219-53f2-ac7e-6c7fd2a9ea6f
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─d047a4cc-70f4-5d7f-97b4-563d4742a833
# ╟─716f3a92-d95d-5a42-940c-7c02c735e996
# ╠═40a42842-041c-5399-bc87-215fce5dc57a
# ╟─92db62ac-4ef8-56d7-a278-df85de71fb2a
# ╠═6c05216f-37ed-5375-bb1a-d51bcb19bdc0
# ╠═7855404a-4cb9-5717-a9c0-681bb8d470b2
# ╠═ba1650cc-97a6-5149-bf9a-834a5e9826ea
# ╟─493322a3-d50e-500c-92ad-7d91458b2624
# ╠═ff268b08-3189-56f7-832d-4eb6c75b1f62
# ╠═2da26b2f-5570-56e5-86bb-e714a2d9f36a
# ╟─f4483515-7701-5f60-a102-47bc4f992501
# ╟─be7ab053-c152-59d7-8173-e3b1c7a2faa1
# ╠═a8e09f97-9379-5619-a049-13d757455f0e
# ╠═fc17650d-1c0d-56ca-bd45-b5be1c2f71a6
# ╟─c091358e-8ed1-550d-a7cf-572be1e41aa0
# ╠═2a938d07-f0dc-5ebe-b68d-35d4a4d6cb59
# ╟─2fe1193b-65cc-502e-a362-8e6fc284b8fc
# ╠═82ceb00a-b1c7-57fc-93ce-c9173a29fb03
# ╠═efdeea8e-9da1-5f55-a9f8-e985f68d499f
# ╠═3cf05171-06bb-5135-93c1-29c01ca07690
# ╠═09aeb572-2daa-5e79-977b-c5ce88fdd029
# ╠═ad11726d-5f08-5ce5-9297-4a022864735e
# ╠═5d1f1c84-9009-5b7a-b6c3-4ffbe09c7809
# ╠═1b320b56-b5c1-5554-a64c-49cbc9af91b0
# ╟─63d44f63-9ed2-50e6-a0bc-92ccc1838353
# ╠═370f7d34-49f7-5a43-8d59-44c9d8ef433f
# ╟─c95b5f7b-3065-587e-9e0c-06e778a25bbf
# ╠═a9cab138-ab73-563d-9ff4-7e4a58c76f1e
# ╟─a98239e2-c570-5ab3-ad00-f18957b9abf1
# ╠═3e941792-64af-574b-bafa-0c49b548dd62
# ╟─0120e339-0b91-5280-ae91-bd12a075da35
# ╟─91c077b8-cd52-51ce-88b4-b7aaf6f5952d
# ╠═0fa54695-ea3a-5162-8a37-08dced59c6b2
# ╠═f1f4df27-3423-58e1-8618-512171e7c794
# ╠═2d755eb7-601f-5e73-b824-734bb9da2cd5
# ╠═99b5a4cf-b60a-5c6b-b89e-742d8df0afdb
# ╟─955ff7f8-2e27-5e3d-91ad-a959f0b0c51e
# ╠═91103ba3-03dd-59b4-b058-9a4fc60b831b
# ╟─15ce40d6-b29c-582e-895b-44efb8b900a7
# ╠═31551c14-0f88-53d0-9d31-6358af8ca6a1
# ╟─c08bf2df-73bb-5e02-bb91-46959336b42d
# ╟─ae0bbd4f-e353-5385-a905-b81fcc2bcfeb
# ╠═156a391b-5271-5e3f-8b9a-09ba4f37e262
# ╠═28c8bae5-2921-511e-8d3d-15bb294449ab
# ╟─616e085a-e32a-5540-9015-fb7177c7b553
# ╠═073cc469-5b65-528f-a674-e542abb62948
# ╟─1a09b5be-716f-5852-86a6-556ac9e624af
# ╟─bbbb1f7f-eb57-5b7f-aea7-2d3d9d986189
# ╟─56c29d5d-efa6-5c64-a763-817d14940699
# ╠═a541e7d0-174a-50e0-9fa6-d9570592a9d7
# ╟─218ac541-3cde-53b3-b8bf-0cd4ddbadbcf
# ╠═d4d8639c-7f70-516c-9822-06b92832a745
# ╟─c8d01227-3cc7-5051-b7ed-573c65f5531a
# ╠═8c1e02ca-5711-5d28-a754-052c8b374657
# ╠═46790bd8-a27d-5d45-88c3-c504f954661a
# ╠═9562050c-064b-5d28-b9d9-a5cce26fb1c6
# ╟─07053ee5-b2f1-5c62-a8c8-212eb9ae9fe7
# ╟─a6252ea1-3bcd-5a99-a005-75bfddcccf3d
# ╠═eac53543-8c9a-5fbd-bc14-9a66a109de16
# ╠═383dea85-3aeb-533a-b043-6732c78e52cc
# ╠═22b05951-dc02-551b-8766-6aa384b28900
# ╠═551d1b19-55ae-50af-8539-83dc3eb3c112
# ╟─19975be5-54f8-5d5a-9cc4-193355722a8a
# ╠═128d6780-d9e1-5784-8338-b6fce278cecb
# ╠═9b53874d-1350-5c30-af08-96b2531398b6
# ╟─eddc177d-5289-5db2-bb6c-b09aa6e589e2
# ╠═1f374984-bb05-5248-a04e-54b81f7dcdb7
# ╠═a571114c-3900-546d-adc7-9859a494454b
# ╠═7ff4b1fb-6509-52f2-8671-96178c6eac29
# ╠═5cc37f9c-6fd5-5f02-b381-fd843f434a7c
# ╟─b2746050-c50d-5b4b-9ac1-81acb2a00496
# ╠═62db0d5d-cb2b-57ab-88eb-88d41779821b
# ╟─a8af0305-8778-5d54-928c-40421ebfee30
# ╠═fdbc83d7-2891-5c5f-8420-98703d4e1e83
# ╠═1c81489d-b164-5b44-bd50-a16e2868cbfa
# ╟─e17c4bd1-2ad5-5e78-8b69-4046b44c17a0
# ╠═9ae27967-872b-5bd3-b2e9-afe47c3b2ff3
# ╟─1d211328-e8e3-51c9-8d76-3be554aafccc
# ╟─82f35b95-4fe6-5e00-8d28-0a858a57c7ae
# ╠═6ea882fc-e743-5f78-8b86-d510c4e200da
# ╟─79cf1133-b31d-55c3-b9b4-ca1b6a3b32cf
# ╠═7dd200dc-2483-5c1e-8dff-38f7fab1e799
# ╠═bf2c3de5-64f1-5629-bb80-020f9e8f5e36
# ╟─3690eab6-b370-547b-9b4c-5394838a8dfd
# ╠═c74951c0-94be-5d5f-9c0e-72b1b4b03be8
# ╠═7c317a05-6e99-54ba-8946-ea492524dbbb
# ╟─733bd6c8-eef5-5018-899c-ade50073a5cf
# ╠═8b6f476d-2b27-58e2-9f39-96f842d7d03d
# ╠═34dbb1b2-6721-5c71-8809-156f5dc6e9b0
# ╠═ff134478-8cd5-53fb-8860-34dc0bbc66bd
# ╠═cf00b1b0-4c0a-5b9e-9db3-0d6617bfb6fe
# ╟─093bd345-602f-5121-835a-6b1da1b14676
# ╠═d8ac83ad-b5eb-5805-acc3-4fe9fe41796a
# ╟─31a02731-9128-546c-9a9d-07c64648145f
# ╟─eb65e18f-2e53-5c1b-b25d-85c6e8307b5c
# ╠═62524c02-1eb7-5dca-b8a5-3fcf30800cf2
# ╠═e4f27a69-2b6a-5365-a73b-0adc60d39189
# ╟─5b6313d4-6f5f-59ca-b0d8-4f8597ba7052
# ╠═a7389607-c219-53f2-ac7e-6c7fd2a9ea6f
