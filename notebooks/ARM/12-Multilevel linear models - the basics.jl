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
    using Statistics
	using MixedModels

    # Graphics related
    using CairoMakie
    
    # Include basic packages
    using ARMModeling, DynamicHMC, TransformVariables
end

# ╔═╡ eb7ea04a-da52-4e69-ac3e-87dc7f014652
md"## 12-Multilevel linear models: the basics."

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

# ╔═╡ 5d8ae079-7443-5dc6-95c5-c8f98f7559b3
md"""
This is the DynamicHMC version of the chapter 12 notebook in ARMCmdStanPluto.jl. Below each Stan program is its translation: a struct with the data, a method that returns the log density, and a transformation with the constraints of the parameters.

The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation.
"""

# ╔═╡ 7cb785cd-9fac-5c73-a1b6-9df7115ff289
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ 8c277011-2459-5348-a90c-6ee61ca09f7a
if compare_stan
	using CmdStan
end

# ╔═╡ e157be84-f554-4e02-924b-f60334ab50bf
md"### 12.2 Partial pooling with no predictor."

# ╔═╡ eddf42b9-5629-4ae7-927d-e47ce6e36558
begin
	radon = CSV.read(arm_datadir("radon", "radon.csv"), DataFrame)
	radon = radon[radon.state .== "MN", [:activity, :floor, :county, :stfips, :cntyfips]]
	radon.county = String.(strip.(Array(radon.county)))
	radon
end;

# ╔═╡ 1ad4e27e-f8fe-4138-b763-81b516a153e9
begin
	cty = CSV.read(arm_datadir("radon", "cty.csv"), DataFrame)
	cty = cty[cty.st .== "MN", :]
	radon.fips = radon.stfips .* 1000 .+ radon.cntyfips
	cty.fips = 1000 * cty.stfips + cty.ctfips
	log_uranium = Float64[]
	for r in eachrow(radon)
		ind = findfirst(x -> x == r.fips, cty.fips)
		if isnothing(ind)
			println(r.cty)
		else
			append!(log_uranium, log(cty.Uppm[ind]))
		end
	end
	radon.log_uranium = log_uranium
	radon
end;

# ╔═╡ 0e729c44-2a01-4d2e-b99c-1da6931f68c2
begin
	unique_counties = unique(radon.county)
	unique_no = Int[]
	for r in eachrow(radon)
		append!(unique_no, findfirst(x -> x == r.county, unique_counties))
	end
	radon.county_no = unique_no
	# As in the R script: a measurement of 0 is replaced by 0.1 before taking the log
	radon[!, :log_radon] = log.(ifelse.(radon.activity .== 0, 0.1, radon.activity))
	radon
end

# ╔═╡ a7e1d46b-95fd-4135-9f7d-1c1233666e34
radon[end,:]

# ╔═╡ 42e94333-4cba-4c5e-b761-1bba53d7a8b3
md" #### Estimated using MixedModels.jl."

# ╔═╡ c5ecab52-4413-444f-9d82-6055f5cbe8a2
complete_pooling_no_predictor = lm(@formula(log_radon ~ 1), radon)

# ╔═╡ dd6cb0bb-6184-43d3-8325-120305ad32aa
partial_pooling_no_predictor_mm = fit(MixedModel, @formula(log_radon ~ 1 + (1|county)), radon; REML=true)

# ╔═╡ 4596bdac-8791-41e7-b953-ba2447f72996
print(partial_pooling_no_predictor_mm)

# ╔═╡ 4f99762a-eea9-4a39-83b3-f75aca986f22
partial_pooling_one_predictor_mm = fit(MixedModel, @formula(log_radon ~ 1 + floor + (1|county)), radon; REML=true)

# ╔═╡ 2fb0b042-4fb2-47cc-a39b-3f0b1a9404ee
print(partial_pooling_one_predictor_mm)

# ╔═╡ c2f30632-c733-4406-ba8b-d01a86315f56
ranef(partial_pooling_one_predictor_mm)

# ╔═╡ 5eee5d0e-2feb-4b89-b270-04531f0078fd
md" #### Estimates using DynamicHMC.jl."

# ╔═╡ d1813ac6-865f-4a64-8031-4c27cdbbeb13
partial_pooling_no_predictor_stan = "
data {
  int<lower=1> N;
  int<lower=1> J; // number of counties
  array[N] int<lower=1, upper=J> county;
  vector[N] y;
}
parameters {
  real mu_a;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
  vector[J] a; // county intercepts
}
model {
  mu_a ~ std_normal();
  sigma_a ~ cauchy(0, 2.5);
  sigma_y ~ cauchy(0, 2.5);
  a ~ normal(mu_a, sigma_a);
  y ~ normal(a[county], sigma_y);
}";

# ╔═╡ 96fdf0a7-d13b-4db4-b03a-277ad79adf84
begin
	struct NoPredictor
		county::Vector{Int}
		y::Vector{Float64}
	end

	function (m::NoPredictor)(θ)
		(; mu_a, sigma_a, sigma_y, a) = θ
		logpdf(Normal(), mu_a) + logpdf(Cauchy(0, 2.5), sigma_a) + logpdf(Cauchy(0, 2.5), sigma_y) +
			sum(logpdf.(Normal.(mu_a, sigma_a), a)) +
			sum(logpdf.(Normal.(a[m.county], sigma_y), m.y))
	end
end

# ╔═╡ b00ebe2e-5224-5880-acee-fe5641465389
t_no_predictor = as((mu_a=asℝ, sigma_a=asℝ₊, sigma_y=asℝ₊, a=as(Vector, 85)))

# ╔═╡ 9ed25072-d753-58db-b432-f180fca13e88
begin
	# ReverseDiff is faster than the default ForwardDiff for models with many parameters
	partial_pooling_no_predictor_fit = dhmc_sample(NoPredictor(radon.county_no, radon.log_radon), t_no_predictor; ad=:ReverseDiff)
	partial_pooling_no_predictor_ndf = posterior_df(partial_pooling_no_predictor_fit; nested=true)
	dhmc_summary(partial_pooling_no_predictor_fit)
end

# ╔═╡ ee748d03-fefc-4d9c-9523-325b94958ef9
let
	a = zeros(nrow(partial_pooling_no_predictor_ndf), length(partial_pooling_no_predictor_ndf.a[1]))
	for i in 1:nrow(partial_pooling_no_predictor_ndf)
		a[i, :] = partial_pooling_no_predictor_ndf.a[i]
	end
	mean(a; dims=1)
end

# ╔═╡ 12d9eb41-e6a0-4525-8483-06d806f0028c
mean(partial_pooling_no_predictor_ndf.a; dims=1)

# ╔═╡ d58141e6-e849-4030-a7df-424aa67daf69
std(partial_pooling_no_predictor_ndf.a)

# ╔═╡ d3b16cce-6dc8-48a3-8a85-6989f90780c4
begin
	gdf = groupby(radon, :county_no)
end

# ╔═╡ 04c9fb2b-9d72-439f-a1c3-32efd4ff3bc2
begin
	by_county_12_2 = combine(gdf, :log_radon => mean)
	by_county_12_2.log_radon_std = combine(gdf, :log_radon => std)[:, :log_radon_std]
	by_county_12_2.obs = [nrow(g) for g in gdf]
	# As in the R script: one standard deviation for all counties, the average of the county sds
	mean_sd = mean(filter(!isnan, by_county_12_2.log_radon_std))
	by_county_12_2.log_radon_se = mean_sd ./ sqrt.(by_county_12_2.obs)
	by_county_12_2.mean_a = mean(partial_pooling_no_predictor_ndf.a)
	by_county_12_2.mean_std = std(partial_pooling_no_predictor_ndf.a)
	# The posterior sd already is the uncertainty in a county's mean
	by_county_12_2.mean_se = std(partial_pooling_no_predictor_ndf.a)
	by_county_12_2
end

# ╔═╡ 71e3bd68-776f-4125-816c-9c1a696d6b76
let
	f = Figure(;size = default_figure_resolution)
	ax = Axis(f[1, 1]; title="...",)
	x_range = 1:nrow(by_county_12_2)
	scatter!(x_range, by_county_12_2.log_radon_mean; color=:darkred)
	for i in x_range
		r = by_county_12_2[i, :]
		lines!([i, i], [r.log_radon_mean - r.log_radon_se, r.log_radon_mean + r.log_radon_se]; color=:gray)
	end
	hlines!(summary_value(dhmc_summary(partial_pooling_no_predictor_fit), :mu_a, :mean); linestyle=:dot)
	f
end

# ╔═╡ dfebaaec-e21b-48e6-86f1-fffff80e8465
let
	f = Figure(;size = default_figure_resolution)
	ax = Axis(f[1, 1]; title="No pooling", xlabel="Sample size in county (log10 scale)",
		ylabel="Sample mean in county", xticks=([0.0, 1.0, 2.0], ["1", "10", "100"]))
	ylims!(0, 3.5)
	x_range = 1:nrow(by_county_12_2)
	for i in x_range
		r = by_county_12_2[i, :]
		lrobs = jitter(log10.(r.obs), 0.05)
		scatter!(lrobs, r.log_radon_mean; color=:darkred)
		lines!([lrobs, lrobs], [r.log_radon_mean - r.log_radon_se, r.log_radon_mean + r.log_radon_se]; color=:gray)
	end
	hlines!(summary_value(dhmc_summary(partial_pooling_no_predictor_fit), :mu_a, :mean); linestyle=:dot)
	f
end

# ╔═╡ 2db5fe47-d8d1-4ac9-b648-97927e8ef4ca
let
	f = Figure(;size = default_figure_resolution)
	ax = Axis(f[1, 1]; title="No pooling", xlabel="Sample size in county (log10 scale)",
		ylabel="Sample mean in county", xticks=([0.0, 1.0, 2.0], ["1", "10", "100"]))
	ylims!(0, 3.3)
	x_range = 1:nrow(by_county_12_2)
	for i in x_range
		r = by_county_12_2[i, :]
		lrobs = jitter(log10.(r.obs), 0.02)
		scatter!(lrobs, r.log_radon_mean; color=:darkred)
		lines!([lrobs, lrobs], [r.log_radon_mean - r.log_radon_se, r.log_radon_mean + r.log_radon_se]; color=:gray)
	end
	hlines!(summary_value(dhmc_summary(partial_pooling_no_predictor_fit), :mu_a, :mean); linestyle=:dot)
	
	ax = Axis(f[1, 2]; title="Multi level model", xlabel="Sample size in county (log10 scale)",
		ylabel="Sample mean in county", xticks=([0.0, 1.0, 2.0], ["1", "10", "100"]))
	ylims!(0, 3.3)
	x_range = 1:nrow(by_county_12_2)
	for i in x_range
		r = by_county_12_2[i, :]
		lrobs = jitter(log10.(r.obs), 0.02)
		scatter!(lrobs, r.mean_a; color=:darkred)
		lines!([lrobs, lrobs], [r.mean_a - r.mean_se, r.mean_a + r.mean_se]; color=:gray)
	end
	hlines!(summary_value(dhmc_summary(partial_pooling_no_predictor_fit), :mu_a, :mean); linestyle=:dot)
	f
end

# ╔═╡ 95ef66c4-70eb-42f0-9b67-4b7d4f5c5462
md" #### Select counties to be used for county plots."

# ╔═╡ 4a8c7346-a43c-451c-b8ba-af1c108cb597
by_county_12_2[36, :]

# ╔═╡ b1727a7d-fa82-4abe-be85-dbd7cf2ef78b
unique(radon.county)[36]

# ╔═╡ acc82240-1584-4799-acaa-0edbac2c2e28
begin
	ctys = [36, 1, 35, 21, 14, 71, 61, 70]
	# Same vertical axis for these counties, as in the R scripts
	y_limits = extrema(radon.log_radon[in.(radon.county_no, Ref(ctys))]) .+ (-0.2, 0.2)
	unique(radon.county)[ctys]
end

# ╔═╡ 609dc4fc-1304-4319-ba2e-4fd6d151b72f
by_county_12_2[ctys, :]

# ╔═╡ 6f035731-1ba1-48d3-9783-948925f54919
md" ### 12.3 Partial pooling with a predictor."

# ╔═╡ af12c745-8b1d-4adf-bad8-11bdb88ba43a
complete_pooling_one_predictor_stan = "
data {
  int<lower=1> N;
  vector[N] x;
  vector[N] y;
}
transformed data {
  matrix[N, 1] cov = [x']';
}
parameters {
  real alpha;
  vector[1] beta;
  real<lower=0> sigma;
}
model {
  sigma ~ cauchy(0, 2.5);
  y ~ normal_id_glm(cov, alpha, beta, sigma);
}
";

# ╔═╡ b71d881e-e585-47d8-a57b-31b493e8b9f9
begin
	struct CompletePooling
		x::Vector{Float64}
		y::Vector{Float64}
	end

	function (m::CompletePooling)(θ)
		(; alpha, beta, sigma) = θ
		logpdf(Cauchy(0, 2.5), sigma) + sum(logpdf.(Normal.(alpha .+ beta[1] .* m.x, sigma), m.y))
	end
end

# ╔═╡ 4cfbc960-5364-5b13-9ef8-12dec36d2755
t_complete_pooling = as((alpha=asℝ, beta=as(Vector, 1), sigma=asℝ₊))

# ╔═╡ e4d17539-0781-5746-95e2-66d40d157d12
begin
	complete_pooling_one_predictor_fit = dhmc_sample(CompletePooling(radon.floor, radon.log_radon), t_complete_pooling)
	complete_pooling_one_predictor_ndf = posterior_df(complete_pooling_one_predictor_fit; nested=true)
	dhmc_summary(complete_pooling_one_predictor_fit)
end

# ╔═╡ f7e27837-4ea2-4279-8de5-b6a13a5d7d34
partial_pooling_one_predictor_stan = "
data {
  int<lower=1> N;
  int<lower=1> J; // number of counties
  array[N] int<lower=1, upper=J> county;
  vector[N] x;
  vector[N] y;
}
transformed data {
  matrix[N, 1] cov = [x']';
}
parameters {
  vector[1] beta;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
  real mu_a;
  vector[J] a;
}
model {
  beta ~ std_normal();
  mu_a ~ std_normal();
  sigma_a ~ cauchy(0, 2.5);
  sigma_y ~ cauchy(0, 2.5);
  
  a ~ normal(mu_a, sigma_a);
  y ~ normal_id_glm(cov, a[county], beta, sigma_y);
}
";

# ╔═╡ a2224412-f288-4b12-9abe-7ed7f9e2d318
begin
	struct PartialPooling
		county::Vector{Int}
		x::Vector{Float64}
		y::Vector{Float64}
	end

	function (m::PartialPooling)(θ)
		(; beta, sigma_a, sigma_y, mu_a, a) = θ
		sum(logpdf.(Normal(), beta)) + logpdf(Normal(), mu_a) +
			logpdf(Cauchy(0, 2.5), sigma_a) + logpdf(Cauchy(0, 2.5), sigma_y) +
			sum(logpdf.(Normal.(mu_a, sigma_a), a)) +
			sum(logpdf.(Normal.(a[m.county] .+ beta[1] .* m.x, sigma_y), m.y))
	end
end

# ╔═╡ 5a544070-91d6-55a8-ae1f-f9e363200d02
t_partial_pooling = as((beta=as(Vector, 1), sigma_a=asℝ₊, sigma_y=asℝ₊, mu_a=asℝ, a=as(Vector, 85)))

# ╔═╡ 2f1f4792-85e9-58b1-8e43-b6307e87f94c
begin
	partial_pooling_one_predictor_fit = dhmc_sample(PartialPooling(radon.county_no, radon.floor, radon.log_radon),
		t_partial_pooling; ad=:ReverseDiff)
	partial_pooling_one_predictor_ndf = posterior_df(partial_pooling_one_predictor_fit; nested=true)
	dhmc_summary(partial_pooling_one_predictor_fit)
end

# ╔═╡ c6ede584-4ea1-4565-a91e-bb316c0ee1f0
size(partial_pooling_one_predictor_ndf.a[1])

# ╔═╡ 7f8aa236-fade-435b-918a-8a3ad507cca1
mean(partial_pooling_one_predictor_ndf.a)

# ╔═╡ a627a5d8-7bd9-4c2f-835d-081b7a1f95f3
size(dhmc_summary(partial_pooling_one_predictor_fit))

# ╔═╡ b3b1b0f2-5c0e-4d1c-9a55-0d6f4f6a1204
md" ##### No pooling: an intercept for each county and a common slope, as `lm(y ~ x + factor(county) - 1)` in R. The first coefficient is the slope."

# ╔═╡ b3b1b0f2-5c0e-4d1c-9a55-0d6f4f6a1203
no_pooling_lm = lm(Float64.([radon.floor radon.county_no .== (1:85)']), radon.log_radon)

# ╔═╡ 315935bd-a3f6-4b06-bc5b-075be31c09a5
begin
	by_county_12_3 = combine(gdf, :log_radon => mean)
	acp = mean(complete_pooling_one_predictor_ndf.alpha)
	bcp = mean(complete_pooling_one_predictor_ndf.beta)[1]
	by_county_12_3.alpha_complete_pool = repeat([acp], nrow(by_county_12_3))
	by_county_12_3.beta_complete_pool = repeat([bcp], nrow(by_county_12_3))
	alpha_partial_pool = dhmc_summary(partial_pooling_one_predictor_fit, [:a]).mean
	beta_partial_pool = repeat([summary_value(dhmc_summary(partial_pooling_one_predictor_fit), "beta.1", :mean)], nrow(by_county_12_3))
	by_county_12_3.alpha_partial_pool = alpha_partial_pool
	by_county_12_3.beta_partial_pool = beta_partial_pool
	by_county_12_3.alpha_no_pool = coef(no_pooling_lm)[2:end]
	by_county_12_3.beta_no_pool = fill(coef(no_pooling_lm)[1], nrow(by_county_12_3))
	by_county_12_3
end

# ╔═╡ dc5b0d74-725b-4009-bc0c-762e9b3a9fc6
by_county_12_3[36, :]

# ╔═╡ 68827fe5-dc42-4fdd-8012-121d4dd68c68
md"
!!! note

`Lac Qui Parle` has only two measurements, so partial pooling pulls its line strongly towards the average."

# ╔═╡ fe30f1d9-e81e-4e2d-bf4f-bea8b1c881ae
let
	fs = [[1, 1], [1, 2], [1, 3], [1, 4], [2, 1], [2, 2], [2, 3], [2, 4]]
	f = Figure(; size=default_figure_resolution)
	x = -0.1:0.01:1.1
	for (ind, g) in enumerate(ctys)
		g = gdf[ctys[ind]]
		c = by_county_12_3[ctys[ind], :]
		ax = Axis(f[fs[ind]...]; title="$(g.county[1])", xlabel="floor", ylabel="log radon level")
		ylims!(y_limits...)
		for r in eachrow(gdf[ctys[ind]])
			scatter!(jitter(r.floor, 0.1), r.log_radon; color=:black)
		end
		lines!(x, c.alpha_complete_pool .+ c.beta_complete_pool .* x; linestyle=:dash)
		lines!(x, c.alpha_partial_pool .+ c.beta_partial_pool .* x; color=:darkred)
	end
	f
end	

# ╔═╡ ae2dde4b-ce4e-4753-bfdd-6aef0cd20e8d
gdf[ctys[1]]

# ╔═╡ a7c908eb-b7b1-4eea-8d73-0e9a4e189b3e
by_county_12_3[ctys, :]

# ╔═╡ 8145d748-cd76-4f92-a711-8f2a1dfd77cb
md" ##### R results for `alpha_partial_pool` (varying intercepts, with `floor`)

# A tibble: 8 × 10
  variable  mean median     sd    mad    q5   q95  rhat ess_bulk ess_tail
  <chr>    <dbl>  <dbl>  <dbl>  <dbl> <dbl> <dbl> <dbl>    <dbl>    <dbl>
1 a[36]    1.87   1.87  0.295  0.296  1.41   2.37  1.00    6182.    3002.
2 a[1]     1.18   1.19  0.262  0.263  0.749  1.60  1.00    9845.    3045.
3 a[35]    1.08   1.08  0.223  0.223  0.721  1.45  1.00    8368.    2897.
4 a[21]    1.63   1.63  0.200  0.192  1.30   1.96  1.00    9463.    2408.
5 a[14]    1.83   1.83  0.176  0.180  1.55   2.13  1.00    8238.    2808.
6 a[71]    1.48   1.48  0.141  0.139  1.25   1.71  1.00    9062.    2638.
7 a[61]    1.20   1.20  0.126  0.126  0.994  1.41  1.00   11905.    2275.
8 a[70]    0.889  0.889 0.0714 0.0723 0.774  1.01  1.00    4924.    3075.
";

# ╔═╡ 8f1a6252-7471-489e-b487-365e03b9fd15
gdf[36]

# ╔═╡ 37a7a4a8-0ecc-4124-8ea4-ad7e13599a88
l36 = lm(@formula(log_radon ~ 1 + floor), gdf[36])

# ╔═╡ d6ea1669-828f-4ade-b538-977266a0a985
typeof(l36)

# ╔═╡ ef8a7bfe-9078-43c7-a428-387a68db7c87
begin
	lms = typeof(l36)[]
	for i in 1:85
		append!(lms, [lm(@formula(log_radon ~ 1 + floor), gdf[i])])
	end
	coef.(lms[ctys])
end

# ╔═╡ bd386faf-9656-45ef-ae87-ed02b9d2dbea
md"
!!! note
Complete and partial pooling from the DynamicHMC models, no pooling from `no_pooling_lm`. This is figure 12.4 in the book."

# ╔═╡ 03795e4d-9d39-4ff1-8020-97173edd1e23
let
	fs = [[1, 1], [1, 2], [1, 3], [1, 4], [2, 1], [2, 2], [2, 3], [2, 4]]
	f = Figure(; size=default_figure_resolution)
	x = -0.1:0.01:1.1
	local cpool, ppool, npool
	for (ind, g) in enumerate(ctys)
		g = gdf[ctys[ind]]
		c = by_county_12_3[ctys[ind], :]
		ax = Axis(f[fs[ind]...]; title="$(g.county[1])", xlabel="floor", ylabel="log radon level")
		ylims!(y_limits...)
		for r in eachrow(gdf[ctys[ind]])
			scatter!(jitter(r.floor, 0.1), r.log_radon; color=:black)
		end
		cpool = lines!(x, c.alpha_complete_pool .+ c.beta_complete_pool .* x; linestyle=:dash)
		ppool = lines!(x, c.alpha_partial_pool .+ c.beta_partial_pool .* x; color=:darkred)
		npool = lines!(x, c.alpha_no_pool .+ c.beta_no_pool .* x; color=:darkblue)
	end
	Legend(f[1:2, 5], [cpool, ppool, npool], ["Complete pooling", "Partial pooling", "No pooling"])
	f
end	

# ╔═╡ 3db18970-ee19-4a7a-96b0-67d96de46447
md"
!!! note
Here the no pooling lines come from a separate regression for each county, so the slopes differ too."

# ╔═╡ 5b0d4b4a-5595-4668-bed1-f98d5c1d5a64
let
	fs = [[1, 1], [1, 2], [1, 3], [1, 4], [2, 1], [2, 2], [2, 3], [2, 4]]
	f = Figure(; size=default_figure_resolution)
	x = -0.1:0.01:1.1
	local cpool, ppool, npool
	for (ind, g) in enumerate(ctys)
		g = gdf[ctys[ind]]
		c = by_county_12_3[ctys[ind], :]
		ax = Axis(f[fs[ind]...]; title="$(g.county[1])", xlabel="floor", ylabel="log radon level")
		ylims!(y_limits...)
		for r in eachrow(gdf[ctys[ind]])
			scatter!(jitter(r.floor, 0.1), r.log_radon; color=:black)
		end
		cpool = lines!(x, c.alpha_complete_pool .+ c.beta_complete_pool .* x; linestyle=:dash)
		ppool = lines!(x, c.alpha_partial_pool .+ c.beta_partial_pool .* x; color=:darkred)
		npool = lines!(x, coef(lms[ctys[ind]])[1] .+  coef(lms[ctys[ind]])[2] .* x; color=:darkblue)
	end
	Legend(f[1:2, 5], [cpool, ppool, npool], ["Complete pooling", "Partial pooling", "No pooling"])
	f
end	

# ╔═╡ b423fa90-bd50-468e-9c38-1572ddf85aeb
md" ### 12.4 Quickly fitting multilevel models."

# ╔═╡ b45e5353-9c38-42b7-9a1f-7707508bfc19
md" #### See the use of MixedModels.jl in above sections."

# ╔═╡ 1a21032a-3d85-45a2-bb8b-a2ec264d7ce4
md" ### 12.5 Five ways to write the same model."

# ╔═╡ 1b699afc-e150-4702-ac29-216606336d65
full_model = fit(MixedModel, @formula(log_radon ~ floor + log_uranium + (1|county)), radon; REML=true)

# ╔═╡ 1f2ca7f2-8292-4594-8679-f0a6fc5f910c
display(full_model)

# ╔═╡ 24f53ddb-3e2d-4752-9447-a9d82c0feec1
ranef(full_model)[1][1:end]

# ╔═╡ 8ac2e1fd-8c93-4a2d-9366-3f6223ac7ed6
coef(full_model)[1] .+ ranef(full_model)[1][1:end]

# ╔═╡ 0cc51876-d096-41f2-a8aa-463b1196cc68
gdf[85]

# ╔═╡ e87a5387-cd29-4589-8cf2-040380979c6b
y_x_stan = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  vector[2] beta;
  real<lower=0> sigma;
}
model {
	sigma ~ cauchy(0, 2.5);
  y ~ normal(beta[1] + beta[2] * x, sigma);
}";

# ╔═╡ 7b939f71-76a4-43c8-a32e-f2e085dacc0c
begin
	struct YX
		x::Vector{Float64}
		y::Vector{Float64}
	end

	function (m::YX)(θ)
		(; beta, sigma) = θ
		logpdf(Cauchy(0, 2.5), sigma) + sum(logpdf.(Normal.(beta[1] .+ beta[2] .* m.x, sigma), m.y))
	end
end

# ╔═╡ 0a647548-5798-52fb-b232-726e02db3b2a
t_y_x = as((beta=as(Vector, 2), sigma=asℝ₊))

# ╔═╡ c0a92691-5221-5da5-8bdb-c8e5600f1763
begin
	y_x_fit = dhmc_sample(YX(radon.floor, radon.log_radon), t_y_x)
	y_x_ndf = posterior_df(y_x_fit; nested=true)
	dhmc_summary(y_x_fit)
end

# ╔═╡ db1cb576-6687-53bd-b3d0-570e1ef4a7ff
md"### 12.6 Group-level predictors."

# ╔═╡ bcf8a5b7-3e8b-586d-8611-4d440e88d689
md"The soil uranium in the county is a predictor for the county intercepts. This is `full_model` above, now with DynamicHMC. The county intercepts are `a[j] ~ normal(g_0 + g_1 * u[j], sigma_a)`. The program writes them as `g_0 + g_1 * u[j] + sigma_a * eta[j]`, with standard normal `eta[j]`. That is the same model, but it samples much better because `sigma_a` is small. In 12 runs of Stan, the direct form had R_hat values up to 1.1, and this form none above 1.01. There are no explicit priors on the other parameters, so they have flat priors."

# ╔═╡ cd6c7b85-d4e5-5bfb-b24d-a1abccba41ad
counties = minnesota_radon().counties

# ╔═╡ 4919b1c2-a720-5cf3-bd71-1254c14aac02
radon_u_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of counties
	array[N] int<lower=1, upper=J> county;
	vector[N] x;                             // floor
	vector[J] u;                             // log uranium of the counties
	vector[N] y;
}
parameters {
	real b;
	real g_0;
	real g_1;
	real<lower=0> sigma_a;
	real<lower=0> sigma_y;
	vector[J] eta;                           // standardized county errors
}
transformed parameters {
	vector[J] a = g_0 + g_1 * u + sigma_a * eta;
}
model {
	eta ~ std_normal();                      // so a ~ normal(g_0 + g_1 * u, sigma_a)
	y ~ normal(a[county] + b * x, sigma_y);
}";

# ╔═╡ 2f02777b-e5ed-56e7-ba23-03650c1b41bd
begin
	struct RadonU
		county::Vector{Int}
		x::Vector{Float64}
		u::Vector{Float64}
		y::Vector{Float64}
	end

	# The `transformed parameters` block
	county_intercepts(m::RadonU, θ) = θ.g_0 .+ θ.g_1 .* m.u .+ θ.sigma_a .* θ.eta

	function (m::RadonU)(θ)
		a = county_intercepts(m, θ)
		sum(logpdf.(Normal(), θ.eta)) +          # so a ~ normal(g_0 + g_1 * u, sigma_a)
			sum(logpdf.(Normal.(a[m.county] .+ θ.b .* m.x, θ.sigma_y), m.y))
	end
end

# ╔═╡ 3d1b69ae-9958-5336-9b24-f25ff7268737
t_radon_u = as((b=asℝ, g_0=asℝ, g_1=asℝ, sigma_a=asℝ₊, sigma_y=asℝ₊, eta=as(Vector, 85)))

# ╔═╡ 616e7fcc-53ce-59c5-b767-ebdda74fc21e
begin
	radon_u = RadonU(radon.county_no, radon.floor, counties.log_uranium, radon.log_radon)
	fit_u = dhmc_sample(radon_u, t_radon_u; ad=:ReverseDiff)
	post_u = posterior_df(θ -> (; a=county_intercepts(radon_u, θ)), fit_u)
	compare_estimates(full_model, post_u, [:g_0, :b, :g_1]; label="dhmc")
end

# ╔═╡ 643c5ed3-331c-58c9-99ea-be33b08b038d
model_summary(post_u, [:g_0, :g_1, :b, :sigma_a, :sigma_y])

# ╔═╡ e40281cd-3f6f-5121-bb03-7c1997b3edc8
md"The variation between the counties is now much smaller: `sigma_a` is about 0.16, and it was about 0.33 without uranium."

# ╔═╡ 3d475a89-e562-5c94-89bf-c9443084f6b9
a_u = Matrix(post_u[:, ["a.$j" for j in 1:nrow(counties)]]);   # a row per draw, a column per county

# ╔═╡ c2909aa7-546f-58ba-b6d1-e82d198fc96c
md" ###### Figure 12.5. Partial pooling without (gray) and with (red) the county-level predictor."

# ╔═╡ f41bf0eb-9a89-5927-b308-22dc44291abc
let
	f = Figure(; size=default_figure_resolution)
	x = [-0.1, 1.1]
	for (i, j) in enumerate(ctys)
		ax = Axis(f[fldmod1(i, 4)...]; title=counties.name[j], xlabel="floor", ylabel="log radon level", limits=(x..., y_limits...))
		c = by_county_12_3[j, :]
		scatter!(ax, jitter.(gdf[j].floor, 0.05), gdf[j].log_radon; color=:black, markersize=6)
		lines!(ax, x, c.alpha_partial_pool .+ c.beta_partial_pool .* x; color=:gray)
		lines!(ax, x, mean(a_u[:, j]) .+ mean(post_u.b) .* x; color=:darkred, linewidth=2)
	end
	f
end

# ╔═╡ 0ea78201-1af3-5492-b747-e22f42d45d4f
md" ###### Figure 12.6. The county intercepts, with one standard deviation, against the uranium level."

# ╔═╡ 1c1409e2-2030-5f14-b1bc-2bd8f13a668a
let
	f = Figure(; size=(800, 500))
	ax = Axis(f[1, 1]; xlabel="County-level uranium measure (log)", ylabel="Regression intercept")
	u = counties.log_uranium
	a_mean, a_sd = vec(mean(a_u; dims=1)), vec(std(a_u; dims=1))
	rangebars!(ax, u, a_mean .- a_sd, a_mean .+ a_sd; color=:gray)
	scatter!(ax, u, a_mean; color=:black, markersize=7)
	lines!(ax, collect(extrema(u)), mean(post_u.g_0) .+ mean(post_u.g_1) .* collect(extrema(u)); color=:darkred)
	f
end

# ╔═╡ c794fa8e-f215-5a24-af88-1bb9ea355c4f
md"### 12.8 Predictions for new observations and new groups."

# ╔═╡ cef6f4cb-8ccd-5a66-ae4f-eb52529a516f
md"The script starts with the election forecast of section 7.3, which is in the notebook of chapter 7. The predictions below use the posterior draws, so they include the uncertainty in all parameters. The script keeps the parameters fixed at their estimates."

# ╔═╡ a0877d21-98cb-5156-a83c-4ee8203fc309
md" ##### A new house without basement (`x = 1`) in county 26, Hennepin: quantiles of the log radon level, and the average radon level."

# ╔═╡ 3413de62-3931-5b6f-a0d4-3de3ba474b65
begin
	Random.seed!(128)
	log_radon_26 = rand.(Normal.(a_u[:, 26] .+ post_u.b, post_u.sigma_y))
	(quantiles=round.(quantile(log_radon_26, [0.25, 0.5, 0.75]); digits=2), mean_radon=round(mean(exp.(log_radon_26)); digits=2))
end

# ╔═╡ 1710567c-2864-5ff3-88bd-9ce00ee17a8e
md" ##### A new house without basement in a new county with an average uranium level. First a new county intercept, then a new measurement."

# ╔═╡ c822cde9-b6ad-5d5a-a131-4a1bbc5744dd
let
	Random.seed!(129)
	a_new = rand.(Normal.(post_u.g_0 .+ post_u.g_1 .* mean(counties.log_uranium), post_u.sigma_a))
	log_radon_new = rand.(Normal.(a_new .+ post_u.b, post_u.sigma_y))
	(quantiles=round.(quantile(log_radon_new, [0.25, 0.5, 0.75]); digits=2),
		radon_quantiles=round.(quantile(exp.(log_radon_new), [0.25, 0.5, 0.75]); digits=2))
end

# ╔═╡ b3a91c4d-d35a-5c75-b296-7ce8f70d8950
md" ##### Nonlinear predictions: the average radon level of the houses in Hennepin county, if 90% of them have a basement."

# ╔═╡ 565cffd4-2cb7-58e9-94a5-618060079501
let
	Random.seed!(130)
	basement = mean(exp.(rand.(Normal.(a_u[:, 26], post_u.sigma_y))))
	no_basement = mean(exp.(log_radon_26))
	(basement=round(basement; digits=2), no_basement=round(no_basement; digits=2),
		all_houses=round(0.9 * basement + 0.1 * no_basement; digits=2))
end

# ╔═╡ 2f2385b9-bcbc-5f2f-8bc5-d29eb518f208
md"The script has the average with a basement in both terms of the last sum, which must be a typing error."



# ╔═╡ cc1f6a35-2152-5a63-a449-25de7b889488
md" ### Comparison with Stan."

# ╔═╡ 11880cc2-609e-52b4-9e5f-430264c447e2
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ 234ef17d-aeb9-5cd1-a1ba-a86a04ccbbe3
stan_results = if compare_stan
	radon_data = (N=nrow(radon), J=85, county=radon.county_no, x=radon.floor, u=counties.log_uranium, y=radon.log_radon)
	# The parameters without the standardized county errors `eta`
	[
		compare_with_stan("no predictor", partial_pooling_no_predictor_stan, radon_data, posterior_df(partial_pooling_no_predictor_fit)),
		compare_with_stan("complete pooling", complete_pooling_one_predictor_stan, radon_data, posterior_df(complete_pooling_one_predictor_fit)),
		compare_with_stan("partial pooling", partial_pooling_one_predictor_stan, radon_data, posterior_df(partial_pooling_one_predictor_fit)),
		compare_with_stan("y ~ x", y_x_stan, radon_data, posterior_df(y_x_fit)),
		compare_with_stan("uranium", radon_u_stan, radon_data, post_u; params=[:b, :g_0, :g_1, :sigma_a, :sigma_y, :a]),
	]
end;

# ╔═╡ d31ffeca-e018-5841-867c-aac2efa6527c
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ 07fe8246-988a-50bb-b7a2-0748d9c6a07b
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ 54989093-9976-5121-b890-34fc90503c62
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─eb7ea04a-da52-4e69-ac3e-87dc7f014652
# ╟─cf39df58-3371-4535-88e4-f3f6c0404500
# ╠═0616ece8-ccf8-4281-bfed-9c1192edf88e
# ╟─4755dab0-d228-41d3-934a-56f2863a5652
# ╠═5084b8f0-65ac-4704-b1fc-2a9008132bd7
# ╠═d7753cf6-7452-421a-a3ec-76e07646f808
# ╠═550371ad-d411-4e66-9d63-7329322c6ea1
# ╟─5d8ae079-7443-5dc6-95c5-c8f98f7559b3
# ╠═7cb785cd-9fac-5c73-a1b6-9df7115ff289
# ╠═8c277011-2459-5348-a90c-6ee61ca09f7a
# ╠═e157be84-f554-4e02-924b-f60334ab50bf
# ╠═eddf42b9-5629-4ae7-927d-e47ce6e36558
# ╠═1ad4e27e-f8fe-4138-b763-81b516a153e9
# ╠═0e729c44-2a01-4d2e-b99c-1da6931f68c2
# ╠═a7e1d46b-95fd-4135-9f7d-1c1233666e34
# ╟─42e94333-4cba-4c5e-b761-1bba53d7a8b3
# ╠═c5ecab52-4413-444f-9d82-6055f5cbe8a2
# ╠═dd6cb0bb-6184-43d3-8325-120305ad32aa
# ╠═4596bdac-8791-41e7-b953-ba2447f72996
# ╠═4f99762a-eea9-4a39-83b3-f75aca986f22
# ╠═2fb0b042-4fb2-47cc-a39b-3f0b1a9404ee
# ╠═c2f30632-c733-4406-ba8b-d01a86315f56
# ╟─5eee5d0e-2feb-4b89-b270-04531f0078fd
# ╠═d1813ac6-865f-4a64-8031-4c27cdbbeb13
# ╠═96fdf0a7-d13b-4db4-b03a-277ad79adf84
# ╠═b00ebe2e-5224-5880-acee-fe5641465389
# ╠═9ed25072-d753-58db-b432-f180fca13e88
# ╠═ee748d03-fefc-4d9c-9523-325b94958ef9
# ╠═12d9eb41-e6a0-4525-8483-06d806f0028c
# ╠═d58141e6-e849-4030-a7df-424aa67daf69
# ╠═d3b16cce-6dc8-48a3-8a85-6989f90780c4
# ╠═04c9fb2b-9d72-439f-a1c3-32efd4ff3bc2
# ╠═71e3bd68-776f-4125-816c-9c1a696d6b76
# ╠═dfebaaec-e21b-48e6-86f1-fffff80e8465
# ╠═2db5fe47-d8d1-4ac9-b648-97927e8ef4ca
# ╟─95ef66c4-70eb-42f0-9b67-4b7d4f5c5462
# ╠═4a8c7346-a43c-451c-b8ba-af1c108cb597
# ╠═b1727a7d-fa82-4abe-be85-dbd7cf2ef78b
# ╠═acc82240-1584-4799-acaa-0edbac2c2e28
# ╠═609dc4fc-1304-4319-ba2e-4fd6d151b72f
# ╟─6f035731-1ba1-48d3-9783-948925f54919
# ╠═af12c745-8b1d-4adf-bad8-11bdb88ba43a
# ╠═b71d881e-e585-47d8-a57b-31b493e8b9f9
# ╠═4cfbc960-5364-5b13-9ef8-12dec36d2755
# ╠═e4d17539-0781-5746-95e2-66d40d157d12
# ╠═f7e27837-4ea2-4279-8de5-b6a13a5d7d34
# ╠═a2224412-f288-4b12-9abe-7ed7f9e2d318
# ╠═5a544070-91d6-55a8-ae1f-f9e363200d02
# ╠═2f1f4792-85e9-58b1-8e43-b6307e87f94c
# ╠═c6ede584-4ea1-4565-a91e-bb316c0ee1f0
# ╠═7f8aa236-fade-435b-918a-8a3ad507cca1
# ╠═a627a5d8-7bd9-4c2f-835d-081b7a1f95f3
# ╟─b3b1b0f2-5c0e-4d1c-9a55-0d6f4f6a1204
# ╠═b3b1b0f2-5c0e-4d1c-9a55-0d6f4f6a1203
# ╠═315935bd-a3f6-4b06-bc5b-075be31c09a5
# ╠═dc5b0d74-725b-4009-bc0c-762e9b3a9fc6
# ╟─68827fe5-dc42-4fdd-8012-121d4dd68c68
# ╠═fe30f1d9-e81e-4e2d-bf4f-bea8b1c881ae
# ╠═ae2dde4b-ce4e-4753-bfdd-6aef0cd20e8d
# ╠═a7c908eb-b7b1-4eea-8d73-0e9a4e189b3e
# ╠═8145d748-cd76-4f92-a711-8f2a1dfd77cb
# ╠═8f1a6252-7471-489e-b487-365e03b9fd15
# ╠═37a7a4a8-0ecc-4124-8ea4-ad7e13599a88
# ╠═d6ea1669-828f-4ade-b538-977266a0a985
# ╠═ef8a7bfe-9078-43c7-a428-387a68db7c87
# ╟─bd386faf-9656-45ef-ae87-ed02b9d2dbea
# ╠═03795e4d-9d39-4ff1-8020-97173edd1e23
# ╟─3db18970-ee19-4a7a-96b0-67d96de46447
# ╠═5b0d4b4a-5595-4668-bed1-f98d5c1d5a64
# ╟─b423fa90-bd50-468e-9c38-1572ddf85aeb
# ╟─b45e5353-9c38-42b7-9a1f-7707508bfc19
# ╟─1a21032a-3d85-45a2-bb8b-a2ec264d7ce4
# ╠═1b699afc-e150-4702-ac29-216606336d65
# ╠═1f2ca7f2-8292-4594-8679-f0a6fc5f910c
# ╠═24f53ddb-3e2d-4752-9447-a9d82c0feec1
# ╠═8ac2e1fd-8c93-4a2d-9366-3f6223ac7ed6
# ╠═0cc51876-d096-41f2-a8aa-463b1196cc68
# ╠═e87a5387-cd29-4589-8cf2-040380979c6b
# ╠═7b939f71-76a4-43c8-a32e-f2e085dacc0c
# ╠═0a647548-5798-52fb-b232-726e02db3b2a
# ╠═c0a92691-5221-5da5-8bdb-c8e5600f1763
# ╟─db1cb576-6687-53bd-b3d0-570e1ef4a7ff
# ╟─bcf8a5b7-3e8b-586d-8611-4d440e88d689
# ╠═cd6c7b85-d4e5-5bfb-b24d-a1abccba41ad
# ╠═4919b1c2-a720-5cf3-bd71-1254c14aac02
# ╠═2f02777b-e5ed-56e7-ba23-03650c1b41bd
# ╠═3d1b69ae-9958-5336-9b24-f25ff7268737
# ╠═616e7fcc-53ce-59c5-b767-ebdda74fc21e
# ╠═643c5ed3-331c-58c9-99ea-be33b08b038d
# ╟─e40281cd-3f6f-5121-bb03-7c1997b3edc8
# ╠═3d475a89-e562-5c94-89bf-c9443084f6b9
# ╟─c2909aa7-546f-58ba-b6d1-e82d198fc96c
# ╠═f41bf0eb-9a89-5927-b308-22dc44291abc
# ╟─0ea78201-1af3-5492-b747-e22f42d45d4f
# ╠═1c1409e2-2030-5f14-b1bc-2bd8f13a668a
# ╟─c794fa8e-f215-5a24-af88-1bb9ea355c4f
# ╟─cef6f4cb-8ccd-5a66-ae4f-eb52529a516f
# ╟─a0877d21-98cb-5156-a83c-4ee8203fc309
# ╠═3413de62-3931-5b6f-a0d4-3de3ba474b65
# ╟─1710567c-2864-5ff3-88bd-9ce00ee17a8e
# ╠═c822cde9-b6ad-5d5a-a131-4a1bbc5744dd
# ╟─b3a91c4d-d35a-5c75-b296-7ce8f70d8950
# ╠═565cffd4-2cb7-58e9-94a5-618060079501
# ╟─2f2385b9-bcbc-5f2f-8bc5-d29eb518f208
# ╟─cc1f6a35-2152-5a63-a449-25de7b889488
# ╟─11880cc2-609e-52b4-9e5f-430264c447e2
# ╠═234ef17d-aeb9-5cd1-a1ba-a86a04ccbbe3
# ╠═d31ffeca-e018-5841-867c-aac2efa6527c
# ╟─07fe8246-988a-50bb-b7a2-0748d9c6a07b
# ╠═54989093-9976-5121-b890-34fc90503c62
