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
md"## 13-Multilevel linear models: varying slopes, non-nested models, and other complexities."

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

# ╔═╡ f32b407f-968b-5c18-a1f7-9a7a4645b13f
md"""
This is the DynamicHMC version of the chapter 13 notebook in ARMCmdStanPluto.jl. Below each Stan program is its translation: a struct with the data, a method that returns the log density, and a transformation with the constraints of the parameters.

The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation.
"""

# ╔═╡ 614b186e-a7a1-513b-a011-7a16a8ab404f
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ f21fd1ce-168f-5da9-9eeb-89725ee95546
if compare_stan
	using CmdStan
end

# ╔═╡ e157be84-f554-4e02-924b-f60334ab50bf
md"### 13.1 Varying intercepts and slopes."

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

# ╔═╡ 8e32db5a-0135-4e58-b28f-bb909808860a
md" ##### Counties used for plotting."

# ╔═╡ d44841ab-1d07-488b-91a3-b4db544ffa58
begin
	ctys = [36, 1, 35, 21, 14, 71, 61, 70]
	unique(radon.county)[ctys]
end

# ╔═╡ 8fdfa595-239e-478f-aedb-c40cd39257a7
md" ##### Create a grouped dataframe for radon data."

# ╔═╡ 370439ad-bea0-437c-9d3f-37452ecc1404
gdf = groupby(radon, :county_no)

# ╔═╡ 686f281a-8c45-4a04-9aec-c04a62ed5583
md" ##### Complete pooling for intercept and slope (no per county effects)."

# ╔═╡ 4b4fb71d-9ae2-486e-a8a9-ba9bbe872964
cp_is_lm = lm(@formula(log_radon ~ 1 + floor), radon)

# ╔═╡ 990055b5-abfd-4f5f-9f25-7bf040f338f6
md" ##### Partial pooling, varying intercepts, no predictor."

# ╔═╡ 90653162-a56a-48e0-85bc-20cab8c62730
pp_i_mm = fit(MixedModel, @formula(log_radon ~ (1 | county)), radon; REML=true)

# ╔═╡ e66a396e-62e6-401c-b58c-f8a03702727f
ranef(pp_i_mm)

# ╔═╡ f5e62752-c0fb-42ea-aa9c-ec8a0f63528f
md" ##### No pooling, per county intercept and slope."

# ╔═╡ 4813e99f-1509-477f-8a37-9a28ed928f47
begin
	np_is_lm = typeof(cp_is_lm)[]
	for i in 1:85
		append!(np_is_lm, [lm(@formula(log_radon ~ 1 + floor), gdf[i])])
	end
	coef.(np_is_lm[ctys])
end

# ╔═╡ 3e0ba1e9-7e90-466c-80cb-e02e68bf7e64
np_is_lm[36]

# ╔═╡ ed2e68eb-8322-41d7-834d-f1e6013b4524
m0_stan = "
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
}";

# ╔═╡ 7da793e3-e807-4309-9d6d-6a25c22439bd
begin
	struct M0
		county::Vector{Int}
		x::Vector{Float64}
		y::Vector{Float64}
	end

	function (m::M0)(θ)
		(; beta, sigma_a, sigma_y, mu_a, a) = θ
		sum(logpdf.(Normal(), beta)) + logpdf(Normal(), mu_a) +
			logpdf(Cauchy(0, 2.5), sigma_a) + logpdf(Cauchy(0, 2.5), sigma_y) +
			sum(logpdf.(Normal.(mu_a, sigma_a), a)) +
			sum(logpdf.(Normal.(a[m.county] .+ beta[1] .* m.x, sigma_y), m.y))
	end
end

# ╔═╡ 3f8be99e-85fb-5593-9b0c-2aded4874e07
t_m0 = as((beta=as(Vector, 1), sigma_a=asℝ₊, sigma_y=asℝ₊, mu_a=asℝ, a=as(Vector, 85)))

# ╔═╡ 67c54b8e-b68d-597b-bee7-24fb8a486c21
begin
	# ReverseDiff is faster than the default ForwardDiff for models with many parameters
	m0_fit = dhmc_sample(M0(radon.county_no, radon.floor, radon.log_radon), t_m0; ad=:ReverseDiff)
	m0_ndf = posterior_df(m0_fit; nested=true)
	dhmc_summary(m0_fit)
end

# ╔═╡ 144f7ad7-c18a-446c-a67c-de677c71baf9
sel_ctys = dhmc_summary(m0_fit, [:a])[ctys, :]

# ╔═╡ 42e94333-4cba-4c5e-b761-1bba53d7a8b3
md" #### Estimates using MixedModels.jl."

# ╔═╡ 3a3f151e-c225-499a-8560-c4c5e92b718d
m1 = fit(MixedModel, @formula(log_radon ~ 1 + (1|county)), radon; REML=true)

# ╔═╡ 94ef4d5a-04ec-4441-b15b-fe51404561b9
begin
	by_county_13_1 = combine(gdf, :log_radon => mean)
	by_county_13_1.obs = [nrow(g) for g in gdf]
	by_county_13_1.log_radon_std = combine(gdf, :log_radon => std)[:, :log_radon_std]
	by_county_13_1.log_radon_se = by_county_13_1.log_radon_std ./ sqrt.(by_county_13_1.obs)
	for r in eachrow(by_county_13_1)
		if isnan(r.log_radon_std)
			r.log_radon_std = std(radon.log_radon)
			r.log_radon_se = std(radon.log_radon) ./ sqrt.(r.obs)
		end
	end
	by_county_13_1.log_uranium_mean = combine(gdf, :log_uranium => mean)[:, :log_uranium_mean]
	by_county_13_1.intercept = (coef(m1)[1] .+ ranef(m1)[1])[1, :]
	by_county_13_1[ctys,:]
end

# ╔═╡ 9e25248c-b9d2-4ffc-9cb8-cf0eb7344889
print(m1)

# ╔═╡ f85492aa-2518-401d-a514-e571cd738877
coef(m1)

# ╔═╡ 6a41a617-15b1-4800-bfac-f8a9535339f4
ranef(m1)

# ╔═╡ dd6cb0bb-6184-43d3-8325-120305ad32aa
m3 = fit(MixedModel, @formula(log_radon ~ floor + (1 + floor|county)), radon; REML=true)

# ╔═╡ e980df72-445a-490b-a71b-f96af895a94b
print(m3)

# ╔═╡ ebc6a7fa-461c-443c-9813-2ab7d678f082
coef(m3)

# ╔═╡ 2943d567-3cb5-4e06-9fe7-2f8256740f97
ranef(m3)

# ╔═╡ 1f84b706-c19d-4b22-b6f7-448c9b362c19
begin
	by_county_13_3 = combine(gdf, :log_radon => mean)
	by_county_13_3.log_uranium_mean = combine(gdf, :log_uranium => mean)[:, :log_uranium_mean]
	by_county_13_3.log_radon_std = combine(gdf, :log_radon => std)[:, :log_radon_std]
	by_county_13_3.obs = [nrow(g) for g in gdf]
	by_county_13_3.log_radon_se = by_county_13_1.log_radon_std ./ sqrt.(by_county_13_1.obs)
	for r in eachrow(by_county_13_1)
		if isnan(r.log_radon_std)
			r.log_radon_std = std(radon.log_radon)
			r.log_radon_se = std(radon.log_radon) ./ sqrt.(r.obs)
		end
	end
	by_county_13_3.intercept = (coef(m3) .+ ranef(m3)[1])[1, :]
	by_county_13_3.beta_floor = (coef(m3) .+ ranef(m3)[1])[2, :]
	by_county_13_3
end

# ╔═╡ a5c3f328-27fd-409f-b739-b18736798d72
m4 = fit(MixedModel, @formula(log_radon ~ log_uranium + log_uranium*floor + (1 + floor|county)), radon; REML=true)

# ╔═╡ 3c74730a-e1e8-47d6-b440-89714b826897
print(m4)

# ╔═╡ c62f1f59-7658-4146-81fe-74164410b87d
ranef(m4)

# ╔═╡ 7276b462-30c7-5b51-abc6-84acee0794d6
md" #### Varying intercepts and slopes with DynamicHMC.jl."

# ╔═╡ c5133b57-ea5b-5a52-8cfc-6d3805fed46c
md"This model is used for `m3`, for `m4`, and for the earnings in section 13.4. The intercepts and slopes of the groups have a bivariate normal distribution, with a correlation. They are written with standard normal `eta`, which samples well when the variation between the groups is small. The standard deviations `sigma_B` have half-normal priors with scale `prior_scale`, and the other parameters flat priors. The Stan program has the Cholesky factor `R` of the 2 x 2 correlation matrix as a parameter. The translation has the correlation `rho` itself, with a uniform prior between -1 and 1, which is the same distribution."

# ╔═╡ 5fcee020-725c-57e6-bb11-5d75d8df23ef
vary_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of groups
	int<lower=1> L;                          // number of group-level predictors, with the constant
	array[N] int<lower=1, upper=J> group;
	vector[N] x;
	matrix[J, L] U;                          // group-level predictors; the first column is 1
	vector[N] y;
	vector<lower=0>[2] prior_scale;
}
parameters {
	matrix[2, L] G;                          // group-level coefficients, for the intercepts and the slopes
	vector<lower=0>[2] sigma_B;
	cholesky_factor_corr[2] R;
	real<lower=0> sigma_y;
	matrix[2, J] eta;                        // standardized group errors
}
transformed parameters {
	// B[j] is the intercept and the slope of group j: multivariate normal, with mean U[j] * G'
	matrix[J, 2] B = U * G' + (diag_pre_multiply(sigma_B, R) * eta)';
}
model {
	to_vector(eta) ~ std_normal();
	R ~ lkj_corr_cholesky(1);                // uniform correlation
	sigma_B ~ normal(0, prior_scale);
	y ~ normal(B[group, 1] + B[group, 2] .* x, sigma_y);
}
generated quantities {
	real rho = R[2, 1];                      // correlation of intercepts and slopes
}";

# ╔═╡ de41a946-3efc-5bac-bf22-6bc62fb7fe47
begin
	struct Vary
		group::Vector{Int}
		x::Vector{Float64}
		U::Matrix{Float64}
		y::Vector{Float64}
		prior_scale::Vector{Float64}
	end

	# Group errors with standard deviations `sigma` and correlation `rho`, from the standardized
	# errors `eta`: one vector for the intercepts and one for the slopes
	vary(sigma, rho, eta) =
		(sigma[1] .* eta[1, :], sigma[2] .* (rho .* eta[1, :] .+ sqrt(1 - rho^2) .* eta[2, :]))

	# The intercepts and the slopes of the groups, the columns of `B` in the Stan program
	function group_coefficients(m::Vary, θ)
		e1, e2 = vary(θ.sigma_B, θ.rho, θ.eta)
		(m.U * θ.G[1, :] .+ e1, m.U * θ.G[2, :] .+ e2)
	end

	function (m::Vary)(θ)
		b1, b2 = group_coefficients(m, θ)
		sum(logpdf.(Normal(), θ.eta)) + sum(logpdf.(Normal.(0, m.prior_scale), θ.sigma_B)) +
			sum(logpdf.(Normal.(b1[m.group] .+ b2[m.group] .* m.x, θ.sigma_y), m.y))
	end
end

# ╔═╡ b213974f-7615-570e-bba3-6e9d5f89fbf8
# For `J` groups and `L` group-level predictors, with the constant
t_vary(J, L) = as((G=as(Array, 2, L), sigma_B=as(Vector, asℝ₊, 2), rho=as_interval(-1, 1), sigma_y=asℝ₊, eta=as(Array, 2, J)))

# ╔═╡ 22b9f5f2-0182-5d69-b9c7-28ac4a52be1f
# The draws, with `B`: a row for each group, with its intercept and slope
vary_df(m, fit) = posterior_df(θ -> (; B=hcat(group_coefficients(m, θ)...)), fit)

# ╔═╡ 93d4b70f-c051-51b0-a72d-fe5992108ecf
counties = minnesota_radon().counties

# ╔═╡ 34169857-fde1-5312-a002-600f2adfcf8f
md" ##### Without group-level predictors, as `m3`."

# ╔═╡ 16404eb1-0d6e-5973-9da1-4eef394c18c1
begin
	vary_m3 = Vary(radon.county_no, radon.floor, ones(85, 1), radon.log_radon, [1, 1])
	fit_m3 = dhmc_sample(vary_m3, t_vary(85, 1); ad=:ReverseDiff)
	post_m3 = vary_df(vary_m3, fit_m3)
	compare_estimates(m3, post_m3, ["G.1.1", "G.2.1"]; label="dhmc")
end

# ╔═╡ 9129a289-6261-52ce-a768-be78b2c6ca8d
model_summary(post_m3, ["sigma_B.1", "sigma_B.2", "rho", "sigma_y"])

# ╔═╡ 5e69d7f7-6eb6-582c-8f45-972fd32ec4ab
md" ###### Figure 13.1. Complete pooling (dashed), no pooling (blue) and partial pooling with varying intercepts and slopes (red)."

# ╔═╡ 14c5f4de-10ff-5a15-ad7d-7e7a817a15b8
let
	f = Figure(; size=default_figure_resolution)
	x = [-0.1, 1.1]
	y_limits = extrema(radon.log_radon[in.(radon.county_no, Ref(ctys))]) .+ (-0.2, 0.2)
	for (i, j) in enumerate(ctys)
		ax = Axis(f[fldmod1(i, 4)...]; title=counties.name[j], xlabel="floor", ylabel="log radon level", limits=(x..., y_limits...))
		scatter!(ax, jitter.(gdf[j].floor, 0.05), gdf[j].log_radon; color=:black, markersize=6)
		lines!(ax, x, coef(cp_is_lm)[1] .+ coef(cp_is_lm)[2] .* x; color=:gray, linestyle=:dash)
		lines!(ax, x, coef(np_is_lm[j])[1] .+ coef(np_is_lm[j])[2] .* x; color=:darkblue)
		lines!(ax, x, mean(post_m3[!, "B.$j.1"]) .+ mean(post_m3[!, "B.$j.2"]) .* x; color=:darkred, linewidth=2)
	end
	f
end

# ╔═╡ 79f7be21-2682-5dc5-9981-d0602551fa8f
md" ##### With uranium as a county-level predictor for the intercepts and the slopes, as `m4`."

# ╔═╡ 3a82a302-2893-5a25-9081-78bdc6532910
begin
	vary_m4 = Vary(radon.county_no, radon.floor, [ones(85) counties.log_uranium], radon.log_radon, [1, 1])
	fit_m4 = dhmc_sample(vary_m4, t_vary(85, 2); ad=:ReverseDiff)
	post_m4 = vary_df(vary_m4, fit_m4)
	compare_estimates(m4, post_m4, ["G.1.1", "G.1.2", "G.2.1", "G.2.2"]; label="dhmc")
end

# ╔═╡ 9065e812-711a-5bec-bd06-00235c308cad
model_summary(post_m4, ["sigma_B.1", "sigma_B.2", "rho", "sigma_y"])

# ╔═╡ 5185badb-ccad-59e9-9da0-bad2220ef804
md" ###### Figure 13.2. The intercepts and the slopes of the counties, with one standard deviation, against the uranium level."

# ╔═╡ 31063901-dd0a-53b8-befa-e69ac8fa2c3a
let
	f = Figure(; size=(1000, 450))
	u = counties.log_uranium
	for (k, title) in enumerate(["Intercepts", "Slopes"])
		ax = Axis(f[1, k]; title, xlabel="County-level uranium measure (log)", ylabel="Regression $(lowercase(title[1:end-1]))")
		B = [post_m4[!, "B.$j.$k"] for j in 1:85]
		rangebars!(ax, u, mean.(B) .- std.(B), mean.(B) .+ std.(B); color=:gray)
		scatter!(ax, u, mean.(B); color=:black, markersize=7)
		ends = collect(extrema(u))
		lines!(ax, ends, mean(post_m4[!, "G.$k.1"]) .+ mean(post_m4[!, "G.$k.2"]) .* ends; color=:darkred)
	end
	f
end

# ╔═╡ 874eb5ba-d22e-552f-871b-bc688cae2ecc
md"### 13.2 Varying slopes without varying intercepts."

# ╔═╡ 21a9d06b-134c-555e-8bb8-d941859f170a
md"The script has two formulas without data, for a treatment `T` whose effect varies between groups: `y ~ T + (T - 1 | group)` and `y ~ x + T + (T + x:T - 1 | group)`. In MixedModels.jl, `0 +` leaves out the varying intercept: `@formula(y ~ T + (0 + T | group))`. In a model for DynamicHMC or Stan, only the slope gets a distribution over the groups."

# ╔═╡ 221430fd-b37a-57f0-8c2c-ebe7fd0e1e2f
md"### 13.4 Understanding correlations between group-level intercepts and slopes."

# ╔═╡ 905771b3-3580-572a-9240-7c09896c8be1
md"Log earnings given height, with intercepts and slopes that vary by ethnicity. As in the script, only people with earnings above zero who were born after 1925 are used."

# ╔═╡ 6acfe463-6e65-5079-b59b-9f50197bdb9d
earnings = let
	df = CSV.read(arm_datadir("earnings", "heights.csv"), DataFrame; missingstring="NA")
	df = dropmissing(df, [:earn, :height, :sex, :yearbn])
	df = df[(df.earn .> 0) .& (df.yearbn .> 25), :]
	df.log_earn = log.(df.earn)
	df.c_height = df.height .- mean(df.height)
	df.eth = [r.race == 2 ? 1 : r.hisp == 1 ? 2 : r.race == 1 ? 3 : 4 for r in eachrow(df)]
	df.age = 90 .- df.yearbn                          # the survey was in 1990
	df.age_group = [a < 18 ? missing : a < 35 ? 1 : a < 50 ? 2 : 3 for a in df.age]
	df
end

# ╔═╡ bf2540ed-84f4-5ff7-8d35-4fb45dd0c4f5
begin
	eth_label = ["blacks", "hispanics", "whites", "others"]
	age_label = ["age 18-34", "age 35-49", "age 50-64"]
	combine(groupby(earnings, :eth; sort=true), nrow => :n)
end

# ╔═╡ a22e92d8-6c3f-57f7-a30a-3dc6af3946c7
md" ##### Estimates using MixedModels.jl, with height in inches and with height in inches from the mean. With only four groups the estimated correlation ends up at the edge of the possible values: -1 with height in inches, and +1 with height from the mean, where the intercepts hardly vary (standard deviation 0.07). `lmer` gives the same estimates, with a warning (singular fit)."

# ╔═╡ 364549f0-7235-5c1d-8e15-7c2aa1ef3566
earn_mm = fit(MixedModel, @formula(log_earn ~ height + (1 + height | eth)), earnings; REML=true)

# ╔═╡ 3def352a-d2ec-5322-8c48-a7ff69e6c9d3
earn_c_mm = fit(MixedModel, @formula(log_earn ~ c_height + (1 + c_height | eth)), earnings; REML=true)

# ╔═╡ 05acb010-62c4-5114-8a3e-df5a1a7c5022
md" ##### Estimates using DynamicHMC.jl, with height from the mean. The posterior distribution averages over the standard deviations and the correlation, so it has no such edge. Four groups say little about them, so the priors matter: half-normal with scale 1 for the intercepts and 0.1 for the slopes. A higher `delta` prevents divergent transitions."

# ╔═╡ 919cd83a-85fa-52f1-b075-a801f87d0143
begin
	vary_earn = Vary(earnings.eth, earnings.c_height, ones(4, 1), earnings.log_earn, [1, 0.1])
	fit_earn = dhmc_sample(vary_earn, t_vary(4, 1); ad=:ReverseDiff, delta=0.99)
	post_earn = vary_df(vary_earn, fit_earn)
	model_summary(post_earn, ["G.1.1", "G.2.1", "sigma_B.1", "sigma_B.2", "rho", "sigma_y"])
end

# ╔═╡ a3d73c5f-4c53-5ac8-9e8a-f10d6e3cbf28
begin
	# Intercept and slope of each ethnic group, a row per draw: at the mean height, and at height 0
	b_eth = Matrix(post_earn[:, ["B.$j.2" for j in 1:4]])
	a_eth = Matrix(post_earn[:, ["B.$j.1" for j in 1:4]])
	a_eth_0 = a_eth .- b_eth .* mean(earnings.height)
	DataFrame(group=eth_label, a=vec(mean(a_eth; dims=1)), a_at_height_0=vec(mean(a_eth_0; dims=1)), b=vec(mean(b_eth; dims=1)))
end

# ╔═╡ 13c3be82-1754-5528-a5e3-e22828d74007
# Data and lines for each ethnic group, with 20 posterior draws
function plot_ethnicity(a, height, xlabel)
	f = Figure(; size=(1200, 350))
	for j in 1:4
		ax = Axis(f[1, j]; title=eth_label[j], xlabel, ylabel="log earnings")
		d = earnings.eth .== j
		x = collect(extrema(height))
		scatter!(ax, jitter.(height[d], 0.2), earnings.log_earn[d]; color=:black, markersize=4)
		for s in 1:200:4000
			lines!(ax, x, a[s, j] .+ b_eth[s, j] .* x; color=(:gray, 0.5))
		end
		lines!(ax, x, mean(a[:, j]) .+ mean(b_eth[:, j]) .* x; color=:darkred)
		ylims!(ax, extrema(earnings.log_earn)...)
	end
	f
end

# ╔═╡ 3115657f-19a9-526b-80b8-736b5da05c0b
md" ###### Figure 13.3. The regression lines, with height in inches."

# ╔═╡ f5895bb8-c2cd-5b20-a5cb-820213372c78
plot_ethnicity(a_eth_0, earnings.height, "height (inches)")

# ╔═╡ fbba354b-6d50-5de0-9776-5b165df49814
function plot_a_b(a, title)
	f = Figure(; size=(600, 400))
	ax = Axis(f[1, 1]; title, xlabel="intercept", ylabel="slope")
	a_mean, b_mean = vec(mean(a; dims=1)), vec(mean(b_eth; dims=1))
	scatter!(ax, a_mean, b_mean; color=:black, markersize=6)
	text!(ax, a_mean, b_mean; text=eth_label, offset=(6, 4))
	xlims!(ax, minimum(a_mean) - 0.1 * (maximum(a_mean) - minimum(a_mean)), maximum(a_mean) + 0.3 * (maximum(a_mean) - minimum(a_mean)))
	ylims!(ax, minimum(b_mean) - 0.005, maximum(b_mean) + 0.01)
	f
end

# ╔═╡ c5c85b90-4215-5614-846e-d82eec860437
md" ###### Figure 13.4. The intercepts (at height 0) and slopes are strongly negatively correlated."

# ╔═╡ 777522ea-b527-5134-84eb-dfd0925efa29
plot_a_b(a_eth_0, "Height in inches")

# ╔═╡ 638f6570-712f-5b7f-a9a1-825b49a9a777
md" ###### Figure 13.5. The reason: all lines go through the middle of the data, far from height 0. A steeper line must have a lower intercept there."

# ╔═╡ 82650c77-1f96-5144-ad26-ce65c9beda8e
let
	f = Figure(; size=(800, 450))
	ax = Axis(f[1, 1]; xlabel="height (inches)", ylabel="log earnings", limits=(0, 80, nothing, nothing))
	scatter!(ax, jitter.(earnings.height, 0.2), earnings.log_earn; color=(:gray, 0.5), markersize=4)
	for (j, color) in enumerate([:black, :darkblue, :darkred, :darkgreen])
		lines!(ax, [0, 80], mean(a_eth_0[:, j]) .+ mean(b_eth[:, j]) .* [0, 80]; color, label=eth_label[j])
	end
	Legend(f[1, 2], ax)
	f
end

# ╔═╡ 7e0bfc94-e020-5d0e-9dca-cd376b4383f1
md" ###### Figure 13.6. The same lines, with height from the mean."

# ╔═╡ 674386b1-1cde-5445-9044-5d99faaffba0
plot_ethnicity(a_eth, earnings.c_height, "height (inches from mean)")

# ╔═╡ 8041be9f-83fb-57d8-8881-ad0b4dbc7416
md" ###### Figure 13.7. The intercepts at the mean height and the slopes. The strong negative correlation is gone."

# ╔═╡ f93ec117-4ab9-5451-b3f7-52471aacf596
plot_a_b(a_eth, "Height in inches from the mean")

# ╔═╡ 626302fa-5804-573f-b173-ccf2384eb642
md"### 13.5 Non-nested models."

# ╔═╡ af3e3fd0-a8cb-569e-89a6-6f54d90eda74
md" ##### Flight simulator: the share of pilots who recovered, for 5 treatment groups and 8 scenarios. The groups and the scenarios are not nested: each group flew each scenario."

# ╔═╡ 1d67861c-aff5-5361-a55f-3062e8671ce8
pilots = let
	df = dropmissing(CSV.read(arm_datadir("pilots", "pilots.csv"), DataFrame))
	combine(groupby(df, [:group, :scenario]), :recovered => mean => :y)
end

# ╔═╡ 0883cdeb-22da-5f41-9a70-57043288cf65
begin
	# Groups and scenarios in the order of their average success rate
	group_names = sort(combine(groupby(pilots, :group), :y => mean => :y), :y).group
	scenario_names = sort(combine(groupby(pilots, :scenario), :y => mean => :y), :y).scenario
	pilots.group_id = [findfirst(==(g), group_names) for g in pilots.group]
	pilots.scenario_id = [findfirst(==(s), scenario_names) for s in pilots.scenario]
	pilots
end

# ╔═╡ 09ecc9c7-7bd9-59a6-9db8-a8d89e729079
md" ###### Figure 13.8. The success rates: lighter is better. The columns (scenarios) differ much more than the rows (groups)."

# ╔═╡ 0da97ff8-6c9a-510f-8848-c1f43787c4aa
let
	f = Figure(; size=(900, 400))
	ax = Axis(f[1, 1]; xticks=(1:8, String.(scenario_names)), yticks=(1:5, String.(group_names)))
	hm = heatmap!(ax, pilots.scenario_id, pilots.group_id, pilots.y; colormap=:grays, colorrange=(0, 1))
	Colorbar(f[1, 2], hm; label="Share of recoveries")
	f
end

# ╔═╡ 7d59b96b-936a-5091-ab55-d5df574b9fef
pilots_mm = fit(MixedModel, @formula(y ~ 1 + (1 | group) + (1 | scenario)), pilots; REML=true)

# ╔═╡ 4abdb189-ee06-55ae-ad33-4fccf1c20391
pilots_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of treatment groups
	int<lower=1> K;                          // number of scenarios
	array[N] int<lower=1, upper=J> group;
	array[N] int<lower=1, upper=K> scenario;
	vector[N] y;
}
parameters {
	real mu;
	real<lower=0> sigma_g;
	real<lower=0> sigma_d;
	real<lower=0> sigma_y;
	vector[J] eta_g;
	vector[K] eta_d;
}
transformed parameters {
	vector[J] g = sigma_g * eta_g;           // group effects
	vector[K] d = sigma_d * eta_d;           // scenario effects
}
model {
	eta_g ~ std_normal();
	eta_d ~ std_normal();
	sigma_g ~ normal(0, 1);
	sigma_d ~ normal(0, 1);
	y ~ normal(mu + g[group] + d[scenario], sigma_y);
}";

# ╔═╡ 7ac2cb46-fc7f-5d38-8d8d-c7568c3332dd
begin
	struct Pilots
		group::Vector{Int}
		scenario::Vector{Int}
		y::Vector{Float64}
	end

	function (m::Pilots)(θ)
		(; mu, sigma_g, sigma_d, sigma_y, eta_g, eta_d) = θ
		g = sigma_g .* eta_g                     # group effects
		d = sigma_d .* eta_d                     # scenario effects
		sum(logpdf.(Normal(), eta_g)) + sum(logpdf.(Normal(), eta_d)) +
			logpdf(Normal(0, 1), sigma_g) + logpdf(Normal(0, 1), sigma_d) +
			sum(logpdf.(Normal.(mu .+ g[m.group] .+ d[m.scenario], sigma_y), m.y))
	end
end

# ╔═╡ 57e3546b-65ce-5853-a743-c4af89b27af5
t_pilots = as((mu=asℝ, sigma_g=asℝ₊, sigma_d=asℝ₊, sigma_y=asℝ₊, eta_g=as(Vector, 5), eta_d=as(Vector, 8)))

# ╔═╡ 94b22897-b2a5-5090-955a-ac98c15d3fcb
begin
	fit_pilots = dhmc_sample(Pilots(pilots.group_id, pilots.scenario_id, pilots.y), t_pilots; ad=:ReverseDiff, delta=0.99)
	post_pilots = posterior_df(θ -> (g=θ.sigma_g .* θ.eta_g, d=θ.sigma_d .* θ.eta_d), fit_pilots)
	model_summary(post_pilots, [:mu, :sigma_g, :sigma_d, :sigma_y])
end

# ╔═╡ 1d802a9d-da03-5bd8-8884-0eba5dea818d
md" ##### Earnings, height, ethnicity and age: intercepts and slopes that vary by ethnicity, by age group, and by their combination. The three respondents younger than 18 are left out."

# ╔═╡ e8f0182b-066a-5c1b-906e-a003a841007e
earn_age = dropmissing(earnings, :age_group);

# ╔═╡ f32f81f8-93e4-5cb1-817d-32a88c9edfd6
earn_age_mm = fit(MixedModel, @formula(log_earn ~ c_height + (1 + c_height | eth) + (1 + c_height | age_group) + (1 + c_height | eth & age_group)), earn_age; REML=true)

# ╔═╡ 3052ac1a-89f0-57bd-bc7a-29b76046e875
earn_age_stan = "
functions {
	// Intercepts and slopes of the groups, as deviations from the average: a row per group
	matrix vary(vector sigma, matrix R, matrix eta) {
		return (diag_pre_multiply(sigma, R) * eta)';
	}
}
data {
	int<lower=1> N;
	array[N] int<lower=1, upper=4> eth;
	array[N] int<lower=1, upper=3> age;
	vector[N] x;
	vector[N] y;
	vector<lower=0>[2] prior_scale;
}
transformed data {
	array[N] int cell;                       // combination of ethnicity and age group
	for (i in 1:N) cell[i] = 3 * (eth[i] - 1) + age[i];
}
parameters {
	vector[2] mu;
	real<lower=0> sigma_y;
	vector<lower=0>[2] sigma_eth;
	vector<lower=0>[2] sigma_age;
	vector<lower=0>[2] sigma_cell;
	cholesky_factor_corr[2] R_eth;
	cholesky_factor_corr[2] R_age;
	cholesky_factor_corr[2] R_cell;
	matrix[2, 4] eta_eth;
	matrix[2, 3] eta_age;
	matrix[2, 12] eta_cell;
}
transformed parameters {
	matrix[4, 2] B_eth = vary(sigma_eth, R_eth, eta_eth);
	matrix[3, 2] B_age = vary(sigma_age, R_age, eta_age);
	matrix[12, 2] B_cell = vary(sigma_cell, R_cell, eta_cell);
}
model {
	to_vector(eta_eth) ~ std_normal();
	to_vector(eta_age) ~ std_normal();
	to_vector(eta_cell) ~ std_normal();
	R_eth ~ lkj_corr_cholesky(1);
	R_age ~ lkj_corr_cholesky(1);
	R_cell ~ lkj_corr_cholesky(1);
	sigma_eth ~ normal(0, prior_scale);
	sigma_age ~ normal(0, prior_scale);
	sigma_cell ~ normal(0, prior_scale);
	y ~ normal(mu[1] + B_eth[eth, 1] + B_age[age, 1] + B_cell[cell, 1]
		+ (mu[2] + B_eth[eth, 2] + B_age[age, 2] + B_cell[cell, 2]) .* x, sigma_y);
}
generated quantities {
	matrix[12, 2] B;                         // intercept and slope of each combination
	for (j in 1:4) for (k in 1:3) B[3 * (j - 1) + k] = mu' + B_eth[j] + B_age[k] + B_cell[3 * (j - 1) + k];
}";

# ╔═╡ f1894797-3cb3-57f8-879a-09e63a44a03d
begin
	struct EarnAge
		eth::Vector{Int}
		age::Vector{Int}
		cell::Vector{Int}                        # combination of ethnicity and age group
		x::Vector{Float64}
		y::Vector{Float64}
		prior_scale::Vector{Float64}
	end
	# The `transformed data` block
	EarnAge(eth, age, x, y, prior_scale) = EarnAge(eth, age, 3 .* (eth .- 1) .+ age, x, y, prior_scale)

	function (m::EarnAge)(θ)
		(; mu, sigma_y, sigma_eth, sigma_age, sigma_cell, rho_eth, rho_age, rho_cell, eta_eth, eta_age, eta_cell) = θ
		# `vary` is defined above: the deviations of the intercepts and of the slopes
		a_eth, b_eth = vary(sigma_eth, rho_eth, eta_eth)
		a_age, b_age = vary(sigma_age, rho_age, eta_age)
		a_cell, b_cell = vary(sigma_cell, rho_cell, eta_cell)
		a = mu[1] .+ a_eth[m.eth] .+ a_age[m.age] .+ a_cell[m.cell]
		b = mu[2] .+ b_eth[m.eth] .+ b_age[m.age] .+ b_cell[m.cell]
		prior = Normal.(0, m.prior_scale)
		sum(logpdf.(Normal(), eta_eth)) + sum(logpdf.(Normal(), eta_age)) + sum(logpdf.(Normal(), eta_cell)) +
			sum(logpdf.(prior, sigma_eth)) + sum(logpdf.(prior, sigma_age)) + sum(logpdf.(prior, sigma_cell)) +
			sum(logpdf.(Normal.(a .+ b .* m.x, sigma_y), m.y))
	end
end

# ╔═╡ 6e18ba00-db6f-5510-9c17-52eb6b7f918f
begin
	as_sd = as(Vector, asℝ₊, 2)
	as_cor = as_interval(-1, 1)
	t_earn_age = as((mu=as(Vector, 2), sigma_y=asℝ₊, sigma_eth=as_sd, sigma_age=as_sd, sigma_cell=as_sd,
		rho_eth=as_cor, rho_age=as_cor, rho_cell=as_cor, eta_eth=as(Array, 2, 4), eta_age=as(Array, 2, 3), eta_cell=as(Array, 2, 12)))
end

# ╔═╡ d1c5dce7-cefa-5628-a737-f4e4fc4fd38d
begin
	fit_earn_age = dhmc_sample(EarnAge(earn_age.eth, Int.(earn_age.age_group), earn_age.c_height, earn_age.log_earn, [1, 0.1]),
		t_earn_age; ad=:ReverseDiff, delta=0.99)
	# The `generated quantities` block: intercept and slope of each combination
	post_earn_age = posterior_df(fit_earn_age) do θ
		B_eth = hcat(vary(θ.sigma_eth, θ.rho_eth, θ.eta_eth)...)
		B_age = hcat(vary(θ.sigma_age, θ.rho_age, θ.eta_age)...)
		B_cell = hcat(vary(θ.sigma_cell, θ.rho_cell, θ.eta_cell)...)
		(; B=[θ.mu[i] + B_eth[j, i] + B_age[k, i] + B_cell[3 * (j - 1) + k, i] for (j, k) in [(j, k) for j in 1:4 for k in 1:3], i in 1:2])
	end
	model_summary(post_earn_age, ["mu.1", "mu.2", "sigma_eth.1", "sigma_eth.2", "sigma_age.1", "sigma_age.2", "sigma_cell.1", "sigma_cell.2", "sigma_y"])
end

# ╔═╡ db274775-9391-513a-a2d0-d6f27c1b030d
md" ###### Figure 13.10. The lines for each combination of ethnicity and age group, with 20 posterior draws."

# ╔═╡ 52ef3345-2337-5d87-b539-6d77548b7445
let
	f = Figure(; size=(1200, 850))
	x = collect(extrema(earn_age.c_height))
	for k in 1:3, j in 1:4
		ax = Axis(f[k, j]; title="$(eth_label[j]), $(age_label[k])", xlabel="height (inches from mean)", ylabel="log earnings",
			limits=(x..., extrema(earn_age.log_earn)...))
		d = earn_age[(earn_age.eth .== j) .& (earn_age.age_group .== k), :]
		a, b = [post_earn_age[!, "B.$(3 * (j - 1) + k).$i"] for i in 1:2]
		scatter!(ax, jitter.(d.c_height, 0.2), d.log_earn; color=:black, markersize=4)
		for s in 1:200:4000
			lines!(ax, x, a[s] .+ b[s] .* x; color=(:gray, 0.5))
		end
		lines!(ax, x, mean(a) .+ mean(b) .* x; color=:darkred, linewidth=2)
	end
	f
end

# ╔═╡ 41955e77-6ca7-500a-9b92-3ba0399bc935
md"The Latin square data of figure 13.12 are not available."



# ╔═╡ 5fe1e0a7-2064-5219-b903-ab5a7ef237de
md" ### Comparison with Stan."

# ╔═╡ 42e068bd-1ee0-50e7-b7e5-07f91a561b5c
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ f6c9eb28-8381-51ac-8c9e-5c362ff4921b
stan_results = if compare_stan
	radon_data = (N=nrow(radon), J=85, group=radon.county_no, county=radon.county_no, x=radon.floor, y=radon.log_radon, prior_scale=[1, 1])
	vary_params = [:G, :sigma_B, :rho, :sigma_y, :B]
	m0_result = compare_with_stan("m0", m0_stan, radon_data, posterior_df(m0_fit))
	m3_result = compare_with_stan("m3", vary_stan, merge(radon_data, (L=1, U=ones(85, 1))), post_m3; params=vary_params)
	vary_model = m3_result.model
	[
		m0_result,
		m3_result,
		compare_with_stan("m4", vary_model, merge(radon_data, (L=2, U=[ones(85) counties.log_uranium])), post_m4; params=vary_params),
		compare_with_stan("earnings", vary_model, (N=nrow(earnings), J=4, L=1, group=earnings.eth, x=earnings.c_height,
			U=ones(4, 1), y=earnings.log_earn, prior_scale=[1, 0.1]), post_earn; params=vary_params, method=Sample(; delta=0.99)),
		compare_with_stan("pilots", pilots_stan, (N=nrow(pilots), J=5, K=8, group=pilots.group_id, scenario=pilots.scenario_id, y=pilots.y),
			post_pilots; params=[:mu, :sigma_g, :sigma_d, :sigma_y, :g, :d], method=Sample(; delta=0.99)),
		compare_with_stan("earnings, age", earn_age_stan, (N=nrow(earn_age), eth=earn_age.eth, age=Int.(earn_age.age_group),
			x=earn_age.c_height, y=earn_age.log_earn, prior_scale=[1, 0.1]), post_earn_age;
			params=[:mu, :sigma_y, :sigma_eth, :sigma_age, :sigma_cell, :B], method=Sample(; delta=0.99)),
	]
end;

# ╔═╡ 6c9a3436-2976-55f5-bfd2-775570044810
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ 6ee58ed3-81dd-5bec-aa0e-88202d7d55a1
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ 2599c93b-efcc-5966-90c1-7a0d1141464c
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─eb7ea04a-da52-4e69-ac3e-87dc7f014652
# ╟─cf39df58-3371-4535-88e4-f3f6c0404500
# ╠═0616ece8-ccf8-4281-bfed-9c1192edf88e
# ╟─4755dab0-d228-41d3-934a-56f2863a5652
# ╠═5084b8f0-65ac-4704-b1fc-2a9008132bd7
# ╠═d7753cf6-7452-421a-a3ec-76e07646f808
# ╠═550371ad-d411-4e66-9d63-7329322c6ea1
# ╟─f32b407f-968b-5c18-a1f7-9a7a4645b13f
# ╠═614b186e-a7a1-513b-a011-7a16a8ab404f
# ╠═f21fd1ce-168f-5da9-9eeb-89725ee95546
# ╠═e157be84-f554-4e02-924b-f60334ab50bf
# ╠═eddf42b9-5629-4ae7-927d-e47ce6e36558
# ╠═1ad4e27e-f8fe-4138-b763-81b516a153e9
# ╠═0e729c44-2a01-4d2e-b99c-1da6931f68c2
# ╠═a7e1d46b-95fd-4135-9f7d-1c1233666e34
# ╟─8e32db5a-0135-4e58-b28f-bb909808860a
# ╠═d44841ab-1d07-488b-91a3-b4db544ffa58
# ╟─8fdfa595-239e-478f-aedb-c40cd39257a7
# ╠═370439ad-bea0-437c-9d3f-37452ecc1404
# ╟─686f281a-8c45-4a04-9aec-c04a62ed5583
# ╠═4b4fb71d-9ae2-486e-a8a9-ba9bbe872964
# ╟─990055b5-abfd-4f5f-9f25-7bf040f338f6
# ╠═90653162-a56a-48e0-85bc-20cab8c62730
# ╠═e66a396e-62e6-401c-b58c-f8a03702727f
# ╟─f5e62752-c0fb-42ea-aa9c-ec8a0f63528f
# ╠═4813e99f-1509-477f-8a37-9a28ed928f47
# ╠═3e0ba1e9-7e90-466c-80cb-e02e68bf7e64
# ╠═ed2e68eb-8322-41d7-834d-f1e6013b4524
# ╠═7da793e3-e807-4309-9d6d-6a25c22439bd
# ╠═3f8be99e-85fb-5593-9b0c-2aded4874e07
# ╠═67c54b8e-b68d-597b-bee7-24fb8a486c21
# ╠═144f7ad7-c18a-446c-a67c-de677c71baf9
# ╟─42e94333-4cba-4c5e-b761-1bba53d7a8b3
# ╠═3a3f151e-c225-499a-8560-c4c5e92b718d
# ╠═94ef4d5a-04ec-4441-b15b-fe51404561b9
# ╠═9e25248c-b9d2-4ffc-9cb8-cf0eb7344889
# ╠═f85492aa-2518-401d-a514-e571cd738877
# ╠═6a41a617-15b1-4800-bfac-f8a9535339f4
# ╠═dd6cb0bb-6184-43d3-8325-120305ad32aa
# ╠═e980df72-445a-490b-a71b-f96af895a94b
# ╠═ebc6a7fa-461c-443c-9813-2ab7d678f082
# ╠═2943d567-3cb5-4e06-9fe7-2f8256740f97
# ╠═1f84b706-c19d-4b22-b6f7-448c9b362c19
# ╠═a5c3f328-27fd-409f-b739-b18736798d72
# ╠═3c74730a-e1e8-47d6-b440-89714b826897
# ╠═c62f1f59-7658-4146-81fe-74164410b87d
# ╟─7276b462-30c7-5b51-abc6-84acee0794d6
# ╟─c5133b57-ea5b-5a52-8cfc-6d3805fed46c
# ╠═5fcee020-725c-57e6-bb11-5d75d8df23ef
# ╠═de41a946-3efc-5bac-bf22-6bc62fb7fe47
# ╠═b213974f-7615-570e-bba3-6e9d5f89fbf8
# ╠═22b9f5f2-0182-5d69-b9c7-28ac4a52be1f
# ╠═93d4b70f-c051-51b0-a72d-fe5992108ecf
# ╟─34169857-fde1-5312-a002-600f2adfcf8f
# ╠═16404eb1-0d6e-5973-9da1-4eef394c18c1
# ╠═9129a289-6261-52ce-a768-be78b2c6ca8d
# ╟─5e69d7f7-6eb6-582c-8f45-972fd32ec4ab
# ╠═14c5f4de-10ff-5a15-ad7d-7e7a817a15b8
# ╟─79f7be21-2682-5dc5-9981-d0602551fa8f
# ╠═3a82a302-2893-5a25-9081-78bdc6532910
# ╠═9065e812-711a-5bec-bd06-00235c308cad
# ╟─5185badb-ccad-59e9-9da0-bad2220ef804
# ╠═31063901-dd0a-53b8-befa-e69ac8fa2c3a
# ╟─874eb5ba-d22e-552f-871b-bc688cae2ecc
# ╟─21a9d06b-134c-555e-8bb8-d941859f170a
# ╟─221430fd-b37a-57f0-8c2c-ebe7fd0e1e2f
# ╟─905771b3-3580-572a-9240-7c09896c8be1
# ╠═6acfe463-6e65-5079-b59b-9f50197bdb9d
# ╠═bf2540ed-84f4-5ff7-8d35-4fb45dd0c4f5
# ╟─a22e92d8-6c3f-57f7-a30a-3dc6af3946c7
# ╠═364549f0-7235-5c1d-8e15-7c2aa1ef3566
# ╠═3def352a-d2ec-5322-8c48-a7ff69e6c9d3
# ╟─05acb010-62c4-5114-8a3e-df5a1a7c5022
# ╠═919cd83a-85fa-52f1-b075-a801f87d0143
# ╠═a3d73c5f-4c53-5ac8-9e8a-f10d6e3cbf28
# ╠═13c3be82-1754-5528-a5e3-e22828d74007
# ╟─3115657f-19a9-526b-80b8-736b5da05c0b
# ╠═f5895bb8-c2cd-5b20-a5cb-820213372c78
# ╠═fbba354b-6d50-5de0-9776-5b165df49814
# ╟─c5c85b90-4215-5614-846e-d82eec860437
# ╠═777522ea-b527-5134-84eb-dfd0925efa29
# ╟─638f6570-712f-5b7f-a9a1-825b49a9a777
# ╠═82650c77-1f96-5144-ad26-ce65c9beda8e
# ╟─7e0bfc94-e020-5d0e-9dca-cd376b4383f1
# ╠═674386b1-1cde-5445-9044-5d99faaffba0
# ╟─8041be9f-83fb-57d8-8881-ad0b4dbc7416
# ╠═f93ec117-4ab9-5451-b3f7-52471aacf596
# ╟─626302fa-5804-573f-b173-ccf2384eb642
# ╟─af3e3fd0-a8cb-569e-89a6-6f54d90eda74
# ╠═1d67861c-aff5-5361-a55f-3062e8671ce8
# ╠═0883cdeb-22da-5f41-9a70-57043288cf65
# ╟─09ecc9c7-7bd9-59a6-9db8-a8d89e729079
# ╠═0da97ff8-6c9a-510f-8848-c1f43787c4aa
# ╠═7d59b96b-936a-5091-ab55-d5df574b9fef
# ╠═4abdb189-ee06-55ae-ad33-4fccf1c20391
# ╠═7ac2cb46-fc7f-5d38-8d8d-c7568c3332dd
# ╠═57e3546b-65ce-5853-a743-c4af89b27af5
# ╠═94b22897-b2a5-5090-955a-ac98c15d3fcb
# ╟─1d802a9d-da03-5bd8-8884-0eba5dea818d
# ╠═e8f0182b-066a-5c1b-906e-a003a841007e
# ╠═f32f81f8-93e4-5cb1-817d-32a88c9edfd6
# ╠═3052ac1a-89f0-57bd-bc7a-29b76046e875
# ╠═f1894797-3cb3-57f8-879a-09e63a44a03d
# ╠═6e18ba00-db6f-5510-9c17-52eb6b7f918f
# ╠═d1c5dce7-cefa-5628-a737-f4e4fc4fd38d
# ╟─db274775-9391-513a-a2d0-d6f27c1b030d
# ╠═52ef3345-2337-5d87-b539-6d77548b7445
# ╟─41955e77-6ca7-500a-9b92-3ba0399bc935
# ╟─5fe1e0a7-2064-5219-b903-ab5a7ef237de
# ╟─42e068bd-1ee0-50e7-b7e5-07f91a561b5c
# ╠═f6c9eb28-8381-51ac-8c9e-5c362ff4921b
# ╠═6c9a3436-2976-55f5-bfd2-775570044810
# ╟─6ee58ed3-81dd-5bec-aa0e-88202d7d55a1
# ╠═2599c93b-efcc-5966-90c1-7a0d1141464c
