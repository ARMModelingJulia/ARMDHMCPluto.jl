### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 668a7620-9cf6-5b44-a471-fbc7fefa5b49
using Pkg

# ╔═╡ 82a68e56-19a4-5238-a79d-e89e5a6ce4af
Pkg.activate(expanduser("~/.julia/dev/ARMDHMCPluto"))

# ╔═╡ 81454014-4ef5-5cbb-a8f7-1d464cee80a7
begin
    # Specific to this notebook
    using GLM
    using MixedModels
    using Random

    # Graphics related
    using CairoMakie

    # Include basic packages
    using ARMModeling, DynamicHMC, TransformVariables
end

# ╔═╡ 007cd006-f430-5698-8827-78e39ccb5187
md"## 21-Understanding and summarizing the fitted models."

# ╔═╡ 23adc185-2146-5c7e-a204-ed8e4d530d4d
md" ###### Widen the cells."

# ╔═╡ 9c4836fd-9ddd-50f9-8c20-0e3347aed2d8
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

# ╔═╡ e4019c12-b2b3-55be-9134-0e79f2e62766
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ 56fd2ff0-cabf-53f8-a104-f13987f90e77
md"""
This is the DynamicHMC version of the chapter 21 notebook in ARMCmdStanPluto.jl. Below each Stan program is its translation: a struct with the data, a method that returns the log density, and a transformation with the constraints of the parameters.

The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation.
"""

# ╔═╡ a4242daf-1e14-5bdf-8f55-03b5259a100b
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ a5674177-fd56-5752-8f49-de57663db228
if compare_stan
	using CmdStan
end

# ╔═╡ a074aa8e-9128-5fc8-96d2-73bf78460e2d
md"""
This notebook follows the scripts for chapter 21. Most of them have only the lines that summarize a fitted model. Here the radon models of chapters 12 and 13 supply the draws.
"""

# ╔═╡ 02d0fff6-979d-5bf2-a20b-90f3664cd865
begin
	houses, counties = minnesota_radon()
	x_mean = combine(groupby(houses, :county; sort=true), :floor => mean => :x_mean).x_mean
	houses.x_mean = x_mean[houses.county]
	houses.log_uranium = counties.log_uranium[houses.county]
	first(houses, 5)
end

# ╔═╡ 2476bc35-f3bb-5a14-8b70-1d5520e7d5d0
md" ##### Varying intercepts, with `K` predictors for the houses (`X`) and `L` predictors for the counties (`U`). The errors at both levels, `e_y` and `e_a`, are computed for each draw."

# ╔═╡ ab1137d8-1097-547d-9ab9-2f661a4bf3d3
radon_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;
	int<lower=0> K;                          // number of predictors for the houses
	int<lower=0> L;                          // number of predictors for the counties
	array[N] int<lower=1, upper=J> county;
	matrix[N, K] X;
	matrix[J, L] U;
	vector[N] y;
}
parameters {
	real g_0;
	vector[L] g;
	vector[K] b;
	real<lower=0> sigma_a;
	real<lower=0> sigma_y;
	vector[J] eta;
}
transformed parameters {
	vector[J] a_hat = g_0 + U * g;
	vector[J] a = a_hat + sigma_a * eta;
}
model {
	eta ~ std_normal();
	sigma_a ~ normal(0, 1);
	y ~ normal(a[county] + X * b, sigma_y);
}
generated quantities {
	vector[N] e_y = y - a[county] - X * b;   // errors of the houses
	vector[J] e_a = a - a_hat;               // errors of the counties
	real s_y = sd(e_y);                      // finite-population standard deviations
	real s_a = sd(e_a);
}";

# ╔═╡ 5ace788c-f233-5f14-8211-0a1709642160
begin
	struct Radon
		county::Vector{Int}
		X::Matrix{Float64}
		U::Matrix{Float64}
		y::Vector{Float64}
	end

	# The `transformed parameters` block
	function intercepts(m::Radon, θ)
		a_hat = θ.g_0 .+ m.U * θ.g
		(; a_hat, a=a_hat .+ θ.sigma_a .* θ.eta)
	end

	# `X * b`, or 0 for a model without predictors for the houses
	house_effects(m::Radon, θ) = isempty(θ.b) ? 0 : m.X * θ.b

	function (m::Radon)(θ)
		(; a) = intercepts(m, θ)
		sum(logpdf.(Normal(), θ.eta)) + logpdf(Normal(0, 1), θ.sigma_a) +
			sum(logpdf.(Normal.(a[m.county] .+ house_effects(m, θ), θ.sigma_y), m.y))
	end
end

# ╔═╡ 2c72d51b-db14-5b94-b1da-589fc7f3de7a
t_radon(m::Radon) = as((g_0=asℝ, g=as(Vector, size(m.U, 2)), b=as(Vector, size(m.X, 2)), sigma_a=asℝ₊, sigma_y=asℝ₊, eta=as(Vector, 85)))

# ╔═╡ e4514d52-5c97-59a3-bcd2-5075eedcd99c
# The draws, with the `generated quantities` block of the Stan program
radon_df(m::Radon, fit) = posterior_df(fit) do θ
	(; a_hat, a) = intercepts(m, θ)
	e_y = m.y .- a[m.county] .- house_effects(m, θ)                  # errors of the houses
	e_a = a .- a_hat                                       # errors of the counties
	(; a_hat, a, e_y, e_a, s_y=std(e_y), s_a=std(e_a))     # finite-population standard deviations
end;

# ╔═╡ ae81199e-1417-591e-9f7d-339b5fef5ba5
md" ##### A model with its data, with the names of the predictors."

# ╔═╡ a4d81818-146a-56b6-a766-e71bbcb78c73
radon_model(x, u) = Radon(houses.county, Matrix{Float64}(houses[:, x]),
	[houses[findfirst(==(j), houses.county), v] for j in 1:85, v in u], houses.log_radon);

# ╔═╡ b1fba240-3aac-59f4-8028-ab64ede97719
begin
	radon = radon_model([:floor], [:log_uranium])
	# ReverseDiff is faster than the default ForwardDiff for models with many parameters
	fit_radon = dhmc_sample(radon, t_radon(radon); delta=0.95, ad=:ReverseDiff)
	post_radon = radon_df(radon, fit_radon)
	dhmc_summary(post_radon, [:g_0, :g, :b, :sigma_y, :s_y, :sigma_a, :s_a])
end

# ╔═╡ b48c5948-5ab6-5cfe-8871-d540bb5b30dc
md" ##### The draws of a vector, as a matrix with a row per draw."

# ╔═╡ 66e9d268-a9fd-5959-90ac-2d04b0026583
draws(post, name) = Matrix(post[:, Regex("^$(name)\\.[0-9]+\$")]);

# ╔═╡ d58d755e-65b9-5492-b8d8-dca961431a61
md"### 21.2 Superpopulation and finite-population variances."

# ╔═╡ 480ede3a-d20a-56f6-9c5f-a1c8b73fbfb9
md"`sigma_a` is the standard deviation of the distribution of all county errors, also those of new counties. `s_a` is the standard deviation of the errors of the 85 counties in the data. The data determine `s_a` better, so its posterior distribution is narrower."

# ╔═╡ 9d4aea95-480e-5d96-9474-f1e3bf747c4f
md" #### Regression coefficients that are not part of a multilevel model."

# ╔═╡ 9f911f22-0332-579a-8e6d-61af2b453dd3
md"The two coefficients of a binary predictor, 0 and `b`, have a finite-population standard deviation too: the standard deviation of `b[x]` over the houses. In the script, `lambda` is the share of the data with each value of `x`. The two forms differ only in dividing by `n` or by `n - 1`."

# ╔═╡ 692560c0-ab5f-5321-986c-f495ab4b1e16
begin
	b_floor = post_radon[:, "b.1"]
	lambda = [mean(houses.floor .== 0), mean(houses.floor .== 1)]
	s_floor = map(b_floor) do b
		b_mean = sum([0, b] .* lambda)
		sqrt(sum(lambda .* ([0, b] .- b_mean) .^ 2))
	end
	s_floor_2 = [std(b .* houses.floor) for b in b_floor]
	DataFrame(; form=["with the shares lambda", "sd(b[x])"], median=median.([s_floor, s_floor_2]), sd=std.([s_floor, s_floor_2]))
end

# ╔═╡ 3f1ce6c2-1923-5d7b-9d9f-58d1dbb581fb
md" #### Two batches of effects: the pilots of section 13.5."

# ╔═╡ 654c469d-2b97-5b87-901c-0b48b78aa6cc
md"The average success of pilots in a flight simulator, with 5 treatments and 8 airports. There are only 5 treatments, so little is known about `sigma_g`, the standard deviation of the effects of all possible treatments. The standard deviation `s_g` of these 5 effects is known much better."

# ╔═╡ 829537e8-1ab6-5e63-a064-95f74789b027
pilots = let
	df = dropmissing(CSV.read(arm_datadir("pilots", "pilots.csv"), DataFrame))
	df = combine(groupby(df, [:group, :scenario]), :recovered => mean => :y)
	df.treatment = [findfirst(==(g), unique(df.group)) for g in df.group]
	df.airport = [findfirst(==(s), unique(df.scenario)) for s in df.scenario]
	df
end;

# ╔═╡ 638f2ad0-8bc2-56c1-b1c3-7c9ca2756b37
pilots_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of treatments
	int<lower=1> K;                          // number of airports
	array[N] int<lower=1, upper=J> treatment;
	array[N] int<lower=1, upper=K> airport;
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
	vector[J] g = sigma_g * eta_g;           // treatment effects
	vector[K] d = sigma_d * eta_d;           // airport effects
}
model {
	eta_g ~ std_normal();
	eta_d ~ std_normal();
	sigma_g ~ normal(0, 1);
	sigma_d ~ normal(0, 1);
	y ~ normal(mu + g[treatment] + d[airport], sigma_y);
}
generated quantities {
	real s_g = sd(g);
	real s_d = sd(d);
	real s_y = sd(y - mu - g[treatment] - d[airport]);
}";

# ╔═╡ a26721bf-3ee7-5be2-b6aa-eba84afa3eb0
begin
	struct Pilots
		treatment::Vector{Int}
		airport::Vector{Int}
		y::Vector{Float64}
	end

	# The treatment effects and the airport effects
	effects(::Pilots, θ) = (g=θ.sigma_g .* θ.eta_g, d=θ.sigma_d .* θ.eta_d)

	function (m::Pilots)(θ)
		(; g, d) = effects(m, θ)
		sum(logpdf.(Normal(), θ.eta_g)) + sum(logpdf.(Normal(), θ.eta_d)) +
			logpdf(Normal(0, 1), θ.sigma_g) + logpdf(Normal(0, 1), θ.sigma_d) +
			sum(logpdf.(Normal.(θ.mu .+ g[m.treatment] .+ d[m.airport], θ.sigma_y), m.y))
	end
end

# ╔═╡ 8b4ef314-3c1a-56a9-b9c9-cc6cd33337a9
t_pilots = as((mu=asℝ, sigma_g=asℝ₊, sigma_d=asℝ₊, sigma_y=asℝ₊, eta_g=as(Vector, 5), eta_d=as(Vector, 8)))

# ╔═╡ ed4fa3e4-1c31-5ad5-a0a1-9919309378fe
begin
	pilots_model = Pilots(pilots.treatment, pilots.airport, pilots.y)
	fit_pilots = dhmc_sample(pilots_model, t_pilots; delta=0.99, ad=:ReverseDiff)
	post_pilots = posterior_df(fit_pilots) do θ
		(; g, d) = effects(pilots_model, θ)
		(; g, d, s_g=std(g), s_d=std(d), s_y=std(pilots.y .- θ.mu .- g[pilots.treatment] .- d[pilots.airport]))
	end
	dhmc_summary(post_pilots, [:mu, :sigma_y, :s_y, :sigma_g, :s_g, :sigma_d, :s_d])
end

# ╔═╡ 98d27e31-d37d-597f-8933-25a28dcf16d8
pilots_mm = fit(MixedModel, @formula(y ~ 1 + (1 | treatment) + (1 | airport)), pilots; REML=true, contrasts=Dict(:treatment => Grouping(), :airport => Grouping()))

# ╔═╡ 94b1c8aa-6126-57a1-9dba-3340a66bef1c
let
	f = Figure(; size=(800, 300))
	rows = ["errors" => (:sigma_y, :s_y), "airports" => (:sigma_d, :s_d), "treatments" => (:sigma_g, :s_g)]
	for (col, title) in enumerate(("superpopulation (sigma)", "finite population (s)"))
		ax = Axis(f[1, col]; title, xlabel="standard deviation", yticks=(1:3, first.(rows)), limits=(0, 0.8, 0.5, 3.5))
		for (i, r) in enumerate(rows)
			q = quantile(post_pilots[:, last(r)[col]], [0.025, 0.25, 0.5, 0.75, 0.975])
			lines!(ax, q[[1, 5]], [i, i]; color=:black, linewidth=1)
			lines!(ax, q[[2, 4]], [i, i]; color=:black, linewidth=4)
			scatter!(ax, q[3], i; color=:black, markersize=10)
		end
	end
	f
end

# ╔═╡ 8de292a8-cd95-5c21-ad28-e0373efe55e6
md"### 21.3 Contrasts and comparisons of multilevel coefficients."

# ╔═╡ 022bafb4-6eb8-5e0d-ac2b-0420bf0f0eca
md"The script refers to the data on answers to the advanced placement test, which are not available. The computation is the same for the radon model: for each draw, regress the 85 intercepts on uranium. The slope `g` describes all counties, the finite-population slope only these 85, so its interval is narrower."

# ╔═╡ 83c1efb9-167c-5733-90f6-be34a8d4c2b1
let
	u = radon.U[:, 1]
	a = draws(post_radon, "a")
	finite_slope = [cov(u, row) / var(u) for row in eachrow(a)]
	slope = post_radon[:, "g.1"]
	DataFrame(; slope=["superpopulation, g", "finite population"], median=median.([slope, finite_slope]),
		lower=quantile.([slope, finite_slope], 0.025), upper=quantile.([slope, finite_slope], 0.975))
end

# ╔═╡ 598ffc5a-9132-5b90-b845-22078d6112cf
md"### 21.5 R² and explained variance."

# ╔═╡ d7c87633-e17c-5759-a02a-8b4022baacad
md"The model with varying intercepts and slopes, both with uranium as predictor (section 13.1). R² is computed for each level: the houses, the intercepts and the slopes."

# ╔═╡ d80fccb6-9eb4-549e-9ab7-4277a548d3ac
slopes_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;
	array[N] int<lower=1, upper=J> county;
	vector[N] x;
	vector[J] u;
	vector[N] y;
}
parameters {
	real g_a_0;
	real g_a_1;
	real g_b_0;
	real g_b_1;
	real<lower=0> sigma_a;
	real<lower=0> sigma_b;
	real<lower=-1, upper=1> rho;
	real<lower=0> sigma_y;
	vector[J] eta_a;
	vector[J] eta_b;
}
transformed parameters {
	vector[J] e_a = sigma_a * eta_a;         // errors of the counties
	vector[J] e_b = sigma_b * (rho * eta_a + sqrt(1 - square(rho)) * eta_b);
	vector[J] a = g_a_0 + g_a_1 * u + e_a;
	vector[J] b = g_b_0 + g_b_1 * u + e_b;
}
model {
	eta_a ~ std_normal();
	eta_b ~ std_normal();
	sigma_a ~ normal(0, 1);
	sigma_b ~ normal(0, 1);
	y ~ normal(a[county] + b[county] .* x, sigma_y);
}
generated quantities {
	vector[N] e_y = y - a[county] - b[county] .* x;
}";

# ╔═╡ 7aa27a3a-ccc3-59f7-9d83-d2ba24c405b3
begin
	struct Slopes
		county::Vector{Int}
		x::Vector{Float64}
		u::Vector{Float64}
		y::Vector{Float64}
	end

	# The `transformed parameters` block
	function coefficients(m::Slopes, θ)
		(; g_a_0, g_a_1, g_b_0, g_b_1, sigma_a, sigma_b, rho, eta_a, eta_b) = θ
		e_a = sigma_a .* eta_a                             # errors of the counties
		e_b = sigma_b .* (rho .* eta_a .+ sqrt(1 - rho^2) .* eta_b)
		(; e_a, e_b, a=g_a_0 .+ g_a_1 .* m.u .+ e_a, b=g_b_0 .+ g_b_1 .* m.u .+ e_b)
	end

	function (m::Slopes)(θ)
		(; a, b) = coefficients(m, θ)
		sum(logpdf.(Normal(), θ.eta_a)) + sum(logpdf.(Normal(), θ.eta_b)) +
			logpdf(Normal(0, 1), θ.sigma_a) + logpdf(Normal(0, 1), θ.sigma_b) +
			sum(logpdf.(Normal.(a[m.county] .+ b[m.county] .* m.x, θ.sigma_y), m.y))
	end
end

# ╔═╡ a0d3f4e4-301c-5faa-a5a6-f0c93220f830
# `as_interval(-1, 1)` is Stan's `<lower=-1, upper=1>`
t_slopes = as((g_a_0=asℝ, g_a_1=asℝ, g_b_0=asℝ, g_b_1=asℝ, sigma_a=asℝ₊, sigma_b=asℝ₊, rho=as_interval(-1, 1), sigma_y=asℝ₊,
	eta_a=as(Vector, 85), eta_b=as(Vector, 85)))

# ╔═╡ ea40a05f-e5ef-5443-9aaf-b100c0f7c354
begin
	slopes = Slopes(houses.county, houses.floor, radon.U[:, 1], houses.log_radon)
	fit_slopes = dhmc_sample(slopes, t_slopes; delta=0.98, ad=:ReverseDiff)
	post_slopes = posterior_df(fit_slopes) do θ
		c = coefficients(slopes, θ)
		(; c..., e_y=houses.log_radon .- c.a[houses.county] .- c.b[houses.county] .* houses.floor)
	end
	dhmc_summary(post_slopes, [:g_a_0, :g_a_1, :g_b_0, :g_b_1, :sigma_a, :sigma_b, :rho, :sigma_y])
end

# ╔═╡ 713c8605-d641-56e2-8dac-a0d1d69902c0
slopes_mm = fit(MixedModel, @formula(log_radon ~ floor * log_uranium + (1 + floor | county)), houses; REML=true)

# ╔═╡ faffddc9-c677-592c-83b2-c1009a61a872
compare_estimates(slopes_mm, post_slopes, [:g_a_0, :g_b_0, :g_a_1, :g_b_1]; label="dhmc")

# ╔═╡ b7d81d2d-00fc-5a48-8298-3711c6f3c93c
md"R² is 1 minus the average variance of the errors divided by the average variance of the outcomes at that level. The average is over the draws."

# ╔═╡ 3b2fcf88-623a-5211-a80a-7d0da89eac10
begin
	mean_variance(m) = mean(var, eachrow(m))
	r_squared(e, theta) = 1 - mean_variance(e) / mean_variance(theta)
	DataFrame(; level=["houses, y", "intercepts, a", "slopes, b"], R2=round.([
		1 - mean_variance(draws(post_slopes, "e_y")) / var(houses.log_radon),
		r_squared(draws(post_slopes, "e_a"), draws(post_slopes, "a")),
		r_squared(draws(post_slopes, "e_b"), draws(post_slopes, "b"))]; digits=2))
end

# ╔═╡ 4da61008-2ff3-569d-b644-692c066a5dfd
md"### 21.6 Summarizing the amount of partial pooling."

# ╔═╡ 8cfcfc2f-35a2-5410-ae6e-b9b4bf4bdf2b
md"The model with one slope for all counties again. The script also adds a house without a measurement to the data, to predict it as in section 16.7. The summaries do not use that prediction, so it is left out here."

# ╔═╡ 71b718e0-6951-5264-bde6-5004c2764c53
md" #### The pooling factor of each county."

# ╔═╡ f59c9d1d-e98f-5042-8e7d-095e64d9d7ef
md"`omega[j]` is the share of the intercept of county `j` that comes from the county-level regression: near 1 for counties with few houses, near 0 for counties with many."

# ╔═╡ ec708ec6-4dc4-5deb-96b5-afe7680ea237
begin
	sigma_a_hat = median(post_radon.sigma_a)
	omega = min.((vec(std(draws(post_radon, "e_a"); dims=1)) ./ sigma_a_hat) .^ 2, 1)
	n_county = [count(==(j), houses.county) for j in 1:85]
	f_omega = Figure(; size=(600, 350))
	ax_omega = Axis(f_omega[1, 1]; xscale=log10, xticks=[1, 3, 10, 30, 100], xlabel="number of houses in the county", ylabel="omega", limits=(nothing, (0, 1.05)))
	scatter!(ax_omega, n_county, omega; color=:black, markersize=6)
	sigma_ratio = (median(post_radon.sigma_y) / sigma_a_hat)^2
	lines!(ax_omega, 1:120, n -> sigma_ratio / (n + sigma_ratio); color=:gray)
	f_omega
end

# ╔═╡ 21125604-658d-5d9c-8086-685db8e270fb
md"The line is the pooling factor for known standard deviations and coefficients, `(sigma_y² / n) / (sigma_y² / n + sigma_a²)`. Most points lie above it, because the uncertainty about the coefficients and about `sigma_a` adds to the standard errors."

# ╔═╡ b423ddd9-5b80-50b3-9d48-2fe8bf67032d
md" #### A summary for each batch of parameters."

# ╔═╡ 5d96cdd9-4d03-51bd-925a-3e0d58ed8b43
md"`lambda` compares the variance of the average errors with the average variance of the errors. It is 0 without pooling and 1 with complete pooling."

# ╔═╡ 927df899-35c9-5ab0-b7c4-352d202d8a23
begin
	pooling_factor(e) = 1 - var(vec(mean(e; dims=1))) / mean_variance(e)
	DataFrame(; batch=["houses, one slope", "intercepts, one slope", "houses, varying slopes", "intercepts, varying slopes", "slopes"], lambda=round.([
		pooling_factor(draws(post_radon, "e_y")), pooling_factor(draws(post_radon, "e_a")), pooling_factor(draws(post_slopes, "e_y")),
		pooling_factor(draws(post_slopes, "e_a")), pooling_factor(draws(post_slopes, "e_b"))]; digits=2))
end

# ╔═╡ d4703bac-9f6e-509a-94e8-875212bde051
md"### 21.7 Adding a predictor can increase the residual variance."

# ╔═╡ 2fe89513-f4c8-59e8-b543-0c07f4b99b84
md" ##### Three models: with uranium only, with the floor of the measurement as well, and with the share of houses in the county that were measured on the first floor, `x_mean`."

# ╔═╡ 0d5fc55d-126e-5ca1-bbe4-94d8a272f3b0
m1 = fit(MixedModel, @formula(log_radon ~ log_uranium + (1 | county)), houses; REML=true)

# ╔═╡ f09beb50-9cb3-580c-ac94-4b5c44a0ed78
m2 = fit(MixedModel, @formula(log_radon ~ log_uranium + floor + (1 | county)), houses; REML=true)

# ╔═╡ fa611c93-83e2-5a9d-bc44-3ed6688b284d
m3 = fit(MixedModel, @formula(log_radon ~ log_uranium + floor + x_mean + (1 | county)), houses; REML=true)

# ╔═╡ 28d1e511-d8f3-592f-84cb-dbf4ce9933d7
begin
	no_floor = radon_model(Symbol[], [:log_uranium])
	with_x_mean = radon_model([:floor], [:log_uranium, :x_mean])
	fit_no_floor = dhmc_sample(no_floor, t_radon(no_floor); delta=0.95, ad=:ReverseDiff)
	fit_x_mean = dhmc_sample(with_x_mean, t_radon(with_x_mean); delta=0.95, ad=:ReverseDiff)
	post_no_floor, post_x_mean = radon_df(no_floor, fit_no_floor), radon_df(with_x_mean, fit_x_mean)
	dhmc_summary(post_x_mean, [:g_0, :g, :b, :sigma_y, :sigma_a])
end

# ╔═╡ 37589bb3-3077-5a60-b54c-2e815e6d916a
compare_estimates(m1, post_no_floor, ["g_0", "g.1"]; label="dhmc")

# ╔═╡ 4f3d46b8-4db3-511a-9e95-77cb65ee0062
compare_estimates(m2, post_radon, ["g_0", "g.1", "b.1"]; label="dhmc")

# ╔═╡ 3f69de8a-6137-5c42-a2ea-bcec6c81f9ed
compare_estimates(m3, post_x_mean, ["g_0", "g.1", "b.1", "g.2"]; label="dhmc")

# ╔═╡ f662b481-af3e-54e6-92ef-63fa17ecf8f1
md" ##### The standard deviations: `lmer`-style estimates of MixedModels.jl and the medians of DynamicHMC.jl."

# ╔═╡ e3b313b8-7033-58c9-9403-039d766f3b39
let
	posts = [post_no_floor, post_radon, post_x_mean]
	DataFrame(; model=["uranium", "uranium + floor", "uranium + floor + x_mean"],
		sigma_y=[round(m.σ; digits=3) for m in (m1, m2, m3)], sigma_y_dhmc=[round(median(p.sigma_y); digits=3) for p in posts],
		sigma_a=[round(only(m.σs.county); digits=3) for m in (m1, m2, m3)], sigma_a_dhmc=[round(median(p.sigma_a); digits=3) for p in posts])
end

# ╔═╡ 91ff518a-a43b-5ace-9537-db9f988c8a39
md"With the floor in the model, the houses vary less around their county intercept, as expected, but the county intercepts vary more: `sigma_a` goes up from 0.12 to 0.16 in MixedModels.jl. Counties with more radon in the soil have more houses without a basement, where radon levels are lower. Without the floor in the model, these two differences partly cancel. With `x_mean` as a county-level predictor, `sigma_a` goes down again, to 0.14."

# ╔═╡ b9b04f90-6d7e-59c8-be44-bee192edcad0
md" ###### Figure 21.9. Made-up counties, as in the script. Counties with more radon in the soil have more measurements on the first floor (`x = 1`), so that the county averages without the floor in the model look more alike than the counties are."

# ╔═╡ 9cbaa64a-280f-5e83-bf66-7ff60fb3f31c
let
	Random.seed!(217)
	standardize(z) = (z .- mean(z)) ./ std(z)
	f = Figure(; size=(1000, 350))
	for (col, (title, a, n1)) in enumerate((("naturally low-radon county", 1.0, 2), ("intermediate county", 1.8, 10), ("naturally high-radon county", 2.6, 18)))
		ax = Axis(f[1, col]; title, xlabel="floor", ylabel="log radon level", xticks=[0, 1], yticks=[-1, 1, 3], limits=(-0.1, 1.1, -3, 4.5))
		x = vcat(fill(1, n1), fill(0, 20 - n1))
		scatter!(ax, x, a .- 2 .* x .+ 0.8 .* vcat(standardize(randn(n1)), standardize(randn(20 - n1))); color=:black, markersize=6)
		lines!(ax, [0, 1], [a, a - 2]; color=:black, linewidth=1)
	end
	f
end

# ╔═╡ 159805ac-4de4-5f89-9921-5efc872a5799
md"### 21.8 Multiple comparisons and statistical significance."

# ╔═╡ 9a7d76e6-c93c-5896-bfbb-cbf6724e3dc4
md"The Bugs model has no data. Here it is used for the eight schools of section 19.4: the estimated effects of coaching in 8 schools, with their standard errors."

# ╔═╡ d3d6b0ab-2740-5b44-a011-a41cf197fc1b
schools = (J=8, y=[28.0, 8, -3, 7, -1, 1, 18, 12], sigma_y=[15.0, 10, 16, 11, 9, 11, 10, 18]);

# ╔═╡ 6372df97-b473-5188-b643-3a6d315ba352
comparisons_stan = "
data {
	int<lower=1> J;
	vector[J] y;
	vector<lower=0>[J] sigma_y;
}
parameters {
	real mu_theta;
	real<lower=0> sigma_theta;
	vector[J] eta;
}
transformed parameters {
	vector[J] e_theta = sigma_theta * eta;
	vector[J] theta = mu_theta + e_theta;
}
model {
	eta ~ std_normal();
	mu_theta ~ normal(0, 100);
	y ~ normal(theta, sigma_y);
}";

# ╔═╡ f1d24af6-7373-55e8-906f-ffadb314ffe2
begin
	struct Comparisons
		y::Vector{Float64}
		sigma_y::Vector{Float64}
	end

	function school_effects(::Comparisons, θ)
		e_theta = θ.sigma_theta .* θ.eta
		(; e_theta, theta=θ.mu_theta .+ e_theta)
	end

	(m::Comparisons)(θ) = sum(logpdf.(Normal(), θ.eta)) + logpdf(Normal(0, 100), θ.mu_theta) +
		sum(logpdf.(Normal.(school_effects(m, θ).theta, m.sigma_y), m.y))
end

# ╔═╡ de75a048-2d4f-5f79-8681-181dea038b9a
t_comparisons = as((mu_theta=asℝ, sigma_theta=asℝ₊, eta=as(Vector, 8)))

# ╔═╡ 0ef36828-e264-5264-a017-96c05810fbde
begin
	comparisons = Comparisons(schools.y, schools.sigma_y)
	fit_theta = dhmc_sample(comparisons, t_comparisons; delta=0.99)
	post_theta = posterior_df(θ -> school_effects(comparisons, θ), fit_theta)
	dhmc_summary(post_theta, [:mu_theta, :sigma_theta, :theta])
end

# ╔═╡ 6ade33f5-c1ee-5646-9711-173e4930bc7f
md" ##### All 28 differences between two schools, with 95% intervals: from the separate estimates, and from the multilevel model."

# ╔═╡ bbe8f11e-d40b-5c8b-aa32-382e28576b8a
let
	pairs = [(j, k) for j in 1:8 for k in (j+1):8]
	theta = draws(post_theta, "theta")
	f = Figure(; size=(900, 400))
	for (col, title) in enumerate(("separate estimates", "multilevel model"))
		ax = Axis(f[1, col]; title, xlabel="pair of schools", ylabel="difference", limits=(nothing, (-60, 80)))
		for (i, (j, k)) in enumerate(pairs)
			if col == 1
				d, se = schools.y[j] - schools.y[k], hypot(schools.sigma_y[j], schools.sigma_y[k])
				lower, upper = d - 1.96se, d + 1.96se
			else
				z = theta[:, j] .- theta[:, k]
				d, lower, upper = median(z), quantile(z, 0.025), quantile(z, 0.975)
			end
			lines!(ax, [i, i], [lower, upper]; color=:black, linewidth=1)
			scatter!(ax, i, d; color=:black, markersize=6)
		end
		hlines!(ax, 0; color=:gray)
	end
	f
end

# ╔═╡ e86894cc-81b9-5a3a-a3c5-40cba8c216e0
md"The multilevel model pulls the differences toward 0. It needs no correction for the number of comparisons: where the data say little about the differences between the groups, the model moves the estimates closer together."



# ╔═╡ 1914bdcc-2caa-5410-90f0-d2bc33546904
md" ### Comparison with Stan."

# ╔═╡ 68387e5b-4794-55cd-a536-de2a1f06c8f2
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ ce3e8d6c-7684-5b32-90b7-a81bf081a6eb
stan_results = if compare_stan
	radon_data(m::Radon) = (N=length(m.y), J=85, K=size(m.X, 2), L=size(m.U, 2), m.county, m.X, m.U, m.y)
	params = [:g_0, :g, :sigma_a, :sigma_y, :a, :e_a, :s_y, :s_a]
	compare(name, prog, data, post, params, delta) = compare_with_stan(name, prog, data, post; params, method=Sample(; delta))
	r_radon = compare("radon", radon_stan, radon_data(radon), post_radon, [params; :b], 0.95)
	[
		r_radon,
		compare("radon, without floor", r_radon.model, radon_data(no_floor), post_no_floor, params, 0.95),
		compare("radon, with x_mean", r_radon.model, radon_data(with_x_mean), post_x_mean, [params; :b], 0.95),
		compare("pilots", pilots_stan, (N=nrow(pilots), J=5, K=8, pilots.treatment, pilots.airport, pilots.y), post_pilots,
			[:mu, :sigma_y, :sigma_g, :sigma_d, :g, :d, :s_y, :s_g, :s_d], 0.99),
		compare("varying slopes", slopes_stan, (N=nrow(houses), J=85, houses.county, x=houses.floor, u=radon.U[:, 1], y=houses.log_radon), post_slopes,
			[:g_a_0, :g_a_1, :g_b_0, :g_b_1, :sigma_a, :sigma_b, :rho, :sigma_y, :a, :b, :e_a, :e_b], 0.98),
		compare("eight schools", comparisons_stan, schools, post_theta, [:mu_theta, :sigma_theta, :theta], 0.99),
	]
end;

# ╔═╡ fc0349d3-c38a-5837-b90e-767b8acacc77
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ d31e6fe7-63ae-5039-8442-c0dc034ddd61
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ 98eecbfc-acc2-57d4-8dc6-f3365cf5359f
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─007cd006-f430-5698-8827-78e39ccb5187
# ╟─23adc185-2146-5c7e-a204-ed8e4d530d4d
# ╠═9c4836fd-9ddd-50f9-8c20-0e3347aed2d8
# ╟─e4019c12-b2b3-55be-9134-0e79f2e62766
# ╠═668a7620-9cf6-5b44-a471-fbc7fefa5b49
# ╠═82a68e56-19a4-5238-a79d-e89e5a6ce4af
# ╠═81454014-4ef5-5cbb-a8f7-1d464cee80a7
# ╟─56fd2ff0-cabf-53f8-a104-f13987f90e77
# ╠═a4242daf-1e14-5bdf-8f55-03b5259a100b
# ╠═a5674177-fd56-5752-8f49-de57663db228
# ╟─a074aa8e-9128-5fc8-96d2-73bf78460e2d
# ╠═02d0fff6-979d-5bf2-a20b-90f3664cd865
# ╟─2476bc35-f3bb-5a14-8b70-1d5520e7d5d0
# ╠═ab1137d8-1097-547d-9ab9-2f661a4bf3d3
# ╠═5ace788c-f233-5f14-8211-0a1709642160
# ╠═2c72d51b-db14-5b94-b1da-589fc7f3de7a
# ╠═e4514d52-5c97-59a3-bcd2-5075eedcd99c
# ╟─ae81199e-1417-591e-9f7d-339b5fef5ba5
# ╠═a4d81818-146a-56b6-a766-e71bbcb78c73
# ╠═b1fba240-3aac-59f4-8028-ab64ede97719
# ╟─b48c5948-5ab6-5cfe-8871-d540bb5b30dc
# ╠═66e9d268-a9fd-5959-90ac-2d04b0026583
# ╟─d58d755e-65b9-5492-b8d8-dca961431a61
# ╟─480ede3a-d20a-56f6-9c5f-a1c8b73fbfb9
# ╟─9d4aea95-480e-5d96-9474-f1e3bf747c4f
# ╟─9f911f22-0332-579a-8e6d-61af2b453dd3
# ╠═692560c0-ab5f-5321-986c-f495ab4b1e16
# ╟─3f1ce6c2-1923-5d7b-9d9f-58d1dbb581fb
# ╟─654c469d-2b97-5b87-901c-0b48b78aa6cc
# ╠═829537e8-1ab6-5e63-a064-95f74789b027
# ╠═638f2ad0-8bc2-56c1-b1c3-7c9ca2756b37
# ╠═a26721bf-3ee7-5be2-b6aa-eba84afa3eb0
# ╠═8b4ef314-3c1a-56a9-b9c9-cc6cd33337a9
# ╠═ed4fa3e4-1c31-5ad5-a0a1-9919309378fe
# ╠═98d27e31-d37d-597f-8933-25a28dcf16d8
# ╠═94b1c8aa-6126-57a1-9dba-3340a66bef1c
# ╟─8de292a8-cd95-5c21-ad28-e0373efe55e6
# ╟─022bafb4-6eb8-5e0d-ac2b-0420bf0f0eca
# ╠═83c1efb9-167c-5733-90f6-be34a8d4c2b1
# ╟─598ffc5a-9132-5b90-b845-22078d6112cf
# ╟─d7c87633-e17c-5759-a02a-8b4022baacad
# ╠═d80fccb6-9eb4-549e-9ab7-4277a548d3ac
# ╠═7aa27a3a-ccc3-59f7-9d83-d2ba24c405b3
# ╠═a0d3f4e4-301c-5faa-a5a6-f0c93220f830
# ╠═ea40a05f-e5ef-5443-9aaf-b100c0f7c354
# ╠═713c8605-d641-56e2-8dac-a0d1d69902c0
# ╠═faffddc9-c677-592c-83b2-c1009a61a872
# ╟─b7d81d2d-00fc-5a48-8298-3711c6f3c93c
# ╠═3b2fcf88-623a-5211-a80a-7d0da89eac10
# ╟─4da61008-2ff3-569d-b644-692c066a5dfd
# ╟─8cfcfc2f-35a2-5410-ae6e-b9b4bf4bdf2b
# ╟─71b718e0-6951-5264-bde6-5004c2764c53
# ╟─f59c9d1d-e98f-5042-8e7d-095e64d9d7ef
# ╠═ec708ec6-4dc4-5deb-96b5-afe7680ea237
# ╟─21125604-658d-5d9c-8086-685db8e270fb
# ╟─b423ddd9-5b80-50b3-9d48-2fe8bf67032d
# ╟─5d96cdd9-4d03-51bd-925a-3e0d58ed8b43
# ╠═927df899-35c9-5ab0-b7c4-352d202d8a23
# ╟─d4703bac-9f6e-509a-94e8-875212bde051
# ╟─2fe89513-f4c8-59e8-b543-0c07f4b99b84
# ╠═0d5fc55d-126e-5ca1-bbe4-94d8a272f3b0
# ╠═f09beb50-9cb3-580c-ac94-4b5c44a0ed78
# ╠═fa611c93-83e2-5a9d-bc44-3ed6688b284d
# ╠═28d1e511-d8f3-592f-84cb-dbf4ce9933d7
# ╠═37589bb3-3077-5a60-b54c-2e815e6d916a
# ╠═4f3d46b8-4db3-511a-9e95-77cb65ee0062
# ╠═3f69de8a-6137-5c42-a2ea-bcec6c81f9ed
# ╟─f662b481-af3e-54e6-92ef-63fa17ecf8f1
# ╠═e3b313b8-7033-58c9-9403-039d766f3b39
# ╟─91ff518a-a43b-5ace-9537-db9f988c8a39
# ╟─b9b04f90-6d7e-59c8-be44-bee192edcad0
# ╠═9cbaa64a-280f-5e83-bf66-7ff60fb3f31c
# ╟─159805ac-4de4-5f89-9921-5efc872a5799
# ╟─9a7d76e6-c93c-5896-bfbb-cbf6724e3dc4
# ╠═d3d6b0ab-2740-5b44-a011-a41cf197fc1b
# ╠═6372df97-b473-5188-b643-3a6d315ba352
# ╠═f1d24af6-7373-55e8-906f-ffadb314ffe2
# ╠═de75a048-2d4f-5f79-8681-181dea038b9a
# ╠═0ef36828-e264-5264-a017-96c05810fbde
# ╟─6ade33f5-c1ee-5646-9711-173e4930bc7f
# ╠═bbe8f11e-d40b-5c8b-aa32-382e28576b8a
# ╟─e86894cc-81b9-5a3a-a3c5-40cba8c216e0
# ╟─1914bdcc-2caa-5410-90f0-d2bc33546904
# ╟─68387e5b-4794-55cd-a536-de2a1f06c8f2
# ╠═ce3e8d6c-7684-5b32-90b7-a81bf081a6eb
# ╠═fc0349d3-c38a-5837-b90e-767b8acacc77
# ╟─d31e6fe7-63ae-5039-8442-c0dc034ddd61
# ╠═98eecbfc-acc2-57d4-8dc6-f3365cf5359f
