### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ a64428af-f919-5a83-b0b5-0f500038ba16
using Pkg

# ╔═╡ 4c0d8734-f9af-5903-af5a-3da87ee78236
Pkg.activate(expanduser("~/.julia/dev/ARMDHMCPluto"))

# ╔═╡ d2e0fbca-c326-54c3-ad7e-4085f40aafa5
begin
    # Specific to this notebook
    using MixedModels
    using Random

    # Graphics related
    using CairoMakie

    # Include basic packages
    using ARMModeling, DynamicHMC, TransformVariables
end

# ╔═╡ 2d487342-b546-5962-8e03-4a79c146b215
md"## 17-Multilevel linear and generalized linear models in DynamicHMC."

# ╔═╡ 0c83e7f8-c1e8-5ddd-b0d4-1721d16eb9d9
md" ###### Widen the cells."

# ╔═╡ 2b5c21fa-fd6f-5918-b4c5-3f36b4dcaab7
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

# ╔═╡ 4fd969df-0ab7-5636-8fc3-6d30d5a6efcb
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ 406a2069-fb72-53a0-80e7-e84e98ac5dbb
md"""
This is the DynamicHMC version of the chapter 17 notebook in ARMCmdStanPluto.jl. Below each Stan program is its translation: a struct with the data, a method that returns the log density, and a transformation with the constraints of the parameters.

The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation.
"""

# ╔═╡ 6b943ae2-cac0-53ed-9c5b-0525059b8c12
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ 61f6778a-ef92-52fa-8ed3-f770f223bc9a
if compare_stan
	using CmdStan
end

# ╔═╡ e9ce3cc7-c7f0-5cf6-a792-55cb279422c6
md"""
This notebook follows the R scripts and Bugs models of chapter 17, with DynamicHMC models in place of the Bugs models. The data on police stops (17.5) and storable votes (17.6) are not available, so those sections use simulated data.

The Bugs models have uniform priors between 0 and 100 for the standard deviations. Here the standard deviations of the group effects have half-normal priors with scale 1, which keep them away from very large values when there are only a few groups. The coefficients have flat priors. Except in sections 17.5 and 17.6, the group effects are written with standard normal `eta`, which samples well when a standard deviation can be close to 0.
"""

# ╔═╡ ecc28968-fa85-53d3-886e-b2a3800307c3
md"### 17.1 Varying-intercept, varying-slope models."

# ╔═╡ a5b47eb7-2d59-5a94-8a43-f15bb7968d61
md"The radon measurements of chapters 12, 13 and 16. The intercept and the coefficient of `floor` vary by county."

# ╔═╡ 436f4954-d0e5-5321-92d1-dd3d17a9915f
houses, counties = minnesota_radon();

# ╔═╡ b95ae8b8-cf67-5e9e-8c30-0ec940e88887
first(houses, 5)

# ╔═╡ 9718307f-824b-5956-8f00-4d307db68a09
radon_y, radon_x, radon_county = houses.log_radon, houses.floor, houses.county;

# ╔═╡ 91c96862-f7a2-540a-8fb9-6e732d6c444a
md" ##### No correlation between the intercepts and slopes. `U` holds the group-level predictors. With only the constant (`L = 1`) this is the model of section 17.1, and with uranium that of section 17.2."

# ╔═╡ a602842a-f969-5933-beef-8aa32f1c871c
simple_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of counties
	int<lower=1> L;                          // number of group-level predictors, with the constant
	array[N] int<lower=1, upper=J> county;
	vector[N] x;                             // floor
	matrix[J, L] U;                          // group-level predictors; the first column is 1
	vector[N] y;
}
parameters {
	vector[L] g_a;                           // group-level coefficients of the intercepts
	vector[L] g_b;                           // group-level coefficients of the slopes
	real<lower=0> sigma_a;
	real<lower=0> sigma_b;
	real<lower=0> sigma_y;
	vector[J] eta_a;
	vector[J] eta_b;
}
transformed parameters {
	vector[J] a = U * g_a + sigma_a * eta_a;
	vector[J] b = U * g_b + sigma_b * eta_b;
}
model {
	eta_a ~ std_normal();
	eta_b ~ std_normal();
	sigma_a ~ normal(0, 1);
	sigma_b ~ normal(0, 1);
	y ~ normal(a[county] + b[county] .* x, sigma_y);
}";

# ╔═╡ 6d32c2a6-4f44-53f0-a58e-71442f425b46
begin
	struct Simple
		county::Vector{Int}
		x::Vector{Float64}
		U::Matrix{Float64}
		y::Vector{Float64}
	end

	# The `transformed parameters` block: the intercepts and the slopes of the counties
	coefficients(m::Simple, θ) =
		(a=m.U * θ.g_a .+ θ.sigma_a .* θ.eta_a, b=m.U * θ.g_b .+ θ.sigma_b .* θ.eta_b)

	function (m::Simple)(θ)
		(; a, b) = coefficients(m, θ)
		sum(logpdf.(Normal(), θ.eta_a)) + sum(logpdf.(Normal(), θ.eta_b)) +
			logpdf(Normal(0, 1), θ.sigma_a) + logpdf(Normal(0, 1), θ.sigma_b) +
			sum(logpdf.(Normal.(a[m.county] .+ b[m.county] .* m.x, θ.sigma_y), m.y))
	end
end

# ╔═╡ 705860bb-28df-5e36-a6e1-3fc7d91836a4
t_simple(L) = as((g_a=as(Vector, L), g_b=as(Vector, L), sigma_a=asℝ₊, sigma_b=asℝ₊, sigma_y=asℝ₊,
	eta_a=as(Vector, 85), eta_b=as(Vector, 85)))

# ╔═╡ 8c914b8c-64b3-50fd-b490-7a91e4b5b986
U_1 = ones(nrow(counties), 1);   # only the constant

# ╔═╡ e43bb942-0e2e-52ec-b343-68eff361df8c
md" ##### The same with MixedModels.jl; `zerocorr` leaves out the correlation."

# ╔═╡ 620848fa-c2db-514e-bc0c-8ea58529b221
simple_mm = fit(MixedModel, @formula(log_radon ~ floor + zerocorr(1 + floor | county)), houses; REML=true)

# ╔═╡ 897f4e02-a1d0-55df-a1b4-704e430b58df
md" ##### Modeling the correlation. The slope error has a part `rho` that it shares with the intercept error. This gives the intercepts and slopes of the counties a bivariate normal distribution with correlation `rho`, which has a uniform prior."

# ╔═╡ 0611775a-5f6c-59ab-bf99-5a2832fa0e0f
corr_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;
	int<lower=1> L;
	array[N] int<lower=1, upper=J> county;
	vector[N] x;
	matrix[J, L] U;
	vector[N] y;
}
parameters {
	vector[L] g_a;
	vector[L] g_b;
	real<lower=0> sigma_a;
	real<lower=0> sigma_b;
	real<lower=-1, upper=1> rho;
	real<lower=0> sigma_y;
	vector[J] eta_a;
	vector[J] eta_b;
}
transformed parameters {
	vector[J] a = U * g_a + sigma_a * eta_a;
	vector[J] b = U * g_b + sigma_b * (rho * eta_a + sqrt(1 - square(rho)) * eta_b);
}
model {
	eta_a ~ std_normal();
	eta_b ~ std_normal();
	sigma_a ~ normal(0, 1);
	sigma_b ~ normal(0, 1);
	y ~ normal(a[county] + b[county] .* x, sigma_y);
}";

# ╔═╡ d6cef9b1-e399-598b-93d0-8d17139d26d8
begin
	struct Corr
		county::Vector{Int}
		x::Vector{Float64}
		U::Matrix{Float64}
		y::Vector{Float64}
	end

	coefficients(m::Corr, θ) =
		(a=m.U * θ.g_a .+ θ.sigma_a .* θ.eta_a,
			b=m.U * θ.g_b .+ θ.sigma_b .* (θ.rho .* θ.eta_a .+ sqrt(1 - θ.rho^2) .* θ.eta_b))

	function (m::Corr)(θ)
		(; a, b) = coefficients(m, θ)
		sum(logpdf.(Normal(), θ.eta_a)) + sum(logpdf.(Normal(), θ.eta_b)) +
			logpdf(Normal(0, 1), θ.sigma_a) + logpdf(Normal(0, 1), θ.sigma_b) +
			sum(logpdf.(Normal.(a[m.county] .+ b[m.county] .* m.x, θ.sigma_y), m.y))
	end
end

# ╔═╡ c942d103-347c-5af7-8f05-574fb4fce5a5
# `as_interval(-1, 1)` is Stan's `<lower=-1, upper=1>`
t_corr(L) = as((g_a=as(Vector, L), g_b=as(Vector, L), sigma_a=asℝ₊, sigma_b=asℝ₊, rho=as_interval(-1, 1), sigma_y=asℝ₊,
	eta_a=as(Vector, 85), eta_b=as(Vector, 85)))

# ╔═╡ 1b68d655-bf72-56ff-b71e-d6baa64c3a6f
corr_mm = fit(MixedModel, @formula(log_radon ~ floor + (1 + floor | county)), houses; REML=true)

# ╔═╡ 15bdbcc2-0d5e-5159-a3e6-321eca603da2
md" ##### The scaled inverse-Wishart model, for any number `K` of varying coefficients. `X` holds their predictors, with the constant in the first column. The covariance matrix has an inverse-Wishart distribution with `K + 1` degrees of freedom, which gives each correlation a uniform prior. The factors `xi` let the data set the scale of each coefficient. Here `mu` is a parameter itself, instead of `xi * mu_raw`."

# ╔═╡ 769d4ed1-b1aa-56e4-8817-b380bb99edda
wishart_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;
	int<lower=1> K;                          // number of varying coefficients
	array[N] int<lower=1, upper=J> county;
	matrix[N, K] X;                          // the first column is 1
	vector[N] y;
}
parameters {
	vector[K] mu;
	vector<lower=0>[K] xi;
	cholesky_factor_cov[K] L_raw;            // Cholesky factor of Sigma_raw
	real<lower=0> sigma_y;
	matrix[K, J] eta;
}
transformed parameters {
	matrix[J, K] B = rep_matrix(mu', J) + (diag_pre_multiply(xi, L_raw) * eta)';
}
model {
	to_vector(eta) ~ std_normal();
	xi ~ normal(0, 1);
	L_raw ~ inv_wishart_cholesky(K + 1, identity_matrix(K));
	y ~ normal(rows_dot_product(B[county], X), sigma_y);
}
generated quantities {
	matrix[K, K] rho_B;
	vector[K] sigma_B;
	{
		matrix[K, K] Sigma_raw = multiply_lower_tri_self_transpose(L_raw);
		vector[K] sd_raw = sqrt(diagonal(Sigma_raw));
		rho_B = quad_form_diag(Sigma_raw, inv(sd_raw));
		sigma_B = xi .* sd_raw;
	}
}";

# ╔═╡ 82d0ecc3-d8f6-532f-bbdd-3188bd474ca3
begin
	struct Wishart
		county::Vector{Int}
		X::Matrix{Float64}
		y::Vector{Float64}
	end

	# The Cholesky factor `L_raw`, from its diagonal and the elements below it
	function lower_triangular(d, low)
		K = length(d)
		[i == j ? d[i] : i > j ? low[(i - 1) * (i - 2) ÷ 2 + j] : zero(d[1]) for i in 1:K, j in 1:K]
	end

	# `inv_wishart_cholesky(K + 1, identity_matrix(K))`, without the constant: the inverse-Wishart
	# density of L * L', and the Jacobian of L -> L * L'
	function inv_wishart_cholesky(L)
		K = size(L, 1)
		log_diagonal = [log(L[i, i]) for i in 1:K]
		-(2K + 2) * sum(log_diagonal) - sum(abs2, inv(LowerTriangular(L))) / 2 +
			sum((K - i + 1) * log_diagonal[i] for i in 1:K)
	end

	# A row for each county, a column for each varying coefficient
	coefficients(m::Wishart, θ) =
		θ.mu' .+ (θ.xi .* (lower_triangular(θ.L_diagonal, θ.L_below) * θ.eta))'

	function (m::Wishart)(θ)
		B = coefficients(m, θ)
		mu_y = sum(B[m.county, k] .* m.X[:, k] for k in axes(m.X, 2))
		sum(logpdf.(Normal(), θ.eta)) + sum(logpdf.(Normal(0, 1), θ.xi)) +
			inv_wishart_cholesky(lower_triangular(θ.L_diagonal, θ.L_below)) +
			sum(logpdf.(Normal.(mu_y, θ.sigma_y), m.y))
	end
end

# ╔═╡ 6095fa77-a5d7-56af-bd50-63f24746825b
t_wishart(J, K) = as((mu=as(Vector, K), xi=as(Vector, asℝ₊, K), L_diagonal=as(Vector, asℝ₊, K), L_below=as(Vector, K * (K - 1) ÷ 2),
	sigma_y=asℝ₊, eta=as(Array, K, J)))

# ╔═╡ addd0042-974e-5a50-926c-72acba830a22
X = [ones(nrow(houses)) houses.floor];

# ╔═╡ fcb6f81c-449c-52a9-b43b-08269b4e4a7b
md" ###### Posterior distributions of the correlation and the two standard deviations. The two priors give nearly the same results. The data say little about the correlation."

# ╔═╡ 72ec36d7-6752-5fd6-bdb2-cbe3bdf7f175
md" ##### Several varying coefficients, and coefficients that don't vary. `X` holds the predictors of the varying coefficients, `X_0` those of the others, and `U` the group-level predictors. The correlation matrix has a uniform prior: `lkj_corr_cholesky(1)`. This prior does the work of the scaled inverse-Wishart distribution, and keeps the standard deviations and the correlations apart. `corr_cholesky_factor(K)` of TransformVariables.jl is the transpose of `cholesky_factor_corr[K]`."

# ╔═╡ 16d0be09-21d6-5ab8-a9e8-7be31a7b27ff
multi_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of groups
	int<lower=1> K;                          // number of varying coefficients
	int<lower=1> K_0;                        // number of coefficients that do not vary
	int<lower=1> L;                          // number of group-level predictors, with the constant
	array[N] int<lower=1, upper=J> group;
	matrix[N, K] X;
	matrix[N, K_0] X_0;
	matrix[J, L] U;
	vector[N] y;
}
parameters {
	vector[K_0] b_0;
	matrix[K, L] G;                          // group-level coefficients: a row for each varying coefficient
	vector<lower=0>[K] sigma_B;
	cholesky_factor_corr[K] R;
	real<lower=0> sigma_y;
	matrix[K, J] eta;
}
transformed parameters {
	matrix[J, K] B = U * G' + (diag_pre_multiply(sigma_B, R) * eta)';
}
model {
	to_vector(eta) ~ std_normal();
	R ~ lkj_corr_cholesky(1);
	sigma_B ~ normal(0, 1);
	y ~ normal(X_0 * b_0 + rows_dot_product(B[group], X), sigma_y);
}
generated quantities {
	matrix[K, K] rho_B = multiply_lower_tri_self_transpose(R);
}";

# ╔═╡ b10bcdab-737d-5320-8a74-e36538250dd4
begin
	struct Multi
		group::Vector{Int}
		X::Matrix{Float64}
		X_0::Matrix{Float64}
		U::Matrix{Float64}
		y::Vector{Float64}
	end

	# A row for each group, a column for each varying coefficient
	coefficients(m::Multi, θ) = m.U * θ.G' .+ (θ.sigma_B .* (θ.R' * θ.eta))'

	# `lkj_corr_cholesky(1)`, without the constant
	lkj_cholesky(R) = (K = size(R, 1); sum((K - i) * log(R[i, i]) for i in 2:K))

	function (m::Multi)(θ)
		B = coefficients(m, θ)
		mu = m.X_0 * θ.b_0 .+ sum(B[m.group, k] .* m.X[:, k] for k in axes(m.X, 2))
		sum(logpdf.(Normal(), θ.eta)) + lkj_cholesky(θ.R) + sum(logpdf.(Normal(0, 1), θ.sigma_B)) +
			sum(logpdf.(Normal.(mu, θ.sigma_y), m.y))
	end
end

# ╔═╡ 3b94f4b9-b46c-5f4d-a05e-b20c13798086
begin
	simple = Simple(radon_county, radon_x, U_1, radon_y)
	# ReverseDiff is faster than the default ForwardDiff for models with many parameters
	fit_simple = dhmc_sample(simple, t_simple(1); delta=0.95, ad=:ReverseDiff)
	post_simple = posterior_df(θ -> coefficients(simple, θ), fit_simple)
	dhmc_summary(post_simple, [:g_a, :g_b, :sigma_a, :sigma_b, :sigma_y])
end

# ╔═╡ f6583dda-0876-5370-968e-7f15683b9158
compare_estimates(simple_mm, post_simple, ["g_a.1", "g_b.1"]; label="dhmc")

# ╔═╡ 8d2d2d73-6358-5d59-ab0f-d76d81e0a335
begin
	corr = Corr(radon_county, radon_x, U_1, radon_y)
	fit_corr = dhmc_sample(corr, t_corr(1); delta=0.95, ad=:ReverseDiff)
	post_corr = posterior_df(θ -> coefficients(corr, θ), fit_corr)
	dhmc_summary(post_corr, [:g_a, :g_b, :sigma_a, :sigma_b, :rho, :sigma_y])
end

# ╔═╡ fd56af9e-5976-5e52-a453-82f555b8367c
compare_estimates(corr_mm, post_corr, ["g_a.1", "g_b.1"]; label="dhmc")

# ╔═╡ daa460d2-0b47-5091-8374-c03c3f0a91f8
begin
	wishart = Wishart(radon_county, X, radon_y)
	fit_wishart = dhmc_sample(wishart, t_wishart(85, 2); delta=0.99, ad=:ReverseDiff)
	# With the `generated quantities` block
	post_wishart = posterior_df(fit_wishart) do θ
		L_raw = lower_triangular(θ.L_diagonal, θ.L_below)
		Sigma_raw = L_raw * L_raw'
		sd_raw = sqrt.(diag(Sigma_raw))
		(B=coefficients(wishart, θ), rho_B=Sigma_raw ./ (sd_raw * sd_raw'), sigma_B=θ.xi .* sd_raw)
	end
	dhmc_summary(post_wishart, ["mu", "sigma_B", "rho_B.1.2", "sigma_y"])
end

# ╔═╡ 094a2475-95e9-5b82-b63a-f3be3921f47a
compare_estimates(corr_mm, post_wishart, ["mu.1", "mu.2"]; label="dhmc")

# ╔═╡ a05ef7f7-6a6e-57b4-bdd6-57421dab8388
let
	f = Figure(; size=(1100, 350))
	for (i, (title, v, w)) in enumerate((("correlation", :rho, "rho_B.1.2"), ("sd of the intercepts", :sigma_a, "sigma_B.1"),
			("sd of the slopes", :sigma_b, "sigma_B.2")))
		ax = Axis(f[1, i]; title)
		density!(ax, post_corr[:, v]; color=(:black, 0.1), strokecolor=:black, strokewidth=2, label="uniform correlation")
		density!(ax, post_wishart[:, w]; color=(:darkred, 0.1), strokecolor=:darkred, strokewidth=2, label="scaled inverse-Wishart")
		i == 1 && axislegend(ax; position=:rt)
	end
	f
end

# ╔═╡ 62c5132e-a718-5f32-9841-0729eb37ab92
t_multi(J, K, K_0, L) = as((b_0=as(Vector, K_0), G=as(Array, K, L), sigma_B=as(Vector, asℝ₊, K), R=corr_cholesky_factor(K),
	sigma_y=asℝ₊, eta=as(Array, K, J)))

# ╔═╡ e1dcfcf6-add3-5dbc-ad70-e44417995507
# The draws with the coefficients of the groups and the correlation matrix
multi_df(m, fit) = posterior_df(θ -> (B=coefficients(m, θ), rho_B=θ.R' * θ.R), fit)

# ╔═╡ 6f4be487-06bd-562e-aaac-f5d2c6c8a701
md"The scripts have no data for this model. Here the coefficient that doesn't vary is that of `winter`: 1 for measurements that started in December, January or February."

# ╔═╡ 787af37d-969e-5de3-a348-e1c659d7d2d0
houses.winter = Int.(in.(houses.month, Ref((12, 1, 2))));

# ╔═╡ 8364700f-a77c-53b7-abac-c4d9f97b4cf4
X_0 = reshape(houses.winter, :, 1);

# ╔═╡ 3bd2ef83-8341-549f-9e26-30f2dfeed39f
begin
	winter = Multi(radon_county, X, X_0, U_1, radon_y)
	fit_winter = dhmc_sample(winter, t_multi(85, 2, 1, 1); delta=0.95, ad=:ReverseDiff)
	post_winter = multi_df(winter, fit_winter)
	dhmc_summary(post_winter, ["b_0", "G", "sigma_B", "rho_B.1.2", "sigma_y"])
end

# ╔═╡ 2f164603-2d98-5d2f-9678-cb8b3cbce54b
winter_mm = fit(MixedModel, @formula(log_radon ~ floor + winter + (1 + floor | county)), houses; REML=true)

# ╔═╡ 027c12f5-6519-51fd-93ea-0da4a0b8ffe5
compare_estimates(winter_mm, post_winter, ["G.1.1", "G.2.1", "b_0.1"]; label="dhmc")

# ╔═╡ 4881ef31-129c-5a87-8c44-e1a6068a4fab
md"### 17.2 Varying intercepts and slopes with group-level predictors."

# ╔═╡ db9837a6-455e-5a38-8c4d-0a69ab2a3a80
md"Log uranium is the predictor for both the intercepts and the slopes of the counties. The slope of `floor` on uranium is the interaction `floor & log_uranium`."

# ╔═╡ 877a8363-551c-5898-ab3c-f9f45f2aa1cd
begin
	U_2 = [ones(nrow(counties)) counties.log_uranium]
	houses.log_uranium = counties.log_uranium[houses.county]
end;

# ╔═╡ 4e39e069-6df5-5024-85e6-ad30268c85dc
md" ##### Without a correlation."

# ╔═╡ 800aa66c-c0eb-57e6-b923-fadaddb374ac
begin
	simple_u = Simple(radon_county, radon_x, U_2, radon_y)
	fit_simple_u = dhmc_sample(simple_u, t_simple(2); delta=0.95, ad=:ReverseDiff)
	post_simple_u = posterior_df(θ -> coefficients(simple_u, θ), fit_simple_u)
	dhmc_summary(post_simple_u, [:g_a, :g_b, :sigma_a, :sigma_b, :sigma_y])
end

# ╔═╡ 4fc88795-d35f-55cf-a684-cdc40e5e61d5
simple_u_mm = fit(MixedModel, @formula(log_radon ~ floor * log_uranium + zerocorr(1 + floor | county)), houses; REML=true)

# ╔═╡ 777d938d-259b-5a5a-86af-fa6f5cd1e075
compare_estimates(simple_u_mm, post_simple_u, ["g_a.1", "g_b.1", "g_a.2", "g_b.2"]; label="dhmc")

# ╔═╡ 4dbcf422-e9cd-51cd-a334-b9fc47dfb74b
md" ##### With a correlation (`radon.4a.bug`)."

# ╔═╡ 23a395ac-c2a5-571d-9c96-7658d866d928
begin
	corr_u = Corr(radon_county, radon_x, U_2, radon_y)
	fit_corr_u = dhmc_sample(corr_u, t_corr(2); delta=0.95, ad=:ReverseDiff)
	post_corr_u = posterior_df(θ -> coefficients(corr_u, θ), fit_corr_u)
	dhmc_summary(post_corr_u, [:g_a, :g_b, :sigma_a, :sigma_b, :rho, :sigma_y])
end

# ╔═╡ 7526263e-f228-5164-9ab2-f36aaf97b859
corr_u_mm = fit(MixedModel, @formula(log_radon ~ floor * log_uranium + (1 + floor | county)), houses; REML=true)

# ╔═╡ 108c72f3-96b8-513c-9d2f-dd9266d5dc79
compare_estimates(corr_u_mm, post_corr_u, ["g_a.1", "g_b.1", "g_a.2", "g_b.2"]; label="dhmc")

# ╔═╡ 9ca18024-e960-56e6-90a3-f81913bc7123
md" ##### Multiple varying coefficients with multiple group-level predictors, again with `winter` as a coefficient that doesn't vary."

# ╔═╡ 07a7d385-51ea-597b-85b2-0ad19e34eda2
begin
	multi = Multi(radon_county, X, X_0, U_2, radon_y)
	fit_multi = dhmc_sample(multi, t_multi(85, 2, 1, 2); delta=0.95, ad=:ReverseDiff)
	post_multi = multi_df(multi, fit_multi)
	dhmc_summary(post_multi, ["b_0", "G", "sigma_B", "rho_B.1.2", "sigma_y"])
end

# ╔═╡ 572e2482-89ba-572b-81b4-3b9e6def617c
multi_mm = fit(MixedModel, @formula(log_radon ~ floor * log_uranium + winter + (1 + floor | county)), houses; REML=true)

# ╔═╡ 1ce6fbfe-172d-5acc-9b32-a3853dfd3698
compare_estimates(multi_mm, post_multi, ["G.1.1", "G.2.1", "G.1.2", "b_0.1", "G.2.2"]; label="dhmc")

# ╔═╡ e3d174b3-16c6-54ad-884b-26a4c4150c74
md" ###### The county intercepts and slopes against uranium, with 50% intervals and the fitted group-level regressions."

# ╔═╡ 0d334263-5fce-5f25-a377-1128705b5418
let
	f = Figure(; size=(1000, 400))
	post = post_corr_u
	grid = range(extrema(counties.log_uranium)...; length=50)
	for (i, (v, title)) in enumerate((("a", "Intercepts"), ("b", "Slopes")))
		ax = Axis(f[1, i]; title, xlabel="county-level log uranium", ylabel=title)
		draws = [post[:, "$v.$j"] for j in 1:85]
		rangebars!(ax, counties.log_uranium, quantile.(draws, 0.25), quantile.(draws, 0.75); color=:gray)
		scatter!(ax, counties.log_uranium, median.(draws); color=:black, markersize=6)
		lines!(ax, grid, median(post[:, "g_$v.1"]) .+ median(post[:, "g_$v.2"]) .* grid; color=:darkred, linewidth=2)
	end
	f
end

# ╔═╡ caeb3273-eaac-50be-ac8f-f8acebf684ad
md"### 17.3 Non-nested models: flight simulator."

# ╔═╡ 0fc7dccf-f636-5ede-8140-460cb9badb52
md"The success rates of pilots in 40 combinations of 5 treatments and 8 airports. This is the example of section 13.5."

# ╔═╡ 9f9034bb-3e4c-5162-9ed5-aca9972a34a0
pilots = let
	df = dropmissing(CSV.read(arm_datadir("pilots", "pilots.csv"), DataFrame))
	df = combine(groupby(df, [:group, :scenario]), :recovered => mean => :y)
	df.treatment = [findfirst(==(g), unique(df.group)) for g in df.group]
	df.airport = [findfirst(==(s), unique(df.scenario)) for s in df.scenario]
	df
end

# ╔═╡ a9572838-a435-50c3-9de7-fe74e06ad376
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
	real<lower=0> sigma_gamma;
	real<lower=0> sigma_delta;
	real<lower=0> sigma_y;
	vector[J] eta_gamma;
	vector[K] eta_delta;
}
transformed parameters {
	vector[J] gamma = sigma_gamma * eta_gamma;   // treatment effects
	vector[K] delta = sigma_delta * eta_delta;   // airport effects
}
model {
	eta_gamma ~ std_normal();
	eta_delta ~ std_normal();
	sigma_gamma ~ normal(0, 1);
	sigma_delta ~ normal(0, 1);
	y ~ normal(mu + gamma[treatment] + delta[airport], sigma_y);
}";

# ╔═╡ 7627e257-4549-5965-ae2a-32be269650e4
begin
	struct Pilots
		treatment::Vector{Int}
		airport::Vector{Int}
		y::Vector{Float64}
	end

	# The treatment effects and the airport effects
	effects(::Pilots, θ) = (gamma=θ.sigma_gamma .* θ.eta_gamma, delta=θ.sigma_delta .* θ.eta_delta)

	function (m::Pilots)(θ)
		(; gamma, delta) = effects(m, θ)
		sum(logpdf.(Normal(), θ.eta_gamma)) + sum(logpdf.(Normal(), θ.eta_delta)) +
			logpdf(Normal(0, 1), θ.sigma_gamma) + logpdf(Normal(0, 1), θ.sigma_delta) +
			sum(logpdf.(Normal.(θ.mu .+ gamma[m.treatment] .+ delta[m.airport], θ.sigma_y), m.y))
	end
end

# ╔═╡ 13b7c200-dc45-52ea-8fba-2f281020ec9f
t_pilots = as((mu=asℝ, sigma_gamma=asℝ₊, sigma_delta=asℝ₊, sigma_y=asℝ₊, eta_gamma=as(Vector, 5), eta_delta=as(Vector, 8)))

# ╔═╡ d0baee5c-7075-50d8-8588-047110ea1a46
pilots_mm = fit(MixedModel, @formula(y ~ 1 + (1 | treatment) + (1 | airport)), pilots; REML=true, contrasts=Dict(:treatment => Grouping(), :airport => Grouping()))

# ╔═╡ 5e3140e8-a32d-5d96-b54f-bf40bf97e2cc
md"### 17.4 Multilevel logistic regression."

# ╔═╡ e86f8946-a350-5253-b2dd-5aa1faf9a7c7
md"Support for Bush in a poll before the 1988 election: 1 for Bush, 0 for Dukakis. The predictors are sex and race, with effects for age, education, their combination and the state. The state effects depend on the region and on `v_prev`, the Republican share of earlier presidential votes."

# ╔═╡ 510344a0-c271-5255-b464-18cc7ca99ae0
begin
	# 1 = northeast, 2 = north central, 3 = south, 4 = west, 5 = D.C. (the script's comment has 2 and 3 the other way around)
	region = [3,4,4,3,4,4,1,1,5,3,3,4,4,2,2,2,2,3,3,1,1,1,2,2,3,2,4,2,4,1,1,4,1,3,2,2,3,4,1,1,3,2,3,3,4,1,3,4,1,2,4]
	v_prev = CSV.read(arm_datadir("election88", "presvote.csv"), DataFrame).g76_84pr
	polls = CSV.read(arm_datadir("election88", "polls_subset.csv"), DataFrame)
	polls = dropmissing(polls[:, [:bush, :state, :edu, :age, :female, :black]], :bush)
	polls.region = region[polls.state]
	polls.v_prev = v_prev[polls.state]
	polls.age_edu = 4 .* (polls.age .- 1) .+ polls.edu
	first(polls, 5)
end

# ╔═╡ b2e2ee30-7aec-5c2a-88e9-5efd0d678dc3
md"The 178 respondents without an opinion are left out. Bugs keeps them as missing values to predict, which gives the same estimates."

# ╔═╡ e65d8088-5a05-5e6d-912c-0b8441d1ae6e
begin
	groups = Dict(k => Grouping() for k in (:age, :edu, :age_edu, :state, :region))
	election_mm = fit(MixedModel, @formula(bush ~ female * black + v_prev + (1 | age) + (1 | edu) + (1 | age_edu) + (1 | state) + (1 | region)),
		polls, Bernoulli(); contrasts=groups)
end

# ╔═╡ c24d58fd-0108-59a6-a44b-f2a1145d6396
md"In the model `v_prev` is centered, so `b_0` is the intercept for a state with an average `v_prev`."

# ╔═╡ dd3dee24-1967-51c4-a4b4-a1fe32cc9488
election_stan = "
data {
	int<lower=1> N;
	int<lower=1> n_age;
	int<lower=1> n_edu;
	int<lower=1> n_state;
	int<lower=1> n_region;
	array[N] int<lower=0, upper=1> y;
	vector[N] female;
	vector[N] black;
	array[N] int<lower=1, upper=n_age> age;
	array[N] int<lower=1, upper=n_edu> edu;
	array[N] int<lower=1, upper=n_state> state;
	array[n_state] int<lower=1, upper=n_region> region;
	vector[n_state] v_prev;
}
parameters {
	real b_0;
	real b_female;
	real b_black;
	real b_female_black;
	real b_v_prev;
	real<lower=0> sigma_age;
	real<lower=0> sigma_edu;
	real<lower=0> sigma_age_edu;
	real<lower=0> sigma_state;
	real<lower=0> sigma_region;
	vector[n_age] eta_age;
	vector[n_edu] eta_edu;
	matrix[n_age, n_edu] eta_age_edu;
	vector[n_state] eta_state;
	vector[n_region] eta_region;
}
transformed parameters {
	vector[n_age] b_age = sigma_age * eta_age;
	vector[n_edu] b_edu = sigma_edu * eta_edu;
	matrix[n_age, n_edu] b_age_edu = sigma_age_edu * eta_age_edu;
	vector[n_region] b_region = sigma_region * eta_region;
	vector[n_state] b_state = b_region[region] + b_v_prev * (v_prev - mean(v_prev)) + sigma_state * eta_state;
}
model {
	vector[N] Xbeta = b_0 + b_female * female + b_black * black + b_female_black * female .* black
		+ b_age[age] + b_edu[edu] + b_state[state];
	for (i in 1:N) Xbeta[i] += b_age_edu[age[i], edu[i]];

	eta_age ~ std_normal();
	eta_edu ~ std_normal();
	to_vector(eta_age_edu) ~ std_normal();
	eta_state ~ std_normal();
	eta_region ~ std_normal();
	sigma_age ~ normal(0, 1);
	sigma_edu ~ normal(0, 1);
	sigma_age_edu ~ normal(0, 1);
	sigma_state ~ normal(0, 1);
	sigma_region ~ normal(0, 1);
	y ~ bernoulli_logit(Xbeta);
}";

# ╔═╡ fdfa9709-0b77-5f8f-852a-d850bdc2555f
begin
	struct Election
		y::Vector{Int}
		female::Vector{Int}
		black::Vector{Int}
		age::Vector{Int}
		edu::Vector{Int}
		state::Vector{Int}
		region::Vector{Int}                      # of each state
		v_prev::Vector{Float64}                  # of each state
	end

	# The `transformed parameters` block: the effects of the groups
	function effects(m::Election, θ)
		b_region = θ.sigma_region .* θ.eta_region
		(b_age=θ.sigma_age .* θ.eta_age, b_edu=θ.sigma_edu .* θ.eta_edu, b_age_edu=θ.sigma_age_edu .* θ.eta_age_edu, b_region,
			b_state=b_region[m.region] .+ θ.b_v_prev .* (m.v_prev .- mean(m.v_prev)) .+ θ.sigma_state .* θ.eta_state)
	end

	function linear_predictor(m::Election, θ)
		(; b_age, b_edu, b_age_edu, b_state) = effects(m, θ)
		θ.b_0 .+ θ.b_female .* m.female .+ θ.b_black .* m.black .+ θ.b_female_black .* m.female .* m.black .+
			b_age[m.age] .+ b_edu[m.edu] .+ b_age_edu[CartesianIndex.(m.age, m.edu)] .+ b_state[m.state]
	end

	log_prior(::Election, θ) =
		sum(sum(logpdf.(Normal(), eta)) for eta in (θ.eta_age, θ.eta_edu, θ.eta_age_edu, θ.eta_state, θ.eta_region)) +
			sum(logpdf(Normal(0, 1), sigma) for sigma in (θ.sigma_age, θ.sigma_edu, θ.sigma_age_edu, θ.sigma_state, θ.sigma_region))

	(m::Election)(θ) = log_prior(m, θ) + sum(logpdf.(BernoulliLogit.(linear_predictor(m, θ)), m.y))
end

# ╔═╡ 11cb44fd-f191-5cfb-baff-33eec41c1ec6
begin
	pilots_model = Pilots(pilots.treatment, pilots.airport, pilots.y)
	fit_pilots = dhmc_sample(pilots_model, t_pilots; delta=0.99, ad=:ReverseDiff)
	post_pilots = posterior_df(θ -> effects(pilots_model, θ), fit_pilots)
	dhmc_summary(post_pilots, [:mu, :sigma_y, :sigma_gamma, :sigma_delta])
end

# ╔═╡ 1237ca21-dbf9-58b2-8212-a7dfb1f1c15f
compare_estimates(pilots_mm, post_pilots, [:mu]; label="dhmc")

# ╔═╡ 15af582f-1551-58f2-873e-04a53c82dec5
begin
	election_parameters = (b_0=asℝ, b_female=asℝ, b_black=asℝ, b_female_black=asℝ, b_v_prev=asℝ,
		sigma_age=asℝ₊, sigma_edu=asℝ₊, sigma_age_edu=asℝ₊, sigma_state=asℝ₊, sigma_region=asℝ₊,
		eta_age=as(Vector, 4), eta_edu=as(Vector, 4), eta_age_edu=as(Array, 4, 4), eta_state=as(Vector, 51), eta_region=as(Vector, 5))
	t_election = as(election_parameters)
end

# ╔═╡ 62d0c12e-029f-5072-a580-91699a3e704e
election = Election(polls.bush, polls.female, polls.black, polls.age, polls.edu, polls.state, region, v_prev);

# ╔═╡ 07ceb526-9dee-541f-b932-fe5735e6543e
begin
	fit_election = dhmc_sample(election, t_election; delta=0.99, ad=:ReverseDiff)
	post_election = posterior_df(θ -> effects(election, θ), fit_election)
	dhmc_summary(post_election, [:b_0, :b_female, :b_black, :b_female_black, :b_v_prev, :sigma_age, :sigma_edu, :sigma_age_edu, :sigma_state, :sigma_region])
end

# ╔═╡ 60bfb5bd-d143-5d4e-96e1-30234bd7ea77
begin
	election_coefs = ["b_female", "b_black", "b_v_prev", "b_female_black"]
	DataFrame(coefficient=election_coefs, mm_estimate=round.(coef(election_mm)[2:end]; digits=3), mm_se=round.(stderror(election_mm)[2:end]; digits=3),
		dhmc_mean=[round(mean(post_election[:, k]); digits=3) for k in election_coefs], dhmc_sd=[round(std(post_election[:, k]); digits=3) for k in election_coefs])
end

# ╔═╡ e2c95664-19f7-5449-b513-04fd68dbef99
md" ###### Left: the state effects, with 50% intervals, against the earlier vote. The colors are the regions. Right: the effects of age, education and region, with 50% and 95% intervals."

# ╔═╡ ba8db7b6-2dbb-561c-b189-037e206d0fc8
let
	f = Figure(; size=(1100, 450))
	ax = Axis(f[1, 1]; xlabel="Republican share of earlier votes", ylabel="state effect (logit scale)")
	names = ["northeast", "north central", "south", "west", "D.C."]
	draws = [post_election[:, "b_state.$j"] for j in 1:51]
	for r in 1:5
		k = findall(==(r), region)
		rangebars!(ax, v_prev[k], quantile.(draws[k], 0.25), quantile.(draws[k], 0.75); color=Makie.wong_colors()[r])
		scatter!(ax, v_prev[k], median.(draws[k]); color=Makie.wong_colors()[r], label=names[r])
	end
	axislegend(ax; position=:rb)
	labels = [["age $k" for k in ("18-29", "30-44", "45-64", "65+")]; ["no high school", "high school", "some college", "college graduate"]; names]
	effects = [post_election[:, "$v.$j"] for (v, n) in (("b_age", 4), ("b_edu", 4), ("b_region", 5)) for j in 1:n]
	ax = Axis(f[1, 2]; yticks=(1:13, labels), yreversed=true, xlabel="effect (logit scale)")
	vlines!(ax, 0; color=:gray)
	rangebars!(ax, 1:13, quantile.(effects, 0.025), quantile.(effects, 0.975); direction=:x, color=:black)
	rangebars!(ax, 1:13, quantile.(effects, 0.25), quantile.(effects, 0.75); direction=:x, color=:black, linewidth=4)
	scatter!(ax, median.(effects), 1:13; color=:darkred)
	f
end

# ╔═╡ 7c3ed1e7-ffce-555d-a37a-dee8e6bf2bcb
md"### 17.5 Multilevel Poisson regression."

# ╔═╡ fa0a5bf8-85cf-5098-84fb-640995aff3cf
md"The book models the number of police stops by ethnic group and precinct, with the number of earlier arrests as the exposure. These data are not available, so this simulates 3 ethnic groups in 75 precincts, with known parameters. `epsilon` is the overdispersion.

These counts are large, so the data determine each effect well. Then the direct form of the group effects samples much better than the one with standard normal `eta`."

# ╔═╡ e30a9166-0bbb-51c0-8cdb-5b6667b9f118
stops = let
	Random.seed!(17)
	df = DataFrame(eth=repeat(1:3; inner=75), precinct=repeat(1:75; outer=3))
	df.arrests = round.(Int, exp.(rand(Normal(5, 0.7), 225)))
	b_eth = [0.4, 0.1, -0.5]
	b_precinct = rand(Normal(0, 0.6), 75)
	df.log_rate = -0.5 .+ b_eth[df.eth] .+ b_precinct[df.precinct]
	df.stops = rand.(Poisson.(df.arrests .* exp.(df.log_rate .+ rand(Normal(0, 0.3), 225))))
	df
end

# ╔═╡ 002358ec-c3ff-5289-a7d4-84542d2d7310
stops_stan = "
data {
	int<lower=1> N;
	int<lower=1> n_eth;
	int<lower=1> n_precinct;
	array[N] int<lower=0> stops;
	vector[N] log_arrests;                   // the offset
	array[N] int<lower=1, upper=n_eth> eth;
	array[N] int<lower=1, upper=n_precinct> precinct;
}
parameters {
	real mu;
	real<lower=0> sigma_eth;
	real<lower=0> sigma_precinct;
	real<lower=0> sigma_epsilon;
	vector[n_eth] a_eth;                     // mu + b_eth
	vector[n_precinct] b_precinct;
	vector[N] log_rate;                      // the linear predictor with epsilon, without the offset
}
model {
	a_eth ~ normal(mu, sigma_eth);
	b_precinct ~ normal(0, sigma_precinct);
	log_rate ~ normal(a_eth[eth] + b_precinct[precinct], sigma_epsilon);
	sigma_eth ~ normal(0, 1);
	sigma_precinct ~ normal(0, 1);
	sigma_epsilon ~ normal(0, 1);
	stops ~ poisson_log(log_arrests + log_rate);
}
generated quantities {
	vector[n_eth] b_eth = a_eth - mu;
	real mu_adj = mu + mean(b_eth) + mean(b_precinct);
	vector[n_eth] b_eth_adj = b_eth - mean(b_eth);
	vector[n_precinct] b_precinct_adj = b_precinct - mean(b_precinct);
}";

# ╔═╡ 7b8a9803-ba12-5e82-86ae-beac1696437b
begin
	struct Stops
		stops::Vector{Int}
		log_arrests::Vector{Float64}             # the offset
		eth::Vector{Int}
		precinct::Vector{Int}
	end

	function (m::Stops)(θ)
		(; mu, sigma_eth, sigma_precinct, sigma_epsilon, a_eth, b_precinct, log_rate) = θ
		sum(logpdf.(Normal.(mu, sigma_eth), a_eth)) + sum(logpdf.(Normal.(0, sigma_precinct), b_precinct)) +
			sum(logpdf.(Normal.(a_eth[m.eth] .+ b_precinct[m.precinct], sigma_epsilon), log_rate)) +
			logpdf(Normal(0, 1), sigma_eth) + logpdf(Normal(0, 1), sigma_precinct) + logpdf(Normal(0, 1), sigma_epsilon) +
			sum(poisson_log_lpmf.(m.stops, m.log_arrests .+ log_rate))
	end
end

# ╔═╡ 7000a432-d131-5e59-88ae-2224a89ee716
t_stops = as((mu=asℝ, sigma_eth=asℝ₊, sigma_precinct=asℝ₊, sigma_epsilon=asℝ₊, a_eth=as(Vector, 3), b_precinct=as(Vector, 75),
	log_rate=as(Vector, 225)))

# ╔═╡ 030bd20e-3741-5075-9f48-94585cfe3e4f
begin
	fit_stops = dhmc_sample(Stops(stops.stops, log.(stops.arrests), stops.eth, stops.precinct), t_stops; delta=0.95, ad=:ReverseDiff)
	# The `generated quantities` block
	post_stops = posterior_df(fit_stops) do θ
		b_eth = θ.a_eth .- θ.mu
		(; b_eth, mu_adj=θ.mu + mean(b_eth) + mean(θ.b_precinct), b_eth_adj=b_eth .- mean(b_eth), b_precinct_adj=θ.b_precinct .- mean(θ.b_precinct))
	end
	dhmc_summary(post_stops, [:mu, :sigma_eth, :sigma_precinct, :sigma_epsilon, :mu_adj, :b_eth_adj])
end

# ╔═╡ 53d6ce6f-3137-5ef3-b40a-18a7891f37f5
md"With three ethnic groups, `mu` is uncertain, because it is the mean of all possible groups. `mu_adj` is the mean of these three, and the data determine it much better. The effects in `b_eth_adj` add up to 0. The estimates should be near the values used in the simulation: -0.5 for `mu_adj`, 0.4, 0.1 and -0.5 for `b_eth_adj`, 0.6 for `sigma_precinct` and 0.3 for `sigma_epsilon`."

# ╔═╡ 8a9e5908-22a8-5f44-a200-f12c211c1d0e
md" ###### The estimated log rates (posterior medians and 95% intervals) against those of the simulation."

# ╔═╡ 0454e415-89be-5185-9c71-708e751c316f
let
	post = post_stops
	f = Figure(; size=(600, 500))
	ax = Axis(f[1, 1]; xlabel="log rate in the simulation", ylabel="estimate")
	draws = [post.mu .+ post[:, "b_eth.$e"] .+ post[:, "b_precinct.$p"] for (e, p) in zip(stops.eth, stops.precinct)]
	rangebars!(ax, stops.log_rate, quantile.(draws, 0.025), quantile.(draws, 0.975); color=(:gray, 0.5))
	scatter!(ax, stops.log_rate, median.(draws); color=stops.eth, colormap=[:black, :darkblue, :darkred], markersize=6)
	ablines!(ax, 0, 1; color=:black, linestyle=:dash)
	f
end

# ╔═╡ ff81b788-d316-582e-ac6f-ae5179f76ec3
md"### 17.6 Multilevel ordered categorical regression."

# ╔═╡ 51efcb19-a07c-54d7-87c6-9cee7c0afa4a
md"The storable votes data are not available either. This simulates 20 players who each cast 1, 2 or 3 votes in 30 rounds, depending on the value `x` of the outcome, between 1 and 100. A player has two cutpoints, `C[j, 1]` and `C[j, 2]`, and a scale `s[j]`: the larger `s[j]`, the less strictly the player keeps to the cutpoints. The logit of the probability of more than `k` votes is `(x - C[j, k]) / s[j]`."

# ╔═╡ 46b0a450-ea75-5c2b-9581-3881c7e17855
begin
	Random.seed!(176)
	players = DataFrame(player=1:20, c_1=rand(Normal(30, 10), 20), s=exp.(rand(Normal(1.8, 0.4), 20)))
	players.c_2 = players.c_1 .+ rand(Uniform(15, 50), 20)
	votes = DataFrame(player=repeat(1:20; inner=30), x=rand(1:100, 600))
	votes.y = map(votes.player, votes.x) do j, x
		z = x + players.s[j] * rand(Logistic())
		1 + (z > players.c_1[j]) + (z > players.c_2[j])
	end
	combine(groupby(votes, :y; sort=true), nrow => :n, :x => mean => :mean_x)
end

# ╔═╡ 24ad00d5-7a4f-5594-848c-c7806bb8d1f1
votes_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of players
	array[N] int<lower=1, upper=J> player;
	vector[N] x;
	array[N] int<lower=1, upper=3> y;
}
parameters {
	array[J] ordered[2] C;                   // cutpoints of the players
	vector<lower=1, upper=100>[J] s;
	vector[2] mu_c;
	vector<lower=0>[2] sigma_c;
	real mu_log_s;
	real<lower=0> sigma_log_s;
}
model {
	for (k in 1:2) C[, k] ~ normal(mu_c[k], sigma_c[k]);
	s ~ lognormal(mu_log_s, sigma_log_s);
	mu_c ~ normal(50, 50);
	sigma_c ~ normal(0, 50);
	mu_log_s ~ normal(0, 5);
	sigma_log_s ~ normal(0, 1);
	for (i in 1:N) y[i] ~ ordered_logistic(x[i] / s[player[i]], C[player[i]] / s[player[i]]);
}";

# ╔═╡ 2ccf2efd-88a2-55e0-8c81-c8cca3f07c67
begin
	struct Votes
		player::Vector{Int}
		x::Vector{Float64}
		y::Vector{Int}
	end

	# The two cutpoints of each player. The second is the first plus a positive difference,
	# which is how Stan makes an `ordered` vector
	cutpoints(θ) = [θ.C_1 θ.C_1 .+ θ.C_difference]

	function (m::Votes)(θ)
		(; s, mu_c, sigma_c, mu_log_s, sigma_log_s) = θ
		C = cutpoints(θ)
		sum(sum(logpdf.(Normal.(mu_c[k], sigma_c[k]), C[:, k])) for k in 1:2) +
			sum(logpdf.(LogNormal.(mu_log_s, sigma_log_s), s)) +
			sum(logpdf.(Normal(50, 50), mu_c)) + sum(logpdf.(Normal(0, 50), sigma_c)) +
			logpdf(Normal(0, 5), mu_log_s) + logpdf(Normal(0, 1), sigma_log_s) +
			sum(eachindex(m.y)) do i
				j = m.player[i]
				ordered_logistic_lpmf(m.y[i], m.x[i] / s[j], (C[j, 1] / s[j], C[j, 2] / s[j]))
			end
	end
end

# ╔═╡ 1cff224a-888d-5d8d-9411-439b28944676
t_votes = as((C_1=as(Vector, 20), C_difference=as(Vector, asℝ₊, 20), s=as(Vector, as_interval(1, 100), 20),
	mu_c=as(Vector, 2), sigma_c=as(Vector, asℝ₊, 2), mu_log_s=asℝ, sigma_log_s=asℝ₊))

# ╔═╡ 183126b5-70cd-580f-962e-1404f7edd552
begin
	fit_votes = dhmc_sample(Votes(votes.player, votes.x, votes.y), t_votes; delta=0.95, ad=:ReverseDiff,
		init=(C_1=fill(30.0, 20), C_difference=fill(35.0, 20), s=fill(6.0, 20), mu_c=[30.0, 65.0], sigma_c=[10.0, 10.0], mu_log_s=1.8, sigma_log_s=0.5))
	post_votes = posterior_df(θ -> (; C=cutpoints(θ)), fit_votes)
	dhmc_summary(post_votes, [:mu_c, :sigma_c, :mu_log_s, :sigma_log_s])
end

# ╔═╡ 68605419-fd0f-5d7c-8e68-df1ac80ddc00
md" ###### The estimates for the 20 players (medians and 95% intervals) against the values used in the simulation."

# ╔═╡ 7a7c24a9-fecf-55d3-a227-48b17e283179
let
	post = post_votes
	f = Figure(; size=(1000, 420))
	ax = Axis(f[1, 1]; title="Cutpoints", xlabel="simulation", ylabel="estimate")
	for (k, truth, color) in ((1, players.c_1, :darkblue), (2, players.c_2, :darkred))
		draws = [post[:, "C.$j.$k"] for j in 1:20]
		rangebars!(ax, truth, quantile.(draws, 0.025), quantile.(draws, 0.975); color=(color, 0.5))
		scatter!(ax, truth, median.(draws); color, label="C[j, $k]")
	end
	ablines!(ax, 0, 1; color=:black, linestyle=:dash)
	axislegend(ax; position=:lt)
	ax = Axis(f[1, 2]; title="Scale s", xlabel="simulation", ylabel="estimate")
	draws = [post[:, "s.$j"] for j in 1:20]
	rangebars!(ax, players.s, quantile.(draws, 0.025), quantile.(draws, 0.975); color=:gray)
	scatter!(ax, players.s, median.(draws); color=:black)
	ablines!(ax, 0, 1; color=:black, linestyle=:dash)
	f
end

# ╔═╡ e6699410-dd34-59e9-8f37-743985c7c211
md"### 17.7 Latent-data parametrization of generalized linear models."

# ╔═╡ 435aa1f2-76ba-5f7d-a1e2-4f25affef9f9
md"In the latent-data form of the logistic regression, each respondent has a continuous `z` with a logistic distribution around the linear predictor, and supports Bush if `z` is above 0. In Stan, the `z` of respondents with `y = 1` and `y = 0` are two vectors, one bounded below and one bounded above by 0. Here `z_abs` is the distance of `z` to 0, and the sign follows from `y`. That replaces `z.lo` and `z.hi` of the Bugs model.\n\nThe Bugs code also keeps the line `y[i] ~ dbin(p.bound[i], 1)`. The bounds on `z` already carry all information in `y`, so that line would count the data twice, and the models here leave it out.

Each of the two models in this section takes a few minutes, because of the 2015 extra parameters."

# ╔═╡ c4489cc2-b0c0-5447-b37f-577eee935c65
latent_stan = "
data {
	int<lower=1> N;
	int<lower=1> n_age;
	int<lower=1> n_edu;
	int<lower=1> n_state;
	int<lower=1> n_region;
	array[N] int<lower=0, upper=1> y;
	vector[N] female;
	vector[N] black;
	array[N] int<lower=1, upper=n_age> age;
	array[N] int<lower=1, upper=n_edu> edu;
	array[N] int<lower=1, upper=n_state> state;
	array[n_state] int<lower=1, upper=n_region> region;
	vector[n_state] v_prev;
}
transformed data {
	int N_1 = sum(y);
	array[N_1] int i_1;                      // the respondents with y = 1
	array[N - N_1] int i_0;                  // the respondents with y = 0
	{
		int k_1 = 0;
		int k_0 = 0;
		for (i in 1:N) {
			if (y[i] == 1) { k_1 += 1; i_1[k_1] = i; }
			else { k_0 += 1; i_0[k_0] = i; }
		}
	}
}
parameters {
	real b_0;
	real b_female;
	real b_black;
	real b_female_black;
	real b_v_prev;
	real<lower=0> sigma_age;
	real<lower=0> sigma_edu;
	real<lower=0> sigma_age_edu;
	real<lower=0> sigma_state;
	real<lower=0> sigma_region;
	vector[n_age] eta_age;
	vector[n_edu] eta_edu;
	matrix[n_age, n_edu] eta_age_edu;
	vector[n_state] eta_state;
	vector[n_region] eta_region;
	vector<lower=0>[N_1] z_1;                // latent data
	vector<upper=0>[N - N_1] z_0;
}
transformed parameters {
	vector[n_age] b_age = sigma_age * eta_age;
	vector[n_edu] b_edu = sigma_edu * eta_edu;
	matrix[n_age, n_edu] b_age_edu = sigma_age_edu * eta_age_edu;
	vector[n_region] b_region = sigma_region * eta_region;
	vector[n_state] b_state = b_region[region] + b_v_prev * (v_prev - mean(v_prev)) + sigma_state * eta_state;
}
model {
	vector[N] Xbeta = b_0 + b_female * female + b_black * black + b_female_black * female .* black
		+ b_age[age] + b_edu[edu] + b_state[state];
	for (i in 1:N) Xbeta[i] += b_age_edu[age[i], edu[i]];

	eta_age ~ std_normal();
	eta_edu ~ std_normal();
	to_vector(eta_age_edu) ~ std_normal();
	eta_state ~ std_normal();
	eta_region ~ std_normal();
	sigma_age ~ normal(0, 1);
	sigma_edu ~ normal(0, 1);
	sigma_age_edu ~ normal(0, 1);
	sigma_state ~ normal(0, 1);
	sigma_region ~ normal(0, 1);
	z_1 ~ logistic(Xbeta[i_1], 1);
	z_0 ~ logistic(Xbeta[i_0], 1);
}";

# ╔═╡ 1b4b7a19-6cae-5735-aaf8-f4d443591ce4
begin
	struct Latent
		election::Election
		sign::Vector{Int}                        # 1 for y = 1, -1 for y = 0
	end
	Latent(m::Election) = Latent(m, 2 .* m.y .- 1)

	function (m::Latent)(θ)
		z = m.sign .* θ.z_abs
		log_prior(m.election, θ) + sum(logpdf.(Logistic.(linear_predictor(m.election, θ), 1), z))
	end
end

# ╔═╡ 8ee090e3-aac6-5fc8-8b20-e1cd304ecc8d
t_latent = as((; election_parameters..., z_abs=as(Vector, asℝ₊, nrow(polls))))

# ╔═╡ 80e8190a-39df-5f68-89e0-5152de8242b3
begin
	fit_latent = dhmc_sample(Latent(election), t_latent; delta=0.98, ad=:ReverseDiff)
	dhmc_summary(fit_latent, [:b_0, :b_female, :b_black, :b_female_black, :b_v_prev, :sigma_age, :sigma_edu, :sigma_age_edu, :sigma_state, :sigma_region])
end

# ╔═╡ 613e4ea7-8d1d-52d3-b6b8-2106c9081598
md" ##### Robit regression: `z` has a t distribution instead, scaled to a standard deviation of 1. The Bugs model estimates the degrees of freedom `df`, with a uniform prior between 0 and 0.5 for `1 / df`. In Stan that samples very slowly, because the latent data and `df` depend strongly on each other. A slow test run without the latent data, with the cumulative t distribution in place of `z`, showed that these data say little about `df`: values from about 4 to more than 100 fit them. Here `df` is data, and set to 4."

# ╔═╡ 64a700ab-2c55-5b1b-9294-7ae22d3fdcbc
robit_stan = "
data {
	int<lower=1> N;
	int<lower=1> n_age;
	int<lower=1> n_edu;
	int<lower=1> n_state;
	int<lower=1> n_region;
	array[N] int<lower=0, upper=1> y;
	real<lower=2> df;
	vector[N] female;
	vector[N] black;
	array[N] int<lower=1, upper=n_age> age;
	array[N] int<lower=1, upper=n_edu> edu;
	array[N] int<lower=1, upper=n_state> state;
	array[n_state] int<lower=1, upper=n_region> region;
	vector[n_state] v_prev;
}
transformed data {
	int N_1 = sum(y);
	array[N_1] int i_1;                      // the respondents with y = 1
	array[N - N_1] int i_0;                  // the respondents with y = 0
	{
		int k_1 = 0;
		int k_0 = 0;
		for (i in 1:N) {
			if (y[i] == 1) { k_1 += 1; i_1[k_1] = i; }
			else { k_0 += 1; i_0[k_0] = i; }
		}
	}
}
parameters {
	real b_0;
	real b_female;
	real b_black;
	real b_female_black;
	real b_v_prev;
	real<lower=0> sigma_age;
	real<lower=0> sigma_edu;
	real<lower=0> sigma_age_edu;
	real<lower=0> sigma_state;
	real<lower=0> sigma_region;
	vector[n_age] eta_age;
	vector[n_edu] eta_edu;
	matrix[n_age, n_edu] eta_age_edu;
	vector[n_state] eta_state;
	vector[n_region] eta_region;
	vector<lower=0>[N_1] z_1;                // latent data
	vector<upper=0>[N - N_1] z_0;
}
transformed parameters {
	vector[n_age] b_age = sigma_age * eta_age;
	vector[n_edu] b_edu = sigma_edu * eta_edu;
	matrix[n_age, n_edu] b_age_edu = sigma_age_edu * eta_age_edu;
	vector[n_region] b_region = sigma_region * eta_region;
	vector[n_state] b_state = b_region[region] + b_v_prev * (v_prev - mean(v_prev)) + sigma_state * eta_state;
}
model {
	vector[N] Xbeta = b_0 + b_female * female + b_black * black + b_female_black * female .* black
		+ b_age[age] + b_edu[edu] + b_state[state];
	for (i in 1:N) Xbeta[i] += b_age_edu[age[i], edu[i]];

	eta_age ~ std_normal();
	eta_edu ~ std_normal();
	to_vector(eta_age_edu) ~ std_normal();
	eta_state ~ std_normal();
	eta_region ~ std_normal();
	sigma_age ~ normal(0, 1);
	sigma_edu ~ normal(0, 1);
	sigma_age_edu ~ normal(0, 1);
	sigma_state ~ normal(0, 1);
	sigma_region ~ normal(0, 1);
	z_1 ~ student_t(df, Xbeta[i_1], sqrt((df - 2) / df));
	z_0 ~ student_t(df, Xbeta[i_0], sqrt((df - 2) / df));
}";

# ╔═╡ ad6ec7a7-5dc3-52a4-a138-b025dab662ba
begin
	struct Robit
		election::Election
		sign::Vector{Int}
		df::Float64
	end
	Robit(m::Election, df) = Robit(m, 2 .* m.y .- 1, df)

	function (m::Robit)(θ)
		z = m.sign .* θ.z_abs
		scale = sqrt((m.df - 2) / m.df)
		error = (z .- linear_predictor(m.election, θ)) ./ scale
		# The t distribution. The normalizing constant is left out: `df` and `scale` are data
		log_prior(m.election, θ) - (m.df + 1) / 2 * sum(log1p.(error .^ 2 ./ m.df))
	end
end

# ╔═╡ dcad4f83-4363-5d2f-b285-0fbf85438a58
begin
	fit_robit = dhmc_sample(Robit(election, 4), t_latent; delta=0.98, ad=:ReverseDiff)
	dhmc_summary(fit_robit, [:b_0, :b_female, :b_black, :b_female_black, :b_v_prev, :sigma_age, :sigma_edu, :sigma_age_edu, :sigma_state, :sigma_region])
end

# ╔═╡ 63da1cf0-c09c-5357-a274-dbd8be40daad
md" ###### The coefficients in the three models (medians, 50% and 95% intervals). The robit coefficients are multiplied by 1.8, the approximate ratio of the scales, `pi / sqrt(3)`."

# ╔═╡ ca8a4cb0-a5d9-55a9-8dca-5a3a536f1682
let
	f = Figure(; size=(900, 420))
	ax = Axis(f[1, 1]; yticks=(1:4, election_coefs), yreversed=true, xlabel="coefficient (logit scale)")
	vlines!(ax, 0; color=:gray)
	for (i, (label, fit, scale, color)) in enumerate((("logistic (17.4)", fit_election, 1, :black), ("logistic, latent data", fit_latent, 1, :darkblue),
			("robit, 4 degrees of freedom", fit_robit, pi / sqrt(3), :darkred)))
		post = posterior_df(fit)
		draws = [scale .* post[:, k] for k in election_coefs]
		y = (1:4) .+ 0.2 * (i - 2)
		rangebars!(ax, y, quantile.(draws, 0.025), quantile.(draws, 0.975); direction=:x, color)
		rangebars!(ax, y, quantile.(draws, 0.25), quantile.(draws, 0.75); direction=:x, color, linewidth=4)
		scatter!(ax, median.(draws), y; color, label)
	end
	Legend(f[1, 2], ax)
	f
end



# ╔═╡ 3996507a-b4c3-5541-a524-e8c42a38685c
md" ### Comparison with Stan."

# ╔═╡ 8dd789cb-b16a-54cf-b473-d1909b97c644
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ 219aedc6-fd9e-5219-bc3a-13e7384cf937
stan_results = if compare_stan
	J_L(U) = (J=85, L=size(U, 2), U)
	radon_data = (N=nrow(houses), county=houses.county, group=houses.county, x=houses.floor, y=houses.log_radon, X, X_0, K=2, K_0=1)
	election_data = (N=nrow(polls), n_age=4, n_edu=4, n_state=51, n_region=5, y=polls.bush, female=polls.female, black=polls.black,
		age=polls.age, edu=polls.edu, state=polls.state, region, v_prev, df=4)
	stops_data = (N=nrow(stops), n_eth=3, n_precinct=75, stops=stops.stops, log_arrests=log.(stops.arrests), eth=stops.eth, precinct=stops.precinct)
	votes_init = (C=[[30.0, 65.0] for _ in 1:20], s=fill(6.0, 20), mu_c=[30.0, 65.0], sigma_c=[10.0, 10.0], mu_log_s=1.8, sigma_log_s=0.5)
	simple_params = [:g_a, :g_b, :sigma_a, :sigma_b, :sigma_y, :a, :b]
	multi_params = [:b_0, :G, :sigma_B, Symbol("rho_B.1.2"), :sigma_y, :B]
	coefs = [:b_0, :b_female, :b_black, :b_female_black, :b_v_prev, :sigma_age, :sigma_edu, :sigma_age_edu, :sigma_state, :sigma_region]
	compare(name, prog, data, post, params, delta; kwargs...) = compare_with_stan(name, prog, data, post; params, method=Sample(; delta), kwargs...)
	r_simple = compare("no correlation", simple_stan, merge(radon_data, J_L(U_1)), post_simple, simple_params, 0.95)
	r_corr = compare("correlation", corr_stan, merge(radon_data, J_L(U_1)), post_corr, [simple_params; :rho], 0.95)
	r_winter = compare("winter", multi_stan, merge(radon_data, J_L(U_1)), post_winter, multi_params, 0.95)
	[
		r_simple, r_corr,
		compare("inverse-Wishart", wishart_stan, merge(radon_data, J_L(U_1)), post_wishart, [:mu, :sigma_y, :B, Symbol("rho_B.1.2"), :sigma_B], 0.99),
		r_winter,
		compare("no correlation, uranium", r_simple.model, merge(radon_data, J_L(U_2)), post_simple_u, simple_params, 0.95),
		compare("correlation, uranium", r_corr.model, merge(radon_data, J_L(U_2)), post_corr_u, [simple_params; :rho], 0.95),
		compare("winter, uranium", r_winter.model, merge(radon_data, J_L(U_2)), post_multi, multi_params, 0.95),
		compare("pilots", pilots_stan, (N=nrow(pilots), J=5, K=8, treatment=pilots.treatment, airport=pilots.airport, y=pilots.y), post_pilots,
			[:mu, :sigma_y, :sigma_gamma, :sigma_delta, :gamma, :delta], 0.99),
		compare("election", election_stan, election_data, post_election, [coefs; :b_age; :b_edu; :b_age_edu; :b_region; :b_state], 0.99),
		compare("police stops", stops_stan, stops_data, post_stops,
			[:mu, :sigma_eth, :sigma_precinct, :sigma_epsilon, :mu_adj, :b_eth_adj, :b_precinct_adj, :log_rate], 0.95),
		compare("storable votes", votes_stan, (N=nrow(votes), J=20, player=votes.player, x=votes.x, y=votes.y), post_votes,
			[:mu_c, :sigma_c, :mu_log_s, :sigma_log_s, :C, :s], 0.95; init=votes_init),
		compare("latent data", latent_stan, election_data, posterior_df(fit_latent), coefs, 0.98),
		compare("robit", robit_stan, election_data, posterior_df(fit_robit), coefs, 0.98),
	]
end;

# ╔═╡ 45cb7b2d-1eb8-599c-878d-20cc9ae3bfed
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ 5aef0f3e-723b-54a3-8988-836258ea3270
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ 45e683e8-737c-5d88-bf9e-32fe7f2348b9
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─2d487342-b546-5962-8e03-4a79c146b215
# ╟─0c83e7f8-c1e8-5ddd-b0d4-1721d16eb9d9
# ╠═2b5c21fa-fd6f-5918-b4c5-3f36b4dcaab7
# ╟─4fd969df-0ab7-5636-8fc3-6d30d5a6efcb
# ╠═a64428af-f919-5a83-b0b5-0f500038ba16
# ╠═4c0d8734-f9af-5903-af5a-3da87ee78236
# ╠═d2e0fbca-c326-54c3-ad7e-4085f40aafa5
# ╟─406a2069-fb72-53a0-80e7-e84e98ac5dbb
# ╠═6b943ae2-cac0-53ed-9c5b-0525059b8c12
# ╠═61f6778a-ef92-52fa-8ed3-f770f223bc9a
# ╟─e9ce3cc7-c7f0-5cf6-a792-55cb279422c6
# ╟─ecc28968-fa85-53d3-886e-b2a3800307c3
# ╟─a5b47eb7-2d59-5a94-8a43-f15bb7968d61
# ╠═436f4954-d0e5-5321-92d1-dd3d17a9915f
# ╠═b95ae8b8-cf67-5e9e-8c30-0ec940e88887
# ╠═9718307f-824b-5956-8f00-4d307db68a09
# ╟─91c96862-f7a2-540a-8fb9-6e732d6c444a
# ╠═a602842a-f969-5933-beef-8aa32f1c871c
# ╠═6d32c2a6-4f44-53f0-a58e-71442f425b46
# ╠═705860bb-28df-5e36-a6e1-3fc7d91836a4
# ╠═8c914b8c-64b3-50fd-b490-7a91e4b5b986
# ╠═3b94f4b9-b46c-5f4d-a05e-b20c13798086
# ╟─e43bb942-0e2e-52ec-b343-68eff361df8c
# ╠═620848fa-c2db-514e-bc0c-8ea58529b221
# ╠═f6583dda-0876-5370-968e-7f15683b9158
# ╟─897f4e02-a1d0-55df-a1b4-704e430b58df
# ╠═0611775a-5f6c-59ab-bf99-5a2832fa0e0f
# ╠═d6cef9b1-e399-598b-93d0-8d17139d26d8
# ╠═c942d103-347c-5af7-8f05-574fb4fce5a5
# ╠═8d2d2d73-6358-5d59-ab0f-d76d81e0a335
# ╠═1b68d655-bf72-56ff-b71e-d6baa64c3a6f
# ╠═fd56af9e-5976-5e52-a453-82f555b8367c
# ╟─15bdbcc2-0d5e-5159-a3e6-321eca603da2
# ╠═769d4ed1-b1aa-56e4-8817-b380bb99edda
# ╠═82d0ecc3-d8f6-532f-bbdd-3188bd474ca3
# ╠═6095fa77-a5d7-56af-bd50-63f24746825b
# ╠═addd0042-974e-5a50-926c-72acba830a22
# ╠═daa460d2-0b47-5091-8374-c03c3f0a91f8
# ╠═094a2475-95e9-5b82-b63a-f3be3921f47a
# ╟─fcb6f81c-449c-52a9-b43b-08269b4e4a7b
# ╠═a05ef7f7-6a6e-57b4-bdd6-57421dab8388
# ╟─72ec36d7-6752-5fd6-bdb2-cbe3bdf7f175
# ╠═16d0be09-21d6-5ab8-a9e8-7be31a7b27ff
# ╠═b10bcdab-737d-5320-8a74-e36538250dd4
# ╠═62c5132e-a718-5f32-9841-0729eb37ab92
# ╠═e1dcfcf6-add3-5dbc-ad70-e44417995507
# ╟─6f4be487-06bd-562e-aaac-f5d2c6c8a701
# ╠═787af37d-969e-5de3-a348-e1c659d7d2d0
# ╠═8364700f-a77c-53b7-abac-c4d9f97b4cf4
# ╠═3bd2ef83-8341-549f-9e26-30f2dfeed39f
# ╠═2f164603-2d98-5d2f-9678-cb8b3cbce54b
# ╠═027c12f5-6519-51fd-93ea-0da4a0b8ffe5
# ╟─4881ef31-129c-5a87-8c44-e1a6068a4fab
# ╟─db9837a6-455e-5a38-8c4d-0a69ab2a3a80
# ╠═877a8363-551c-5898-ab3c-f9f45f2aa1cd
# ╟─4e39e069-6df5-5024-85e6-ad30268c85dc
# ╠═800aa66c-c0eb-57e6-b923-fadaddb374ac
# ╠═4fc88795-d35f-55cf-a684-cdc40e5e61d5
# ╠═777d938d-259b-5a5a-86af-fa6f5cd1e075
# ╟─4dbcf422-e9cd-51cd-a334-b9fc47dfb74b
# ╠═23a395ac-c2a5-571d-9c96-7658d866d928
# ╠═7526263e-f228-5164-9ab2-f36aaf97b859
# ╠═108c72f3-96b8-513c-9d2f-dd9266d5dc79
# ╟─9ca18024-e960-56e6-90a3-f81913bc7123
# ╠═07a7d385-51ea-597b-85b2-0ad19e34eda2
# ╠═572e2482-89ba-572b-81b4-3b9e6def617c
# ╠═1ce6fbfe-172d-5acc-9b32-a3853dfd3698
# ╟─e3d174b3-16c6-54ad-884b-26a4c4150c74
# ╠═0d334263-5fce-5f25-a377-1128705b5418
# ╟─caeb3273-eaac-50be-ac8f-f8acebf684ad
# ╟─0fc7dccf-f636-5ede-8140-460cb9badb52
# ╠═9f9034bb-3e4c-5162-9ed5-aca9972a34a0
# ╠═a9572838-a435-50c3-9de7-fe74e06ad376
# ╠═7627e257-4549-5965-ae2a-32be269650e4
# ╠═13b7c200-dc45-52ea-8fba-2f281020ec9f
# ╠═11cb44fd-f191-5cfb-baff-33eec41c1ec6
# ╠═d0baee5c-7075-50d8-8588-047110ea1a46
# ╠═1237ca21-dbf9-58b2-8212-a7dfb1f1c15f
# ╟─5e3140e8-a32d-5d96-b54f-bf40bf97e2cc
# ╟─e86f8946-a350-5253-b2dd-5aa1faf9a7c7
# ╠═510344a0-c271-5255-b464-18cc7ca99ae0
# ╟─b2e2ee30-7aec-5c2a-88e9-5efd0d678dc3
# ╠═e65d8088-5a05-5e6d-912c-0b8441d1ae6e
# ╟─c24d58fd-0108-59a6-a44b-f2a1145d6396
# ╠═dd3dee24-1967-51c4-a4b4-a1fe32cc9488
# ╠═fdfa9709-0b77-5f8f-852a-d850bdc2555f
# ╠═15af582f-1551-58f2-873e-04a53c82dec5
# ╠═62d0c12e-029f-5072-a580-91699a3e704e
# ╠═07ceb526-9dee-541f-b932-fe5735e6543e
# ╠═60bfb5bd-d143-5d4e-96e1-30234bd7ea77
# ╟─e2c95664-19f7-5449-b513-04fd68dbef99
# ╠═ba8db7b6-2dbb-561c-b189-037e206d0fc8
# ╟─7c3ed1e7-ffce-555d-a37a-dee8e6bf2bcb
# ╟─fa0a5bf8-85cf-5098-84fb-640995aff3cf
# ╠═e30a9166-0bbb-51c0-8cdb-5b6667b9f118
# ╠═002358ec-c3ff-5289-a7d4-84542d2d7310
# ╠═7b8a9803-ba12-5e82-86ae-beac1696437b
# ╠═7000a432-d131-5e59-88ae-2224a89ee716
# ╠═030bd20e-3741-5075-9f48-94585cfe3e4f
# ╟─53d6ce6f-3137-5ef3-b40a-18a7891f37f5
# ╟─8a9e5908-22a8-5f44-a200-f12c211c1d0e
# ╠═0454e415-89be-5185-9c71-708e751c316f
# ╟─ff81b788-d316-582e-ac6f-ae5179f76ec3
# ╟─51efcb19-a07c-54d7-87c6-9cee7c0afa4a
# ╠═46b0a450-ea75-5c2b-9581-3881c7e17855
# ╠═24ad00d5-7a4f-5594-848c-c7806bb8d1f1
# ╠═2ccf2efd-88a2-55e0-8c81-c8cca3f07c67
# ╠═1cff224a-888d-5d8d-9411-439b28944676
# ╠═183126b5-70cd-580f-962e-1404f7edd552
# ╟─68605419-fd0f-5d7c-8e68-df1ac80ddc00
# ╠═7a7c24a9-fecf-55d3-a227-48b17e283179
# ╟─e6699410-dd34-59e9-8f37-743985c7c211
# ╟─435aa1f2-76ba-5f7d-a1e2-4f25affef9f9
# ╠═c4489cc2-b0c0-5447-b37f-577eee935c65
# ╠═1b4b7a19-6cae-5735-aaf8-f4d443591ce4
# ╠═8ee090e3-aac6-5fc8-8b20-e1cd304ecc8d
# ╠═80e8190a-39df-5f68-89e0-5152de8242b3
# ╟─613e4ea7-8d1d-52d3-b6b8-2106c9081598
# ╠═64a700ab-2c55-5b1b-9294-7ae22d3fdcbc
# ╠═ad6ec7a7-5dc3-52a4-a138-b025dab662ba
# ╠═dcad4f83-4363-5d2f-b285-0fbf85438a58
# ╟─63da1cf0-c09c-5357-a274-dbd8be40daad
# ╠═ca8a4cb0-a5d9-55a9-8dca-5a3a536f1682
# ╟─3996507a-b4c3-5541-a524-e8c42a38685c
# ╟─8dd789cb-b16a-54cf-b473-d1909b97c644
# ╠═219aedc6-fd9e-5219-bc3a-13e7384cf937
# ╠═45cb7b2d-1eb8-599c-878d-20cc9ae3bfed
# ╟─5aef0f3e-723b-54a3-8988-836258ea3270
# ╠═45e683e8-737c-5d88-bf9e-32fe7f2348b9
