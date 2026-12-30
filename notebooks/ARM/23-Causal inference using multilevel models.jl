### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ fa6b6dd2-c75e-51fc-9fd3-5f9f85101694
using Pkg

# ╔═╡ d89baa79-4d65-5b76-8eac-d3c17fc7d7dd
Pkg.activate(expanduser("~/.julia/dev/ARMDHMCPluto"))

# ╔═╡ c87fa6c4-dfb2-5161-9a16-09a5539e7dec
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

# ╔═╡ 92f8f82d-e168-554e-ad49-8329747b4934
md"## 23-Causal inference using multilevel models."

# ╔═╡ 86eaf300-4758-5726-ae3c-7a1d0f9f3650
md" ###### Widen the cells."

# ╔═╡ 7108bfb5-8017-5e2f-82bd-b45b971028dd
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

# ╔═╡ 6703a31e-3f66-5592-ad00-795541f0a68b
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ 6e6bb74d-9688-55e2-ae06-e8b23a14c59b
md"""
This is the DynamicHMC version of the chapter 23 notebook in ARMCmdStanPluto.jl. Below each Stan program is its translation: a struct with the data, a method that returns the log density, and a transformation with the constraints of the parameters.

The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation.
"""

# ╔═╡ dd59c068-3367-55f4-aa0c-2198b3cbea51
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ 6b9a3955-8671-570d-a956-48ff6a6b0a18
if compare_stan
	using CmdStan
end

# ╔═╡ 1c519bed-78a6-5f52-8576-fe2da34df09a
md"""
This notebook follows the scripts of sections 23.1, 23.3 and 23.4.
"""

# ╔═╡ ec120017-78c4-5e33-aa9f-7265b9a177bc
md"### 23.1 Multilevel aspects of data collection."

# ╔═╡ cd48e9ad-bdbe-5418-847e-09b2aa1e119e
md"The electric company experiment of section 9.3. In each pair of classes, one class was picked at random to watch the television show. The outcome is a reading test."

# ╔═╡ 42a90e8e-7b18-570e-b275-4bf9cbbe8a13
electric = let
	df = CSV.read(arm_datadir("electric", "electric.csv"), DataFrame)
	n = nrow(df)
	DataFrame(; post_test=[df.treated_posttest; df.control_posttest], pre_test=[df.treated_pretest; df.control_pretest],
		grade=[df.grade; df.grade], treatment=repeat([1, 0]; inner=n), pair=[1:n; 1:n])
end;

# ╔═╡ 0d723e76-4b86-5443-9d6c-e34493844518
md" ##### All 4 grades at once, without the pre-test. Each grade has its own treatment effect and standard deviations."

# ╔═╡ 4cca4075-be30-5dba-9fa7-95452cd511de
grades_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of pairs
	array[N] int<lower=1, upper=4> grade;
	array[N] int<lower=1, upper=J> pair;
	array[J] int<lower=1, upper=4> grade_pair;
	vector[N] treatment;
	vector[N] y;
}
parameters {
	vector[4] mu_a;
	vector[4] theta;                         // treatment effect in each grade
	vector<lower=0>[4] sigma_a;
	vector<lower=0>[4] sigma_y;
	vector[J] eta;
}
transformed parameters {
	vector[J] a = mu_a[grade_pair] + sigma_a[grade_pair] .* eta;
}
model {
	eta ~ std_normal();
	y ~ normal(a[pair] + theta[grade] .* treatment, sigma_y[grade]);
}";

# ╔═╡ 74d8544b-5fa6-5f01-a758-93c19e26f8c8
begin
	struct Grades
		grade::Vector{Int}
		pair::Vector{Int}
		grade_pair::Vector{Int}                  # of each pair
		treatment::Vector{Float64}
		y::Vector{Float64}
	end

	pair_intercepts(m::Grades, θ) = θ.mu_a[m.grade_pair] .+ θ.sigma_a[m.grade_pair] .* θ.eta

	function (m::Grades)(θ)
		(; theta, sigma_y, eta) = θ
		a = pair_intercepts(m, θ)
		sum(logpdf.(Normal(), eta)) +
			sum(logpdf.(Normal.(a[m.pair] .+ theta[m.grade] .* m.treatment, sigma_y[m.grade]), m.y))
	end
end

# ╔═╡ b248f5ae-1e8c-57fc-82c9-c31195a9f94f
t_grades(J) = as((mu_a=as(Vector, 4), theta=as(Vector, 4), sigma_a=as(Vector, asℝ₊, 4), sigma_y=as(Vector, asℝ₊, 4), eta=as(Vector, J)))

# ╔═╡ 51a95dce-6ef7-5193-a6fe-b55f7aa8645d
md" ##### The reference: a separate model for each grade in MixedModels.jl."

# ╔═╡ 5667e198-5a26-5628-a3c3-3e5924e54f43
md" ##### A simple model with the pre-test, and one treatment effect for all grades."

# ╔═╡ 5a6755c0-a5be-5893-9c62-542232d6c03c
simple_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;
	array[N] int<lower=1, upper=J> pair;
	vector[N] treatment;
	vector[N] pre_test;
	vector[N] y;
}
parameters {
	real mu_a;
	real theta;
	real b_pre_test;
	real<lower=0> sigma_a;
	real<lower=0> sigma_y;
	vector[J] eta;
}
transformed parameters {
	vector[J] a = mu_a + sigma_a * eta;
}
model {
	eta ~ std_normal();
	y ~ normal(a[pair] + theta * treatment + b_pre_test * pre_test, sigma_y);
}";

# ╔═╡ e34092c8-115c-50a1-b559-afc248bd4fc3
begin
	struct Simple
		pair::Vector{Int}
		treatment::Vector{Float64}
		pre_test::Vector{Float64}
		y::Vector{Float64}
	end

	pair_intercepts(::Simple, θ) = θ.mu_a .+ θ.sigma_a .* θ.eta

	function (m::Simple)(θ)
		a = pair_intercepts(m, θ)
		sum(logpdf.(Normal(), θ.eta)) +
			sum(logpdf.(Normal.(a[m.pair] .+ θ.theta .* m.treatment .+ θ.b_pre_test .* m.pre_test, θ.sigma_y), m.y))
	end
end

# ╔═╡ 4e218497-5359-51c8-8f0b-1e307bb04bf1
t_simple(J) = as((mu_a=asℝ, theta=asℝ, b_pre_test=asℝ, sigma_a=asℝ₊, sigma_y=asℝ₊, eta=as(Vector, J)))

# ╔═╡ 64c5b056-d307-5486-9dfc-c19e89e89315
simple_mm = fit(MixedModel, @formula(post_test ~ treatment + pre_test + (1 | pair)), electric; REML=true, contrasts=Dict(:pair => Grouping()))

# ╔═╡ 4a0da35a-1c80-5f53-8f01-730f81dec5d5
md" ##### All 4 grades at once, with the pre-test."

# ╔═╡ 68de598f-015b-5bce-9551-801324a48fea
grades_pre_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of pairs
	array[N] int<lower=1, upper=4> grade;
	array[N] int<lower=1, upper=J> pair;
	array[J] int<lower=1, upper=4> grade_pair;
	vector[N] treatment;
	vector[N] pre_test;
	vector[N] y;
}
parameters {
	vector[4] mu_a;
	vector[4] theta;                         // treatment effect in each grade
	vector[4] b_pre_test;
	vector<lower=0>[4] sigma_a;
	vector<lower=0>[4] sigma_y;
	vector[J] eta;
}
transformed parameters {
	vector[J] a = mu_a[grade_pair] + sigma_a[grade_pair] .* eta;
}
model {
	eta ~ std_normal();
	y ~ normal(a[pair] + theta[grade] .* treatment + b_pre_test[grade] .* pre_test, sigma_y[grade]);
}";

# ╔═╡ 5966733e-e277-5d51-8e5f-7dc953d8c168
begin
	struct GradesPre
		grade::Vector{Int}
		pair::Vector{Int}
		grade_pair::Vector{Int}                  # of each pair
		treatment::Vector{Float64}
		pre_test::Vector{Float64}
		y::Vector{Float64}
	end

	pair_intercepts(m::GradesPre, θ) = θ.mu_a[m.grade_pair] .+ θ.sigma_a[m.grade_pair] .* θ.eta

	function (m::GradesPre)(θ)
		(; theta, b_pre_test, sigma_y, eta) = θ
		a = pair_intercepts(m, θ)
		sum(logpdf.(Normal(), eta)) +
			sum(logpdf.(Normal.(a[m.pair] .+ theta[m.grade] .* m.treatment .+ b_pre_test[m.grade] .* m.pre_test, sigma_y[m.grade]), m.y))
	end
end

# ╔═╡ 6799b747-f0e8-5568-b184-739547240d14
begin
	n_pairs = maximum(electric.pair)
	grade_pair = electric.grade[1:n_pairs]
	grades_model = Grades(electric.grade, electric.pair, grade_pair, electric.treatment, electric.post_test)
	# ReverseDiff is faster than the default ForwardDiff for models with many parameters
	fit_grades = dhmc_sample(grades_model, t_grades(n_pairs); delta=0.95, ad=:ReverseDiff)
	post_grades = posterior_df(θ -> (; a=pair_intercepts(grades_model, θ)), fit_grades)
	dhmc_summary(post_grades, [:theta, :mu_a, :sigma_y, :sigma_a])
end

# ╔═╡ 00b2d596-08af-53a4-b194-1c540746e6c8
begin
	grade_fits(formula) = [fit(MixedModel, formula, electric[electric.grade .== k, :]; REML=true, contrasts=Dict(:pair => Grouping())) for k in 1:4]
	compare_grades(ms, post) = DataFrame(; grade=1:4, estimate=[coef(m)[2] for m in ms], se=[stderror(m)[2] for m in ms],
		dhmc_mean=[mean(post[:, "theta.$k"]) for k in 1:4], dhmc_sd=[std(post[:, "theta.$k"]) for k in 1:4])
	grades_mm = grade_fits(@formula(post_test ~ treatment + (1 | pair)))
	compare_grades(grades_mm, post_grades)
end

# ╔═╡ 42429e8e-f74f-5cfc-9a78-11278f26f44e
begin
	simple = Simple(electric.pair, electric.treatment, electric.pre_test, electric.post_test)
	fit_simple = dhmc_sample(simple, t_simple(n_pairs); delta=0.95, ad=:ReverseDiff)
	post_simple = posterior_df(θ -> (; a=pair_intercepts(simple, θ)), fit_simple)
	dhmc_summary(post_simple, [:mu_a, :theta, :b_pre_test, :sigma_y, :sigma_a])
end

# ╔═╡ 88b58a64-76b5-54f9-a404-fbb2b2396a76
compare_estimates(simple_mm, post_simple, [:mu_a, :theta, :b_pre_test]; label="dhmc")

# ╔═╡ b6972f4c-65d1-57f8-8e58-a7fd116b2cf8
t_grades_pre(J) = as((mu_a=as(Vector, 4), theta=as(Vector, 4), b_pre_test=as(Vector, 4), sigma_a=as(Vector, asℝ₊, 4),
	sigma_y=as(Vector, asℝ₊, 4), eta=as(Vector, J)))

# ╔═╡ 1c73e66d-edd8-5f65-ba87-a169959b8896
begin
	grades_pre_model = GradesPre(electric.grade, electric.pair, grade_pair, electric.treatment, electric.pre_test, electric.post_test)
	fit_grades_pre = dhmc_sample(grades_pre_model, t_grades_pre(n_pairs); delta=0.95, ad=:ReverseDiff)
	post_grades_pre = posterior_df(θ -> (; a=pair_intercepts(grades_pre_model, θ)), fit_grades_pre)
	dhmc_summary(post_grades_pre, [:theta, :b_pre_test, :mu_a, :sigma_y, :sigma_a])
end

# ╔═╡ 4ba5bf03-d936-5d11-982d-2d3ba9e8bfbc
begin
	grades_pre_mm = grade_fits(@formula(post_test ~ treatment + pre_test + (1 | pair)))
	compare_grades(grades_pre_mm, post_grades_pre)
end

# ╔═╡ 76f8e04d-6510-56c9-b244-729e19ba583d
md" ###### Figure 23.1. The treatment effect in each grade, with 1 and 2 standard errors."

# ╔═╡ 695c725f-1ac8-5046-8155-d527524bcfe7
begin
	theta_se(post) = [std(post[:, "theta.$k"]) for k in 1:4]
	theta_mean(post) = [mean(post[:, "theta.$k"]) for k in 1:4]
	est3, se3, est4, se4 = theta_mean(post_grades), theta_se(post_grades), theta_mean(post_grades_pre), theta_se(post_grades_pre)
	f1 = Figure(; size=(900, 300))
	for (col, (title, est, se)) in enumerate((("controlling for pairs", est3, se3), ("controlling for pairs and pre-test", est4, se4)))
		ax = Axis(f1[1, col]; title, xlabel="treatment effect", yticks=(1:4, ["Grade $k" for k in 1:4]), yreversed=true, limits=(-8, 18, nothing, nothing))
		vlines!(ax, 0; color=:gray, linestyle=:dash)
		rangebars!(ax, 1:4, est .- 2 .* se, est .+ 2 .* se; direction=:x, color=:black, linewidth=1)
		rangebars!(ax, 1:4, est .- se, est .+ se; direction=:x, color=:black, linewidth=4)
		scatter!(ax, est, 1:4; color=:black, markersize=9)
	end
	f1
end

# ╔═╡ afcdc201-b9c5-53df-bd57-580a1298989e
md" ###### Figure 23.2. The standard errors of the treatment effect with 4 models: without other predictors, with the pre-test, with the pairs, and with both. The first two are the regressions of section 9.3."

# ╔═╡ 38403e55-6f5d-5d62-b8d9-b627d7b9dffc
let
	ols(formula, k) = stderror(lm(formula, electric[electric.grade .== k, :]))[2]
	se1 = [ols(@formula(post_test ~ treatment), k) for k in 1:4]
	se2 = [ols(@formula(post_test ~ treatment + pre_test), k) for k in 1:4]
	f = Figure(; size=(800, 600))
	for k in 1:4
		ax = Axis(f[fldmod1(k, 2)...]; title="grade $k", ylabel="s.e. of estimated\ntreatment effect", xticks=(1:4, ["--", "pre", "pair", "pre, pair"]),
			limits=(0.8, 4.2, 0, 1.1 * maximum([se1; se2; se3; se4])))
		scatter!(ax, 1:4, [se1[k], se2[k], se3[k], se4[k]]; color=:black, markersize=11)
	end
	f
end

# ╔═╡ 3e8cc1e5-f10c-5033-868d-74a827780b6f
md"The pre-test makes the estimates more precise than the pairs do, especially in the higher grades. The estimates with both are at least about as precise as those with the pre-test alone."

# ╔═╡ 9c07f903-0390-5ab1-a42c-e967a8c1ccbf
md"### 23.3 Treatments applied at different levels."

# ╔═╡ 7b8e05da-822e-5951-a0ab-7075851accaa
md"The Bugs model is for an educational subsidy program that was given to whole villages, with school enrollment as the outcome. The data are not available, so this simulates data with known values. The program is a predictor for the villages (`g_1`), and the other predictors are for the children."

# ╔═╡ 4ce3b3ee-6d7d-5848-b727-99a8e10a7746
begin
	Random.seed!(233)
	n_village = 80
	program = shuffle(repeat([0, 1], 40))
	truth = (g_0=0.5, g_1=0.6, b=[1.5, -0.8, -0.4, 0.2, -0.3], sigma_a=0.8)
	children = DataFrame(; village=repeat(1:n_village; inner=20))
	n_children = nrow(children)
	children.program = program[children.village]
	children.enroll97 = rand(Bernoulli(0.7), n_children)
	children.work97 = rand(Bernoulli(0.2), n_children)
	children.poor = rand(Bernoulli(0.6), n_children)
	children.male = rand(Bernoulli(0.5), n_children)
	children.age97 = rand(6:16, n_children) .- 11.0       # relative to 11 years
	children_X = Matrix{Float64}(children[:, [:enroll97, :work97, :poor, :male, :age97]])
	village_a = truth.g_0 .+ truth.g_1 .* program .+ truth.sigma_a .* randn(n_village)
	children.y = Int.(rand(n_children) .< 1 ./ (1 .+ exp.(-(village_a[children.village] .+ children_X * truth.b))))
	first(children, 5)
end

# ╔═╡ 2f21ed10-0dc4-5e7d-bc21-0202eb60e327
subsidy_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of villages
	int<lower=1> K;
	array[N] int<lower=1, upper=J> village;
	matrix[N, K] X;
	vector[J] program;
	array[N] int<lower=0, upper=1> y;
}
parameters {
	real g_0;
	real g_1;                                // effect of the program
	vector[K] b;
	real<lower=0> sigma_a;
	vector[J] eta;
}
transformed parameters {
	vector[J] a = g_0 + g_1 * program + sigma_a * eta;
}
model {
	eta ~ std_normal();
	sigma_a ~ normal(0, 1);
	y ~ bernoulli_logit_glm(X, a[village], b);
}";

# ╔═╡ 2dc39bc1-7308-55c0-b1c6-1c9703ae8fec
begin
	struct Subsidy
		village::Vector{Int}
		X::Matrix{Float64}
		program::Vector{Int}                     # of each village
		y::Vector{Int}
	end

	village_intercepts(m::Subsidy, θ) = θ.g_0 .+ θ.g_1 .* m.program .+ θ.sigma_a .* θ.eta

	(m::Subsidy)(θ) = sum(logpdf.(Normal(), θ.eta)) + logpdf(Normal(0, 1), θ.sigma_a) +
		sum(logpdf.(BernoulliLogit.(village_intercepts(m, θ)[m.village] .+ m.X * θ.b), m.y))
end

# ╔═╡ 72be75ca-6e76-5d63-bf67-c97a500fac26
t_subsidy(J, K) = as((g_0=asℝ, g_1=asℝ, b=as(Vector, K), sigma_a=asℝ₊, eta=as(Vector, J)))

# ╔═╡ 4a50f8a7-8813-58d0-b049-6bc68ef02faf
begin
	subsidy = Subsidy(children.village, children_X, program, children.y)
	fit_subsidy = dhmc_sample(subsidy, t_subsidy(n_village, 5); ad=:ReverseDiff)
	post_subsidy = posterior_df(θ -> (; a=village_intercepts(subsidy, θ)), fit_subsidy)
	dhmc_summary(post_subsidy, [:g_0, :g_1, :b, :sigma_a])
end

# ╔═╡ a0a88ab4-5237-5791-aea8-0b52ef4aefd9
subsidy_mm = fit(MixedModel, @formula(y ~ program + enroll97 + work97 + poor + male + age97 + (1 | village)), children, Bernoulli();
	contrasts=Dict(:village => Grouping()))

# ╔═╡ 45e942b3-d9da-5dce-8391-4cb2c354d838
compare_estimates(subsidy_mm, post_subsidy, ["g_0", "g_1", "b.1", "b.2", "b.3", "b.4", "b.5"]; label="dhmc")

# ╔═╡ 60037d21-0d20-595d-a058-1869687152b0
md" ##### The analysis without the villages gives a standard error for the effect of the program that is too small, because the children of a village are not independent."

# ╔═╡ ccbf4614-77ab-5cd6-96f7-30e45fbb8283
let
	m = glm(@formula(y ~ program + enroll97 + work97 + poor + male + age97), children, Binomial())
	DataFrame(; model=["without villages", "multilevel"], program=[coef(m)[2], coef(subsidy_mm)[2]], se=[stderror(m)[2], stderror(subsidy_mm)[2]])
end

# ╔═╡ 8fd6ca91-fd20-5b71-a386-d4dcb4efe44e
md"### 23.4 Instrumental variables and multilevel modeling."

# ╔═╡ 50d56bf1-7d6b-5d6f-b6c5-131700f6c30e
md"The Sesame Street experiment of section 10.5. Children were encouraged at random to watch the show (`z`). The model estimates the effect `b` of watching regularly (`t`) on the letter test (`y`), with effects for the 9 combinations of site and setting (at home or at school)."

# ╔═╡ 2fc1d05a-ca81-5bf8-b4d5-9be92ee11c92
begin
	sesame = CSV.read(arm_datadir("sesame", "sesame.csv"), DataFrame)
	sesame.siteset = sesame.site .+ 5 .* (sesame.setting .- 1)
	sort(combine(groupby(sesame, :siteset), nrow => :children, :encour => mean, :regular => mean, :postlet => mean), :siteset)
end

# ╔═╡ 020eb5f0-ef25-5d36-ba87-cd255bb2e603
md" ##### Example 1 (`ses.bug`). `y` depends on the observed `t`, and the errors of `y` and `t` have a correlation `rho_yt`."

# ╔═╡ 02d3eace-6494-5024-880b-3bc5191e81c1
ses_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of combinations of site and setting
	array[N] int<lower=1, upper=J> siteset;
	array[N] vector[2] yt;                   // letter test and watching
	vector[N] z;                             // encouragement
}
parameters {
	real b;                                  // effect of watching
	real d;                                  // effect of the encouragement on watching
	vector[2] mu_ag;
	vector<lower=0>[2] sigma_yt;
	cholesky_factor_corr[2] L_yt;
	vector<lower=0>[2] sigma_ag;
	cholesky_factor_corr[2] L_ag;
	matrix[2, J] eta;
}
transformed parameters {
	matrix[2, J] e_ag = diag_pre_multiply(sigma_ag, L_ag) * eta;
	vector[J] a = mu_ag[1] + e_ag[1]';
	vector[J] g = mu_ag[2] + e_ag[2]';
}
model {
	array[N] vector[2] yt_hat;
	for (i in 1:N) {
		yt_hat[i, 1] = a[siteset[i]] + b * yt[i, 2];
		yt_hat[i, 2] = g[siteset[i]] + d * z[i];
	}
	to_vector(eta) ~ std_normal();
	b ~ normal(0, 100);
	sigma_yt ~ normal(0, 50);
	sigma_ag[1] ~ normal(0, 50);
	sigma_ag[2] ~ normal(0, 1);
	yt ~ multi_normal_cholesky(yt_hat, diag_pre_multiply(sigma_yt, L_yt));
}
generated quantities {
	real rho_yt = L_yt[2, 1];
	real rho_ag = L_ag[2, 1];
}";

# ╔═╡ 2a91b9f6-87e6-56e6-be80-fcbe35ce2fc0
begin
	struct Ses
		siteset::Vector{Int}
		y::Vector{Float64}                       # letter test
		t::Vector{Float64}                       # watching
		z::Vector{Float64}                       # encouragement
	end

	# The `transformed parameters` block: the intercepts of the two equations for each combination
	function siteset_intercepts(θ)
		(; mu_ag, sigma_ag, rho_ag, eta) = θ
		(a=mu_ag[1] .+ sigma_ag[1] .* eta[1, :], g=mu_ag[2] .+ sigma_ag[2] .* (rho_ag .* eta[1, :] .+ sqrt(1 - rho_ag^2) .* eta[2, :]))
	end

	# The bivariate normal distribution, as that of the first error and that of the second one given the first
	function errors_lpdf(e_y, e_t, sigma_yt, rho_yt)
		sum(logpdf.(Normal(0, sigma_yt[1]), e_y)) +
			sum(logpdf.(Normal.(rho_yt * sigma_yt[2] / sigma_yt[1] .* e_y, sigma_yt[2] * sqrt(1 - rho_yt^2)), e_t))
	end

	# The priors of the standard deviations, of `b` and of `eta`
	ses_prior(θ) = sum(logpdf.(Normal(), θ.eta)) + logpdf(Normal(0, 100), θ.b) + sum(logpdf.(Normal(0, 50), θ.sigma_yt)) +
		logpdf(Normal(0, 50), θ.sigma_ag[1]) + logpdf(Normal(0, 1), θ.sigma_ag[2])

	function (m::Ses)(θ)
		(; b, d, sigma_yt, rho_yt) = θ
		(; a, g) = siteset_intercepts(θ)
		e_y = m.y .- (a[m.siteset] .+ b .* m.t)
		e_t = m.t .- (g[m.siteset] .+ d .* m.z)
		ses_prior(θ) + errors_lpdf(e_y, e_t, sigma_yt, rho_yt)
	end
end

# ╔═╡ 836c818f-e23e-587d-b182-1b1ed83695ae
begin
	# A 2×2 `cholesky_factor_corr` has one free element, the correlation. Its prior is uniform
	ses_parameters = (b=asℝ, d=asℝ, mu_ag=as(Vector, 2), sigma_yt=as(Vector, asℝ₊, 2), rho_yt=as_interval(-1, 1),
		sigma_ag=as(Vector, asℝ₊, 2), rho_ag=as_interval(-1, 1), eta=as(Array, 2, 9))
	t_ses = as(ses_parameters)
end

# ╔═╡ 282b95fd-4d9f-5908-bcf8-35b8fb071b0d
begin
	fit_ses = dhmc_sample(Ses(sesame.siteset, sesame.postlet, sesame.regular, sesame.encour), t_ses; delta=0.98, ad=:ReverseDiff)
	post_ses = posterior_df(siteset_intercepts, fit_ses)
	dhmc_summary(post_ses, [:b, :d, :mu_ag, :sigma_yt, :rho_yt, :sigma_ag, :rho_ag])
end

# ╔═╡ 414a60fe-f9a1-52b0-b8a6-62e3340ea7fa
md" ##### Two-stage least squares with an indicator for each combination of site and setting, with the standard error adjusted as in section 10.6."

# ╔═╡ bcab7788-d811-5be8-b735-f7c67ff8e3ff
function two_stage(predictors)
	groups = Dict(:siteset => DummyCoding())
	df = copy(sesame)
	df.watched_hat = predict(lm(term(:regular) ~ sum(term.([:encour; predictors])), df; contrasts=groups))
	second = lm(term(:postlet) ~ sum(term.([:watched_hat; predictors])), df; contrasts=groups)
	# the residuals with the observed instead of the predicted watching
	residual = df.postlet .- predict(second) .- coef(second)[2] .* (df.regular .- df.watched_hat)
	sigma = sqrt(sum(abs2, residual) / dof_residual(second))
	(estimate=coef(second)[2], se=stderror(second)[2] * sigma / sqrt(deviance(second) / dof_residual(second)))
end

# ╔═╡ 95a8ddd7-7b82-537e-aeb1-f275665b4702
begin
	ses_2sls = two_stage([:siteset])
	compare_b(tsls, b) = DataFrame(; method=["two-stage least squares", "multilevel, DynamicHMC"], estimate=[tsls.estimate, mean(b)], se=[tsls.se, std(b)])
	compare_b(ses_2sls, post_ses.b)
end

# ╔═╡ e85ee64f-bdf1-5b56-a157-659812398926
md" #### Conditioning on pre-treatment variables."

# ╔═╡ 6f6cc568-6ad8-57f2-bbb9-86b16d4c507e
md"With the pre-test as a predictor for both outcomes, the estimate is somewhat more precise. As in the Bugs code, this model has the encouragement in both equations: `b * d` is its effect on the test score."

# ╔═╡ e98dd3b0-84f9-5d57-a64d-6c5d6d9d04eb
ses_pre_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of combinations of site and setting
	array[N] int<lower=1, upper=J> siteset;
	array[N] vector[2] yt;                   // letter test and watching
	vector[N] z;                             // encouragement
	vector[N] pretest;
}
parameters {
	real b;                                  // effect of watching
	real d;                                  // effect of the encouragement on watching
	real phi_y;
	real phi_t;
	vector[2] mu_ag;
	vector<lower=0>[2] sigma_yt;
	cholesky_factor_corr[2] L_yt;
	vector<lower=0>[2] sigma_ag;
	cholesky_factor_corr[2] L_ag;
	matrix[2, J] eta;
}
transformed parameters {
	matrix[2, J] e_ag = diag_pre_multiply(sigma_ag, L_ag) * eta;
	vector[J] a = mu_ag[1] + e_ag[1]';
	vector[J] g = mu_ag[2] + e_ag[2]';
}
model {
	array[N] vector[2] yt_hat;
	for (i in 1:N) {
		yt_hat[i, 1] = a[siteset[i]] + b * d * z[i] + phi_y * pretest[i];
		yt_hat[i, 2] = g[siteset[i]] + d * z[i] + phi_t * pretest[i];
	}
	to_vector(eta) ~ std_normal();
	b ~ normal(0, 100);
	sigma_yt ~ normal(0, 50);
	sigma_ag[1] ~ normal(0, 50);
	sigma_ag[2] ~ normal(0, 1);
	yt ~ multi_normal_cholesky(yt_hat, diag_pre_multiply(sigma_yt, L_yt));
}
generated quantities {
	real rho_yt = L_yt[2, 1];
	real rho_ag = L_ag[2, 1];
}";

# ╔═╡ 5a02df69-3c85-57cd-b85a-9f0cff2110b7
begin
	struct SesPre
		siteset::Vector{Int}
		y::Vector{Float64}                       # letter test
		t::Vector{Float64}                       # watching
		z::Vector{Float64}                       # encouragement
		pretest::Vector{Float64}
	end

	function (m::SesPre)(θ)
		(; b, d, phi_y, phi_t, sigma_yt, rho_yt) = θ
		(; a, g) = siteset_intercepts(θ)
		e_y = m.y .- (a[m.siteset] .+ b * d .* m.z .+ phi_y .* m.pretest)
		e_t = m.t .- (g[m.siteset] .+ d .* m.z .+ phi_t .* m.pretest)
		ses_prior(θ) + errors_lpdf(e_y, e_t, sigma_yt, rho_yt)
	end
end

# ╔═╡ 1aa11a75-a441-51b7-8b31-cba4642e72a5
t_ses_pre = as((; ses_parameters..., phi_y=asℝ, phi_t=asℝ))

# ╔═╡ 7e0653e4-a9a6-5cb8-9c20-3e5130efd703
begin
	fit_ses_pre = dhmc_sample(SesPre(sesame.siteset, sesame.postlet, sesame.regular, sesame.encour, sesame.prelet), t_ses_pre; delta=0.98, ad=:ReverseDiff)
	post_ses_pre = posterior_df(siteset_intercepts, fit_ses_pre)
	dhmc_summary(post_ses_pre, [:b, :d, :phi_y, :phi_t, :mu_ag, :sigma_yt, :rho_yt, :sigma_ag, :rho_ag])
end

# ╔═╡ d690f446-ba66-5088-aee3-6f5bdfc6ad9e
begin
	ses_pre_2sls = two_stage([:prelet, :siteset])
	compare_b(ses_pre_2sls, post_ses_pre.b)
end

# ╔═╡ d25a17dc-d918-5420-951c-b87f058ac61a
md" ###### The effect of watching regularly, in the two models."

# ╔═╡ a19fa7bf-cbd4-5b6b-95fe-8619aea28333
let
	f = Figure(; size=(600, 350))
	ax = Axis(f[1, 1]; xlabel="effect of watching on the letter test (points)", ylabel="density", limits=(-10, 40, 0, nothing))
	density!(ax, post_ses.b; color=(:gray, 0.4), label="without pre-test")
	density!(ax, post_ses_pre.b; color=(:darkblue, 0.4), label="with pre-test")
	axislegend(ax)
	f
end



# ╔═╡ 397c6c75-ff62-56bb-9914-7f71bdd20f60
md" ### Comparison with Stan."

# ╔═╡ d0f999c6-6fcd-5900-8826-ce3604e1dd6c
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ 87e459cd-e941-59a6-baa0-263c5641e484
stan_results = if compare_stan
	electric_data = (N=nrow(electric), J=n_pairs, electric.grade, electric.pair, grade_pair, electric.treatment, electric.pre_test, y=electric.post_test)
	subsidy_data = (N=n_children, J=n_village, K=5, children.village, X=children_X, program, children.y)
	ses_data = (N=nrow(sesame), J=9, sesame.siteset, yt=Matrix{Float64}(sesame[:, [:postlet, :regular]]), z=sesame.encour, pretest=sesame.prelet)
	ses_params = [:b, :d, :mu_ag, :sigma_yt, :rho_yt, :sigma_ag, :rho_ag, :a, :g]
	compare(name, prog, data, post, params, delta) = compare_with_stan(name, prog, data, post; params, method=Sample(; delta))
	[
		compare("grades", grades_stan, electric_data, post_grades, [:theta, :mu_a, :sigma_y, :sigma_a, :a], 0.95),
		compare("one treatment effect", simple_stan, electric_data, post_simple, [:mu_a, :theta, :b_pre_test, :sigma_y, :sigma_a, :a], 0.95),
		compare("grades, with pre-test", grades_pre_stan, electric_data, post_grades_pre, [:theta, :b_pre_test, :mu_a, :sigma_y, :sigma_a, :a], 0.95),
		compare("subsidy", subsidy_stan, subsidy_data, post_subsidy, [:g_0, :g_1, :b, :sigma_a, :a], 0.8),
		compare("Sesame Street", ses_stan, ses_data, post_ses, ses_params, 0.98),
		compare("Sesame Street, with pre-test", ses_pre_stan, ses_data, post_ses_pre, [ses_params; :phi_y; :phi_t], 0.98),
	]
end;

# ╔═╡ bb19b793-2d19-5b62-8905-dbf8bc62f8ef
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ 40149ef4-ebad-5dc0-8798-da4b4ed1cb6f
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ bc38e2f7-0fe2-5bee-8c1a-d38748eac437
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─92f8f82d-e168-554e-ad49-8329747b4934
# ╟─86eaf300-4758-5726-ae3c-7a1d0f9f3650
# ╠═7108bfb5-8017-5e2f-82bd-b45b971028dd
# ╟─6703a31e-3f66-5592-ad00-795541f0a68b
# ╠═fa6b6dd2-c75e-51fc-9fd3-5f9f85101694
# ╠═d89baa79-4d65-5b76-8eac-d3c17fc7d7dd
# ╠═c87fa6c4-dfb2-5161-9a16-09a5539e7dec
# ╟─6e6bb74d-9688-55e2-ae06-e8b23a14c59b
# ╠═dd59c068-3367-55f4-aa0c-2198b3cbea51
# ╠═6b9a3955-8671-570d-a956-48ff6a6b0a18
# ╟─1c519bed-78a6-5f52-8576-fe2da34df09a
# ╟─ec120017-78c4-5e33-aa9f-7265b9a177bc
# ╟─cd48e9ad-bdbe-5418-847e-09b2aa1e119e
# ╠═42a90e8e-7b18-570e-b275-4bf9cbbe8a13
# ╟─0d723e76-4b86-5443-9d6c-e34493844518
# ╠═4cca4075-be30-5dba-9fa7-95452cd511de
# ╠═74d8544b-5fa6-5f01-a758-93c19e26f8c8
# ╠═b248f5ae-1e8c-57fc-82c9-c31195a9f94f
# ╠═6799b747-f0e8-5568-b184-739547240d14
# ╟─51a95dce-6ef7-5193-a6fe-b55f7aa8645d
# ╠═00b2d596-08af-53a4-b194-1c540746e6c8
# ╟─5667e198-5a26-5628-a3c3-3e5924e54f43
# ╠═5a6755c0-a5be-5893-9c62-542232d6c03c
# ╠═e34092c8-115c-50a1-b559-afc248bd4fc3
# ╠═4e218497-5359-51c8-8f0b-1e307bb04bf1
# ╠═42429e8e-f74f-5cfc-9a78-11278f26f44e
# ╠═64c5b056-d307-5486-9dfc-c19e89e89315
# ╠═88b58a64-76b5-54f9-a404-fbb2b2396a76
# ╟─4a0da35a-1c80-5f53-8f01-730f81dec5d5
# ╠═68de598f-015b-5bce-9551-801324a48fea
# ╠═5966733e-e277-5d51-8e5f-7dc953d8c168
# ╠═b6972f4c-65d1-57f8-8e58-a7fd116b2cf8
# ╠═1c73e66d-edd8-5f65-ba87-a169959b8896
# ╠═4ba5bf03-d936-5d11-982d-2d3ba9e8bfbc
# ╟─76f8e04d-6510-56c9-b244-729e19ba583d
# ╠═695c725f-1ac8-5046-8155-d527524bcfe7
# ╟─afcdc201-b9c5-53df-bd57-580a1298989e
# ╠═38403e55-6f5d-5d62-b8d9-b627d7b9dffc
# ╟─3e8cc1e5-f10c-5033-868d-74a827780b6f
# ╟─9c07f903-0390-5ab1-a42c-e967a8c1ccbf
# ╟─7b8e05da-822e-5951-a0ab-7075851accaa
# ╠═4ce3b3ee-6d7d-5848-b727-99a8e10a7746
# ╠═2f21ed10-0dc4-5e7d-bc21-0202eb60e327
# ╠═2dc39bc1-7308-55c0-b1c6-1c9703ae8fec
# ╠═72be75ca-6e76-5d63-bf67-c97a500fac26
# ╠═4a50f8a7-8813-58d0-b049-6bc68ef02faf
# ╠═a0a88ab4-5237-5791-aea8-0b52ef4aefd9
# ╠═45e942b3-d9da-5dce-8391-4cb2c354d838
# ╟─60037d21-0d20-595d-a058-1869687152b0
# ╠═ccbf4614-77ab-5cd6-96f7-30e45fbb8283
# ╟─8fd6ca91-fd20-5b71-a386-d4dcb4efe44e
# ╟─50d56bf1-7d6b-5d6f-b6c5-131700f6c30e
# ╠═2fc1d05a-ca81-5bf8-b4d5-9be92ee11c92
# ╟─020eb5f0-ef25-5d36-ba87-cd255bb2e603
# ╠═02d3eace-6494-5024-880b-3bc5191e81c1
# ╠═2a91b9f6-87e6-56e6-be80-fcbe35ce2fc0
# ╠═836c818f-e23e-587d-b182-1b1ed83695ae
# ╠═282b95fd-4d9f-5908-bcf8-35b8fb071b0d
# ╟─414a60fe-f9a1-52b0-b8a6-62e3340ea7fa
# ╠═bcab7788-d811-5be8-b735-f7c67ff8e3ff
# ╠═95a8ddd7-7b82-537e-aeb1-f275665b4702
# ╟─e85ee64f-bdf1-5b56-a157-659812398926
# ╟─6f6cc568-6ad8-57f2-bbb9-86b16d4c507e
# ╠═e98dd3b0-84f9-5d57-a64d-6c5d6d9d04eb
# ╠═5a02df69-3c85-57cd-b85a-9f0cff2110b7
# ╠═1aa11a75-a441-51b7-8b31-cba4642e72a5
# ╠═7e0653e4-a9a6-5cb8-9c20-3e5130efd703
# ╠═d690f446-ba66-5088-aee3-6f5bdfc6ad9e
# ╟─d25a17dc-d918-5420-951c-b87f058ac61a
# ╠═a19fa7bf-cbd4-5b6b-95fe-8619aea28333
# ╟─397c6c75-ff62-56bb-9914-7f71bdd20f60
# ╟─d0f999c6-6fcd-5900-8826-ce3604e1dd6c
# ╠═87e459cd-e941-59a6-baa0-263c5641e484
# ╠═bb19b793-2d19-5b62-8905-dbf8bc62f8ef
# ╟─40149ef4-ebad-5dc0-8798-da4b4ed1cb6f
# ╠═bc38e2f7-0fe2-5bee-8c1a-d38748eac437
