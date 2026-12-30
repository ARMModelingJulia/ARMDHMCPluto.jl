### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 267aa799-f0da-5604-a89f-f505247c8e63
using Pkg

# ╔═╡ f4dca6cf-720a-5ad6-81c1-c7a6698d9696
Pkg.activate(expanduser("~/.julia/dev/ARMDHMCPluto"))

# ╔═╡ 2ab91ed7-ed9c-5b0a-836e-49bb73a4f5de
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

# ╔═╡ 6595ea31-6493-5e8a-b6d1-0a4dd0940ded
md"## 10-Causal inference using more advanced models."

# ╔═╡ c9429019-4700-5dfc-a53f-0f8fef026839
md" ###### Widen the cells."

# ╔═╡ cb9b548b-bb69-533e-9663-f8c433311ffa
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

# ╔═╡ 8465edf0-ac0a-579e-94ea-d84231228d59
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ 507df1a0-a4bb-5dac-b7c5-3350c1db2e2e
md"""
This is the DynamicHMC version of the chapter 10 notebook in ARMCmdStanPluto.jl. Below each Stan program is its translation: a struct with the data, a method that returns the log density, and a transformation with the constraints of the parameters.

The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation.
"""

# ╔═╡ b477e8e6-92af-5121-bffc-ddd584680563
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ 4b9436a8-4312-56ad-a78b-631d72f30215
if compare_stan
	using CmdStan
end

# ╔═╡ 3f6dfc6a-8a48-5275-b3a3-194876aa6c88
md"""
This notebook follows the R scripts `10.3_Matching.R` to `10.6_IV in a regression framework.R`.

The birth weight data of sections 10.1 and 10.3 are not available. Section 10.3 shows the same steps with simulated data. There are no R scripts for sections 10.2, 10.7 and 10.8, and for figures 10.3 to 10.5.
"""

# ╔═╡ db172868-4c05-5ea4-9cda-a76e73163eb7
md"These two models are used for the linear and logistic regressions in the notebook. The predictors enter as the matrix `X`, and `Q` and `R_inv` are its QR decomposition. That only makes the sampling faster: `a` and `b` are the intercept and the coefficients of the original predictors. There are no explicit priors, so all parameters have flat priors."

# ╔═╡ d0c17dc3-f057-5d53-8384-80db458444b3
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

# ╔═╡ da947feb-2bc2-51e3-ba3d-f474a6ab9936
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

# ╔═╡ d6f008cf-bb35-5857-b9a2-96600cd09655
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

# ╔═╡ 0edaa7c8-eb1c-5d93-a5d8-3d37bd0478a6
t_linreg(K) = as((a_c=asℝ, theta=as(Vector, K), sigma=asℝ₊))

# ╔═╡ 60ddfa3e-6e56-55d7-b7cd-3f9ac710979c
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

# ╔═╡ 6568da37-37d7-5e5e-b217-e7c554107f19
t_logit(K) = as((a_c=asℝ, theta=as(Vector, K)))

# ╔═╡ 6e5e0448-7f15-5887-8a62-13de6ee93cd0
# Sample the model of a least squares fit, with the same predictors and outcome.
# ReverseDiff is faster than the default ForwardDiff for this model.
function fit_linreg(m)
	X = modelmatrix(m)[:, 2:end]
	dhmc_sample(LinReg(response(m), X), t_linreg(size(X, 2)); ad=:ReverseDiff)
end

# ╔═╡ b0f9434c-23d2-5b8e-a5df-15f5d3c63a13
# The draws with `b` and `a`, the generated quantities of the Stan program
function linreg_df(m, fit)
	(; R_inv, x_mean) = LinReg(response(m), modelmatrix(m)[:, 2:end])
	posterior_df(fit) do θ
		b = R_inv * θ.theta
		(; b, a=θ.a_c - dot(x_mean, b))
	end
end

# ╔═╡ 72f7d3cb-5779-5538-a73a-8eb9eaa6299c
# Sample the model of a logistic regression, with the same predictors and outcome.
# ReverseDiff is faster than the default ForwardDiff for this model.
function fit_logit(m)
	X = modelmatrix(m)[:, 2:end]
	dhmc_sample(Logit(response(m), X), t_logit(size(X, 2)); ad=:ReverseDiff)
end

# ╔═╡ c0a90852-d6fe-5754-9358-f565672a624c
# The draws with `b` and `a`, the generated quantities of the Stan program
function logit_df(m, fit)
	(; R_inv, x_mean) = Logit(response(m), modelmatrix(m)[:, 2:end])
	posterior_df(fit) do θ
		b = R_inv * θ.theta
		(; b, a=θ.a_c - dot(x_mean, b))
	end
end

# ╔═╡ 4c1dcb1d-f068-59f7-8bba-70414e86337b
md"### 10.3 Matching: subsetting the data to get overlapping and balanced treatment and control groups."

# ╔═╡ 66b2559a-e5e1-5c68-bc7b-1ce38df6e4de
md"Simulated data: 1000 children, of whom those with a higher `risk` are more likely to get the treatment. The outcome depends on `risk` in a nonlinear way, and the treatment adds exactly 5 points."

# ╔═╡ 2651d31c-741b-5d9d-9f21-e20b521ed050
begin
	Random.seed!(103)
	children = DataFrame(risk=randn(1000), first=rand(Bernoulli(0.45), 1000))
	children.treat = Int.(rand.(BernoulliLogit.(-2 .+ 1.2 .* children.risk .+ 0.5 .* children.first)))
	children.y = 80 .- 6 .* children.risk .- 3 .* children.risk .^ 2 .+ 2 .* children.first .+ 5 .* children.treat .+ rand(Normal(0, 8), 1000)
	children
end

# ╔═╡ 312fc38d-59a4-55e7-9926-51653ed0f2a5
md" ##### The propensity score: the probability of the treatment, given the other variables."

# ╔═╡ 712c7dfb-19fb-53b4-b663-9be3925dfb7e
ps_lm = glm(@formula(treat ~ risk + first), children, Binomial())

# ╔═╡ 9ed168ca-9824-5707-9628-6d1dfd4fa4c1
begin
	fit_ps = fit_logit(ps_lm)
	post_ps = logit_df(ps_lm, fit_ps)
	compare_estimates(ps_lm, post_ps; label="dhmc")
end

# ╔═╡ 2b5b6661-108d-553f-9415-90631e0b9b1c
begin
	invlogit(x) = 1 / (1 + exp(-x))
	children.score = invlogit.(mean(post_ps.a) .+ mean(post_ps[!, "b.1"]) .* children.risk .+ mean(post_ps[!, "b.2"]) .* children.first)
	children
end

# ╔═╡ 4cf8c08c-bed2-5bf4-8a73-64eecfebe591
# As `matching` in the R package arm: each treated unit gets the control unit with the
# closest score that is not yet taken. Returns the row numbers of the matched data.
function match_nearest(treat, score)
	available = findall(==(0), treat)
	treated = findall(==(1), treat)
	controls = map(treated) do i
		popat!(available, argmin(abs.(score[available] .- score[i])))
	end
	[treated; controls]
end

# ╔═╡ 4a5660fa-56e0-5c0c-888b-f391272ce6cf
matched = children[match_nearest(children.treat, children.score), :]

# ╔═╡ 86c05cde-22c6-5612-ae4c-51b45e83b0f7
md" ###### The propensity scores of the treated (red) and control (gray) children, before and after matching."

# ╔═╡ 50881959-97c1-5aa0-8978-ae309d0efb7a
let
	f = Figure(; size=(1000, 350))
	for (i, (title, d)) in enumerate(["All children" => children, "Matched children" => matched])
		ax = Axis(f[1, i]; title, xlabel="Propensity score", ylabel="Children")
		for (t, color) in ((0, (:gray, 0.5)), (1, (:darkred, 0.5)))
			hist!(ax, d.score[d.treat .== t]; bins=0:0.05:1, color)
		end
	end
	f
end

# ╔═╡ 44d71276-4b1c-5a7f-8aee-85d963fd69a0
md"The averages of the two groups, before and after matching:"

# ╔═╡ 05e239e0-7ea9-556d-a219-35ff9026a1a9
vcat([insertcols(combine(groupby(d, :treat; sort=true), nrow => :n, [:risk, :first, :score] .=> (x -> round(mean(x); digits=2)) .=> [:risk, :first, :score]), 1, :data => name) for (name, d) in ("all" => children, "matched" => matched)]...)

# ╔═╡ 9fc6629b-1a28-58ca-ad9e-f845ade07b91
md" ##### Regressions on all data and on the matched data. The true effect is 5. Both regressions are linear in `risk`, which is wrong. In the matched data that matters less, because the groups are more alike."

# ╔═╡ 969b603e-73de-569c-a191-f0ba8de33ddc
all_lm = lm(@formula(y ~ treat + risk + first), children)

# ╔═╡ d239acc6-faba-5ceb-9b40-2573b9303feb
begin
	fit_all = fit_linreg(all_lm)
	post_all = linreg_df(all_lm, fit_all)
	compare_estimates(all_lm, post_all; label="dhmc")
end

# ╔═╡ 42830d36-5ace-5bac-84eb-f025c28784fc
matched_lm = lm(@formula(y ~ treat + risk + first), matched)

# ╔═╡ 95982c7b-af15-5bf2-b780-684e7e9bc39c
begin
	fit_matched = fit_linreg(matched_lm)
	post_matched = linreg_df(matched_lm, fit_matched)
	compare_estimates(matched_lm, post_matched; label="dhmc")
end

# ╔═╡ e5e78545-52c0-50e0-9ba2-fa537175b95f
DataFrame(estimate=["difference of the averages", "regression, all data", "regression, matched data"],
	effect=round.([mean(children.y[children.treat .== 1]) - mean(children.y[children.treat .== 0]),
		mean(post_all[!, "b.1"]), mean(post_matched[!, "b.1"])]; digits=1),
	sd=[missing; round.([std(post_all[!, "b.1"]), std(post_matched[!, "b.1"])]; digits=1)])

# ╔═╡ 0c62401b-4448-5812-98b2-aaa13576be15
md"### 10.4 Lack of overlap when the assignment mechanism is known: regression discontinuity."

# ╔═╡ ae5e470a-92b9-559e-8aa9-5ad31c6dcfc4
md"Are Republican members of Congress more conservative than Democrats would be in the same district? The data are the ideology scores of members in 1994. The party depends on the vote share `x` of the Republican in the previous election: it is Republican above 0.5 and Democratic below. Only incumbents who ran again are used. The script also prepares variables that need a file that is not available (`candidate_effects.dat`), but the regressions don't use them."

# ╔═╡ a31b8fd4-cae4-5287-9524-8d399ca6fe19
ideology = let
	df = CSV.read(arm_datadir("ideology", "ideo2.csv"), DataFrame)
	df = dropmissing(df[df.year .== 94, [:score1, :dvp, :i2]])
	df = df[(abs.(df.i2) .== 1) .& (df.dvp .!= 0.5), :]
	df.x = 1 .- df.dvp
	df.party = Int.(df.dvp .< 0.5)               # 1 for Republicans
	df.z_dem = (df.x .- 0.5) .* (df.party .== 0)
	df.z_rep = (df.x .- 0.5) .* (df.party .== 1)
	df
end

# ╔═╡ 1226ae95-6e4c-5f82-8d1e-9b4bd0640dd9
function plot_ideology()
	f = Figure(; size=(800, 450))
	ax = Axis(f[1, 1]; xlabel="Republican's vote share", ylabel="Ideology score (liberal to conservative)")
	for (party, color, marker, label) in ((0, :darkblue, :xcross, "Democrats"), (1, :darkred, :circle, "Republicans"))
		d = ideology[ideology.party .== party, :]
		scatter!(ax, d.x, d.score1; color, marker, markersize=7, label)
	end
	vlines!(ax, 0.5; color=:gray, linestyle=:dash)
	axislegend(ax; position=:rb)
	f, ax
end

# ╔═╡ 16e4f74b-fb92-51cd-9d41-9dc4a0e6ffe2
md" ###### Figure 10.8."

# ╔═╡ 16f5216e-fb56-5fbc-8c92-e68e80969f7c
first(plot_ideology())

# ╔═╡ fa1a67c6-688f-5f8e-8dac-0cf2e3f57a7a
md" ##### Regression in the area near the discontinuity, with vote shares between 0.45 and 0.55."

# ╔═╡ e5640906-4443-50f5-93c2-7e3c69491d5b
rd_near_lm = lm(@formula(score1 ~ party + x), ideology[0.45 .< ideology.dvp .< 0.55, :])

# ╔═╡ 82198c30-7dee-5e51-bdd6-9ebd03c8896d
begin
	fit_rd_near = fit_linreg(rd_near_lm)
	post_rd_near = linreg_df(rd_near_lm, fit_rd_near)
	compare_estimates(rd_near_lm, post_rd_near; label="dhmc")
end

# ╔═╡ 45a62233-27e2-585d-a69f-80995c2e1906
md" ##### Regression fit to all data."

# ╔═╡ 38a8aafc-1a1d-5517-bcb3-99380b4d2f3c
rd_all_lm = lm(@formula(score1 ~ party + x), ideology)

# ╔═╡ d01f7596-7c5a-5925-a611-e842448d7f6f
begin
	fit_rd_all = fit_linreg(rd_all_lm)
	post_rd_all = linreg_df(rd_all_lm, fit_rd_all)
	compare_estimates(rd_all_lm, post_rd_all; label="dhmc")
end

# ╔═╡ 9ef70c9a-fee1-5530-844c-ee2fa9b6a88a
md" ##### Regression with an interaction. The coefficient of `party` is now the difference at a vote share of 0."

# ╔═╡ df59b91a-28e6-59ea-959e-e7cd1bbd93a0
rd_inter_lm = lm(@formula(score1 ~ party + x + party & x), ideology)

# ╔═╡ 0e1cc288-ec09-5a49-8cbb-1956c2dbbfd6
begin
	fit_rd_inter = fit_linreg(rd_inter_lm)
	post_rd_inter = linreg_df(rd_inter_lm, fit_rd_inter)
	compare_estimates(rd_inter_lm, post_rd_inter; label="dhmc")
end

# ╔═╡ a0f64956-d3e8-56a8-b5ea-ede7bd045e33
md" ##### The same model with other parameters: the coefficient of `party` is the difference at a vote share of 0.5, and each party has its own slope."

# ╔═╡ 20fd605d-3e13-5e9a-bd18-828ddbea67fd
rd_z_lm = lm(@formula(score1 ~ party + z_dem + z_rep), ideology)

# ╔═╡ ee4f8c66-939f-5f67-9fff-37fdd135a835
begin
	fit_rd_z = fit_linreg(rd_z_lm)
	post_rd_z = linreg_df(rd_z_lm, fit_rd_z)
	compare_estimates(rd_z_lm, post_rd_z; label="dhmc")
end

# ╔═╡ 35877bf0-2c5f-514b-b4a8-634cdbb76f92
md" ###### The last model. The jump at 0.5 is the estimated effect of the party."

# ╔═╡ 78daf1a3-7bc4-5963-8eb6-1efa9233d1ad
let
	f, ax = plot_ideology()
	for r in eachrow(post_rd_z[1:200:4000, :])
		lines!(ax, [0.05, 0.5], r.a .+ r["b.2"] .* [-0.45, 0]; color=(:gray, 0.4))
		lines!(ax, [0.5, 0.8], r.a .+ r["b.1"] .+ r["b.3"] .* [0, 0.3]; color=(:gray, 0.4))
	end
	f
end

# ╔═╡ b2f5f33f-523b-56b2-9687-bfa43b302bd1
md"### 10.5 Estimating causal effects indirectly using instrumental variables."

# ╔═╡ 897a2369-ce6f-5d8b-826c-5bfdb85aaf1e
md"The Sesame Street experiment. Children were encouraged to watch the show at random (`encour`). What is the effect of watching it (`regular`) on the letter recognition score (`postlet`)? Watching was not randomized, but the encouragement was."

# ╔═╡ 15fff0f1-48d0-51a0-9219-0bedc6d059f3
sesame = CSV.read(arm_datadir("sesame", "sesame.csv"), DataFrame)

# ╔═╡ aee86eee-10d6-5461-af1c-0f4c2e3a2983
md"The effect of the encouragement on watching, and on the score:"

# ╔═╡ 50c2cb68-a4c6-5752-baf4-5f3c8f6d0f98
watched_lm = lm(@formula(regular ~ encour), sesame)

# ╔═╡ da40690d-1b36-566a-9c2a-e8d2612eb00f
begin
	fit_watched = fit_linreg(watched_lm)
	post_watched = linreg_df(watched_lm, fit_watched)
	compare_estimates(watched_lm, post_watched; label="dhmc")
end

# ╔═╡ e4e6efee-da85-599b-9a23-1efc44875af3
score_lm = lm(@formula(postlet ~ encour), sesame)

# ╔═╡ fa0a9e51-a621-5c09-a03f-0782e17602d5
begin
	fit_score = fit_linreg(score_lm)
	post_score = linreg_df(score_lm, fit_score)
	compare_estimates(score_lm, post_score; label="dhmc")
end

# ╔═╡ c84917f9-2efe-5d77-8d00-fb55dc2bef60
md"The instrumental variables estimate, also called the Wald estimate, is the ratio of the two effects. The two regressions are fitted separately, so their draws can't be combined into an interval; section 10.6 has a model for both."

# ╔═╡ e77ec879-390a-5697-bdb5-0a19350b1650
(least_squares=coef(score_lm)[2] / coef(watched_lm)[2], dhmc=mean(post_score[!, "b.1"]) / mean(post_watched[!, "b.1"]))

# ╔═╡ bf76839a-58e7-516a-b46e-7f6a79887f11
md"### 10.6 Instrumental variables in a regression framework."

# ╔═╡ e29ac201-dea5-54d8-8ee2-ccbecb14bea4
md" ##### Two-stage least squares: the second regression has the predicted values of the first as predictor. Its coefficient is the Wald estimate, but its standard error is not correct, because the residuals should be computed with `regular` and not with its predicted value. The covariates enter both regressions."

# ╔═╡ 52e02f59-fdda-5c68-9a44-2a8c7f0e3266
# Two-stage least squares, without and with adjusted standard error, as in `10.6_IV in a regression framework.R`
function two_stage(first_stage, second_stage, data)
	data = copy(data)
	data.watched_hat = predict(lm(first_stage, data))
	m = lm(second_stage, data)
	k = findfirst(==("watched_hat"), coefnames(m))
	X = copy(modelmatrix(m))
	X[:, k] = data.regular
	se = stderror(m)[k]
	residual_sd = sqrt(deviance(m) / dof_residual(m))
	(estimate=coef(m)[k], se_second_stage=se, se_adjusted=se * std(data.postlet .- X * coef(m)) / residual_sd)
end

# ╔═╡ 4bcd47fc-01df-5b94-aa8c-3dc8ba49eb79
begin
	sesame.site_f = string.(sesame.site)
	iv_simple = two_stage(@formula(regular ~ encour), @formula(postlet ~ watched_hat), sesame)
end

# ╔═╡ b071e9ca-0adb-5eef-a326-207e98d61188
iv_adjusted = two_stage(@formula(regular ~ encour + prelet + site_f + setting),
	@formula(postlet ~ watched_hat + prelet + site_f + setting), sesame)

# ╔═╡ ea7bd772-ea0d-548a-9e36-3bbe899bde8e
md" ##### Both equations in one model. The errors of `watched` and `y` have correlation `rho`: children who watch without encouragement may differ in other ways too. The second equation is written as the distribution of `y` given `watched` and the error of the first equation. `b_watched` is the effect of watching. This takes the place of `tsls` in the script."

# ╔═╡ 534b443a-d5b0-5b28-885e-900351b22a22
iv_stan = "
data {
	int<lower=1> N;
	int<lower=0> K;       // number of covariates
	matrix[N, K] X;       // standardized covariates
	vector[N] encouraged;
	vector[N] watched;
	vector[N] y;
}
parameters {
	real a_watched;
	real b_encouraged;
	vector[K] g_watched;
	real<lower=0> sigma_watched;
	real a;
	real b_watched;
	vector[K] g;
	real<lower=0> sigma;
	real<lower=-1, upper=1> rho;
}
model {
	vector[N] error_watched = watched - (a_watched + b_encouraged * encouraged + X * g_watched);
	error_watched ~ normal(0, sigma_watched);
	y ~ normal(a + b_watched * watched + X * g + rho * sigma / sigma_watched * error_watched,
		sigma * sqrt(1 - square(rho)));
}";

# ╔═╡ 08edf328-c91e-5d70-bce8-360b0d75cb76
begin
	struct InstrumentalVariables
		X::Matrix{Float64}
		encouraged::Vector{Float64}
		watched::Vector{Float64}
		y::Vector{Float64}
	end

	function (m::InstrumentalVariables)(θ)
		(; a_watched, b_encouraged, g_watched, sigma_watched, a, b_watched, g, sigma, rho) = θ
		error_watched = m.watched .- (a_watched .+ b_encouraged .* m.encouraged .+ m.X * g_watched)
		mu = a .+ b_watched .* m.watched .+ m.X * g .+ rho * sigma / sigma_watched .* error_watched
		sum(logpdf.(Normal.(0, sigma_watched), error_watched)) +
			sum(logpdf.(Normal.(mu, sigma * sqrt(1 - rho^2)), m.y))
	end
end

# ╔═╡ 77412189-acf4-55b7-b61c-36ba427e63f6
t_iv(K) = as((a_watched=asℝ, b_encouraged=asℝ, g_watched=as(Vector, K), sigma_watched=asℝ₊,
	a=asℝ, b_watched=asℝ, g=as(Vector, K), sigma=asℝ₊, rho=as_interval(-1, 1)))

# ╔═╡ a648edbc-8ebf-5ca3-becd-c1e76f8c8976
fit_iv(X) = dhmc_sample(InstrumentalVariables(X, sesame.encour, sesame.regular, sesame.postlet), t_iv(size(X, 2)); ad=:ReverseDiff)

# ╔═╡ 35e3b659-5060-59cc-994b-8108e1657340
begin
	fit_iv_simple = fit_iv(zeros(nrow(sesame), 0))
	post_iv_simple = posterior_df(fit_iv_simple)
	model_summary(post_iv_simple, [:a_watched, :b_encouraged, :a, :b_watched, :sigma, :rho])
end

# ╔═╡ adaaa781-220a-5e2a-a361-e4cbd140415b
begin
	covariates = modelmatrix(lm(@formula(postlet ~ prelet + site_f + setting), sesame))[:, 2:end]
	covariates = (covariates .- mean(covariates; dims=1)) ./ std(covariates; dims=1)
	fit_iv_adjusted = fit_iv(covariates)
	post_iv_adjusted = posterior_df(fit_iv_adjusted)
	model_summary(post_iv_adjusted, [:a_watched, :b_encouraged, :a, :b_watched, :sigma, :rho])
end

# ╔═╡ 4878fb20-268c-5830-8d65-315f3078da64
md" ##### The effect of watching on the letter recognition score, with both methods:"

# ╔═╡ b06e44a1-dc8d-57e2-b5e4-60815d3265e4
DataFrame(model=["without covariates", "with covariates"],
	two_stage=round.([iv_simple.estimate, iv_adjusted.estimate]; digits=1),
	se_adjusted=round.([iv_simple.se_adjusted, iv_adjusted.se_adjusted]; digits=1),
	dhmc_mean=round.([mean(post_iv_simple.b_watched), mean(post_iv_adjusted.b_watched)]; digits=1),
	dhmc_sd=round.([std(post_iv_simple.b_watched), std(post_iv_adjusted.b_watched)]; digits=1))



# ╔═╡ 5f22e4b1-8565-53f2-a002-c854a8b30f2b
md" ### Comparison with Stan."

# ╔═╡ 978b18c4-3f7b-5db1-be68-b4eecafaaf03
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ 2314d238-aee0-5d5a-9b51-e8a984d3b9a8
stan_results = if compare_stan
	regression_data(m, y) = (N=size(modelmatrix(m), 1), K=size(modelmatrix(m), 2) - 1, X=modelmatrix(m)[:, 2:end], y=y)
	# `theta` is left out: its sign depends on the QR decomposition
	ps = compare_with_stan("propensity score", logit_stan, regression_data(ps_lm, Int.(response(ps_lm))), post_ps; params=[:a, :b])
	sm = StanModel("linreg", linreg_stan)
	fits = ["all children" => (all_lm, post_all), "matched children" => (matched_lm, post_matched),
		"ideology, near 0.5" => (rd_near_lm, post_rd_near), "ideology, all" => (rd_all_lm, post_rd_all),
		"ideology, interaction" => (rd_inter_lm, post_rd_inter), "ideology, z" => (rd_z_lm, post_rd_z),
		"watched ~ encouraged" => (watched_lm, post_watched), "score ~ encouraged" => (score_lm, post_score)]
	linreg_results = [compare_with_stan(name, sm, regression_data(m, response(m)), post; params=[:a, :b, :sigma])
		for (name, (m, post)) in fits]
	iv_data(X) = (N=nrow(sesame), K=size(X, 2), X=X, encouraged=Float64.(sesame.encour),
		watched=Float64.(sesame.regular), y=Float64.(sesame.postlet))
	iv_1 = compare_with_stan("instrumental variables", iv_stan, iv_data(zeros(nrow(sesame), 0)), post_iv_simple;
		params=[:a_watched, :b_encouraged, :sigma_watched, :a, :b_watched, :sigma, :rho])
	iv_2 = compare_with_stan("instrumental variables, covariates", iv_1.model, iv_data(covariates), post_iv_adjusted)
	[ps; linreg_results; iv_1; iv_2]
end;

# ╔═╡ e8d6b2b1-b790-5474-acf4-93c53e5ae338
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ 620267cf-2044-54de-ab38-28890450b116
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ 24b1f344-bd67-5cee-9334-00f5597953ae
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─6595ea31-6493-5e8a-b6d1-0a4dd0940ded
# ╟─c9429019-4700-5dfc-a53f-0f8fef026839
# ╠═cb9b548b-bb69-533e-9663-f8c433311ffa
# ╟─8465edf0-ac0a-579e-94ea-d84231228d59
# ╠═267aa799-f0da-5604-a89f-f505247c8e63
# ╠═f4dca6cf-720a-5ad6-81c1-c7a6698d9696
# ╠═2ab91ed7-ed9c-5b0a-836e-49bb73a4f5de
# ╟─507df1a0-a4bb-5dac-b7c5-3350c1db2e2e
# ╠═b477e8e6-92af-5121-bffc-ddd584680563
# ╠═4b9436a8-4312-56ad-a78b-631d72f30215
# ╟─3f6dfc6a-8a48-5275-b3a3-194876aa6c88
# ╟─db172868-4c05-5ea4-9cda-a76e73163eb7
# ╠═d0c17dc3-f057-5d53-8384-80db458444b3
# ╠═da947feb-2bc2-51e3-ba3d-f474a6ab9936
# ╠═d6f008cf-bb35-5857-b9a2-96600cd09655
# ╠═0edaa7c8-eb1c-5d93-a5d8-3d37bd0478a6
# ╠═60ddfa3e-6e56-55d7-b7cd-3f9ac710979c
# ╠═6568da37-37d7-5e5e-b217-e7c554107f19
# ╠═6e5e0448-7f15-5887-8a62-13de6ee93cd0
# ╠═b0f9434c-23d2-5b8e-a5df-15f5d3c63a13
# ╠═72f7d3cb-5779-5538-a73a-8eb9eaa6299c
# ╠═c0a90852-d6fe-5754-9358-f565672a624c
# ╟─4c1dcb1d-f068-59f7-8bba-70414e86337b
# ╟─66b2559a-e5e1-5c68-bc7b-1ce38df6e4de
# ╠═2651d31c-741b-5d9d-9f21-e20b521ed050
# ╟─312fc38d-59a4-55e7-9926-51653ed0f2a5
# ╠═712c7dfb-19fb-53b4-b663-9be3925dfb7e
# ╠═9ed168ca-9824-5707-9628-6d1dfd4fa4c1
# ╠═2b5b6661-108d-553f-9415-90631e0b9b1c
# ╠═4cf8c08c-bed2-5bf4-8a73-64eecfebe591
# ╠═4a5660fa-56e0-5c0c-888b-f391272ce6cf
# ╟─86c05cde-22c6-5612-ae4c-51b45e83b0f7
# ╠═50881959-97c1-5aa0-8978-ae309d0efb7a
# ╟─44d71276-4b1c-5a7f-8aee-85d963fd69a0
# ╠═05e239e0-7ea9-556d-a219-35ff9026a1a9
# ╟─9fc6629b-1a28-58ca-ad9e-f845ade07b91
# ╠═969b603e-73de-569c-a191-f0ba8de33ddc
# ╠═d239acc6-faba-5ceb-9b40-2573b9303feb
# ╠═42830d36-5ace-5bac-84eb-f025c28784fc
# ╠═95982c7b-af15-5bf2-b780-684e7e9bc39c
# ╠═e5e78545-52c0-50e0-9ba2-fa537175b95f
# ╟─0c62401b-4448-5812-98b2-aaa13576be15
# ╟─ae5e470a-92b9-559e-8aa9-5ad31c6dcfc4
# ╠═a31b8fd4-cae4-5287-9524-8d399ca6fe19
# ╠═1226ae95-6e4c-5f82-8d1e-9b4bd0640dd9
# ╟─16e4f74b-fb92-51cd-9d41-9dc4a0e6ffe2
# ╠═16f5216e-fb56-5fbc-8c92-e68e80969f7c
# ╟─fa1a67c6-688f-5f8e-8dac-0cf2e3f57a7a
# ╠═e5640906-4443-50f5-93c2-7e3c69491d5b
# ╠═82198c30-7dee-5e51-bdd6-9ebd03c8896d
# ╟─45a62233-27e2-585d-a69f-80995c2e1906
# ╠═38a8aafc-1a1d-5517-bcb3-99380b4d2f3c
# ╠═d01f7596-7c5a-5925-a611-e842448d7f6f
# ╟─9ef70c9a-fee1-5530-844c-ee2fa9b6a88a
# ╠═df59b91a-28e6-59ea-959e-e7cd1bbd93a0
# ╠═0e1cc288-ec09-5a49-8cbb-1956c2dbbfd6
# ╟─a0f64956-d3e8-56a8-b5ea-ede7bd045e33
# ╠═20fd605d-3e13-5e9a-bd18-828ddbea67fd
# ╠═ee4f8c66-939f-5f67-9fff-37fdd135a835
# ╟─35877bf0-2c5f-514b-b4a8-634cdbb76f92
# ╠═78daf1a3-7bc4-5963-8eb6-1efa9233d1ad
# ╟─b2f5f33f-523b-56b2-9687-bfa43b302bd1
# ╟─897a2369-ce6f-5d8b-826c-5bfdb85aaf1e
# ╠═15fff0f1-48d0-51a0-9219-0bedc6d059f3
# ╟─aee86eee-10d6-5461-af1c-0f4c2e3a2983
# ╠═50c2cb68-a4c6-5752-baf4-5f3c8f6d0f98
# ╠═da40690d-1b36-566a-9c2a-e8d2612eb00f
# ╠═e4e6efee-da85-599b-9a23-1efc44875af3
# ╠═fa0a9e51-a621-5c09-a03f-0782e17602d5
# ╟─c84917f9-2efe-5d77-8d00-fb55dc2bef60
# ╠═e77ec879-390a-5697-bdb5-0a19350b1650
# ╟─bf76839a-58e7-516a-b46e-7f6a79887f11
# ╟─e29ac201-dea5-54d8-8ee2-ccbecb14bea4
# ╠═52e02f59-fdda-5c68-9a44-2a8c7f0e3266
# ╠═4bcd47fc-01df-5b94-aa8c-3dc8ba49eb79
# ╠═b071e9ca-0adb-5eef-a326-207e98d61188
# ╟─ea7bd772-ea0d-548a-9e36-3bbe899bde8e
# ╠═534b443a-d5b0-5b28-885e-900351b22a22
# ╠═08edf328-c91e-5d70-bce8-360b0d75cb76
# ╠═77412189-acf4-55b7-b61c-36ba427e63f6
# ╠═a648edbc-8ebf-5ca3-becd-c1e76f8c8976
# ╠═35e3b659-5060-59cc-994b-8108e1657340
# ╠═adaaa781-220a-5e2a-a361-e4cbd140415b
# ╟─4878fb20-268c-5830-8d65-315f3078da64
# ╠═b06e44a1-dc8d-57e2-b5e4-60815d3265e4
# ╟─5f22e4b1-8565-53f2-a002-c854a8b30f2b
# ╟─978b18c4-3f7b-5db1-be68-b4eecafaaf03
# ╠═2314d238-aee0-5d5a-9b51-e8a984d3b9a8
# ╠═e8d6b2b1-b790-5474-acf4-93c53e5ae338
# ╟─620267cf-2044-54de-ab38-28890450b116
# ╠═24b1f344-bd67-5cee-9334-00f5597953ae
