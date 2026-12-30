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
md"## 04-Linear regression: before and after fitting."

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

# ╔═╡ 90437765-2943-5c0d-9cc4-686d949e4fa5
md"""
This is the DynamicHMC version of the chapter 4 notebook in ARMCmdStanPluto.jl. Below each Stan program is its translation: a struct with the data, a method that returns the log density, and a transformation with the constraints of the parameters.

The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation.
"""

# ╔═╡ fc7ee8b4-02ca-5bd5-bb47-c5e3c5b9a9bb
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ fc318f64-7edc-55c7-be0a-35d06ad7f7dc
if compare_stan
	using CmdStan
end

# ╔═╡ 0391fc17-09b7-47d7-b799-6dc6de13e82b
md"### 4.1 Linear transformations."

# ╔═╡ 7c5fee1e-f422-4f02-8b5f-94e8d92e6e6d
begin
	earnings = CSV.read(arm_datadir("earnings", "heights.csv"), DataFrame)
	filter!(e -> !(e.earn == "NA"), earnings)
	earnings.earn = Meta.parse.(earnings.earn)
	earnings.height = Meta.parse.(earnings.height)
	# As in `4.1_Linear transformations.R`: only people with earnings above zero
	filter!(e -> e.earn > 0, earnings)
	earnings
end

# ╔═╡ b4b29300-aded-436a-9a45-c3393549a36e
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="earn ~ height", xlabel="Height", ylabel="Earnings")
	scatter!(earnings.height, Array(earnings.earn))
	f
end

# ╔═╡ 8825b7c3-e88d-463a-bd99-d6d7665dad3c
earnings_stan = "
data {
	int N;
	vector[N] h;
	vector[N] e;
}
transformed data {
	real h_mean = mean(h);
}
parameters {
	real a_c; // intercept at the mean of h, which makes sampling easier
	real b;
	real<lower=0> sigma;
}
model {
	// No explicit priors: flat, as in the book's least squares fit
	e ~ normal(a_c + b * (h - h_mean), sigma);
}
generated quantities {
	real a = a_c - b * h_mean;
}";

# ╔═╡ d8814455-faec-56a1-8eac-79c076ec570a
begin
	struct Earnings
		h::Vector{Float64}
		e::Vector{Float64}
	end

	function (m::Earnings)(θ)
		(; a_c, b, sigma) = θ
		h_mean = mean(m.h)
		sum(logpdf.(Normal.(a_c .+ b .* (m.h .- h_mean), sigma), m.e))
	end
end

# ╔═╡ dfc77504-80b7-5459-a831-f48554811aa8
t_earnings = as((a_c=asℝ, b=asℝ, sigma=asℝ₊))

# ╔═╡ c47421ca-abe8-4801-9764-80c6c369bf00
begin
	earnings_fit = dhmc_sample(Earnings(earnings.height, earnings.earn), t_earnings)
	dhmc_summary(earnings_fit)
end

# ╔═╡ 6e003acc-9e4e-4358-a782-8f0948cecba3
# With `a`, the generated quantity of the Stan program
post_earnings = posterior_df(θ -> (; a=θ.a_c - θ.b * mean(earnings.height)), earnings_fit)

# ╔═╡ 3c6f88c8-5073-4547-a17f-661caf625379
ms_earnings = model_summary(post_earnings, [:a, :b, :sigma])

# ╔═╡ d044755e-b385-4a3c-8c79-1c22db71d785
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="earn ~ height", xlabel="Height", ylabel="Earnings")
	scatter!(earnings.height, Array(earnings.earn))
	x = 57:0.1:78
	for i in 1:100:4000
		lines!(x, post_earnings.a[i] .+ post_earnings.b[i] .* x; color=:gray)
	end
	lines!(x, summary_value(ms_earnings, :a, :mean) .+ summary_value(ms_earnings, :b, :mean) .* x)
	ax = Axis(f[1, 2]; title="earn ~ height", xlabel="Height", ylabel="Earnings")
	scatter!(earnings.height, Array(earnings.earn))
	x = 0:0.1:78
	for i in 1:100:4000
		lines!(x, post_earnings.a[i] .+ post_earnings.b[i] .* x; color=:gray)
	end
	lines!(x, summary_value(ms_earnings, :a, :mean) .+ summary_value(ms_earnings, :b, :mean) .* x)
	f
end

# ╔═╡ 2fc9dddd-5543-42bd-9553-e5ed4ebdd91a
scale_df_cols!(earnings, [:height, :earn])

# ╔═╡ 629839d7-afc7-4f4f-9173-c0b632a361d5
begin
	earnings_s_fit = dhmc_sample(Earnings(earnings.height_s, earnings.earn_s), t_earnings)
	dhmc_summary(earnings_s_fit)
end

# ╔═╡ 007eaa98-dfbc-4ef5-92dd-3d32a9a76f08
begin
	post_earnings_s = posterior_df(θ -> (; a=θ.a_c - θ.b * mean(earnings.height_s)), earnings_s_fit)
	ms_earnings_s = model_summary(post_earnings_s, [:a, :b, :sigma])
end

# ╔═╡ aa647432-2b23-4b6f-9679-c276d0f1cca5
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Regression on standardized values")
	scatter!(earnings.height_s, Array(earnings.earn_s))
	x = -3:0.1:3
	for i in 1:100:4000
		lines!(x, post_earnings_s.a[i] .+ post_earnings_s.b[i] .* x; color=:gray)
	end
	lines!(x, summary_value(ms_earnings_s, :a, :mean) .+ summary_value(ms_earnings_s, :b, :mean) .* x)

	x_scale_factor = [mu * std(earnings.height) + mean(earnings.height) for mu in -3:3:3]
	xtick_labels = string.(round.(x_scale_factor, digits=1))
	y_scale_factor = [mu * std(earnings.earn) + mean(earnings.earn) for mu in -2:2:6]
	ytick_labels = string.(round.(y_scale_factor, digits=1))

	ax = Axis(f[1, 2]; title="Regression on standardized values\n(rescaled tick labels)",
		xticks=(-3:3:3, xtick_labels), yticks=(-2:2:6, ytick_labels))
	scatter!(earnings.height_s, Array(earnings.earn_s))
	x = -3:0.1:3
	for i in 1:100:4000
		lines!(x, post_earnings_s.a[i] .+ post_earnings_s.b[i] .* x; color=:gray)
	end
	lines!(x, summary_value(ms_earnings_s, :a, :mean) .+ summary_value(ms_earnings_s, :b, :mean) .* x)
	f
end

# ╔═╡ a3e51d29-1fcf-582a-bebc-c137e65bb491
md"### 4.2 Centering and standardizing."

# ╔═╡ f5f25f74-1025-562a-ae25-9a2721c8a090
md"""
The R script fits the interaction of chapter 3 four times: with the original predictors, centered, with conventional centering points, and standardized by subtracting the mean and dividing by two standard deviations. The fit is the same each time (compare the residual standard deviations); only the meaning of the coefficients changes.

This Stan program is used for the linear regressions in the rest of the notebook. The predictors enter as the matrix `X`, and `Q` and `R_inv` are its QR decomposition. That only makes the sampling faster: `a` and `b` are the intercept and the coefficients of the original predictors. There are no explicit priors, so all parameters have flat priors.
"""

# ╔═╡ 79cf1e18-e3cc-5dc2-96a4-0649ee2a3450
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

# ╔═╡ 6fe9f28b-c2e4-5c30-b11c-a4720afe674d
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

# ╔═╡ 0fd1ee08-9a9d-5bbf-b0f7-468b74be67bb
t_linreg(K) = as((a_c=asℝ, theta=as(Vector, K), sigma=asℝ₊))

# ╔═╡ b4aaa3d4-21fb-52d4-8621-4e7f4225defc
# Sample the model of a least squares fit, with the same predictors and outcome.
# ReverseDiff is faster than the default ForwardDiff for this model.
function fit_linreg(m)
	X = modelmatrix(m)[:, 2:end]
	dhmc_sample(LinReg(response(m), X), t_linreg(size(X, 2)); ad=:ReverseDiff)
end

# ╔═╡ 019705f5-46ce-55bd-b76f-9d72dfea2124
# The draws with `b` and `a`, the generated quantities of the Stan program
function linreg_df(m, fit)
	(; R_inv, x_mean) = LinReg(response(m), modelmatrix(m)[:, 2:end])
	posterior_df(fit) do θ
		b = R_inv * θ.theta
		(; b, a=θ.a_c - dot(x_mean, b))
	end
end

# ╔═╡ 4b5c9c4b-fc7f-5bfb-834e-f4b16c4a4752
begin
	kidiq = CSV.read(arm_datadir("KidIQ", "kidiq.csv"), DataFrame)
	center(x) = x .- mean(x)
	standardize2(x) = (x .- mean(x)) ./ 2std(x)
	kidiq.c_mom_hs = center(kidiq.mom_hs)
	kidiq.c_mom_iq = center(kidiq.mom_iq)
	kidiq.c2_mom_hs = kidiq.mom_hs .- 0.5
	kidiq.c2_mom_iq = kidiq.mom_iq .- 100
	kidiq.z_mom_hs = standardize2(kidiq.mom_hs)
	kidiq.z_mom_iq = standardize2(kidiq.mom_iq)
	kidiq
end

# ╔═╡ 1517b5eb-80fb-5825-8d09-fe070bc850b9
md"The original predictors. The coefficient of `mom_hs` is the difference for children whose mother has an IQ of 0."

# ╔═╡ fc5e918c-3f2d-594e-bd22-9c8936bd9172
kid_lm = lm(@formula(kid_score ~ mom_hs + mom_iq + mom_hs & mom_iq), kidiq)

# ╔═╡ 099d83a0-b5c9-51a6-9f91-154cc8bfed98
begin
	fit_kid = fit_linreg(kid_lm)
	post_kid = linreg_df(kid_lm, fit_kid)
	compare_estimates(kid_lm, post_kid; label="dhmc")
end

# ╔═╡ 9c4328d0-6d34-5e6a-86fd-f25f54ad761d
md"Centered at the mean. The main effects are now the average predictive difference of each input, with the other input at its average."

# ╔═╡ 7df9597c-1be0-5c46-a65f-8e7e8123a768
kid_c_lm = lm(@formula(kid_score ~ c_mom_hs + c_mom_iq + c_mom_hs & c_mom_iq), kidiq)

# ╔═╡ 4f906906-af80-59e9-a664-8b36d539410d
begin
	fit_kid_c = fit_linreg(kid_c_lm)
	post_kid_c = linreg_df(kid_c_lm, fit_kid_c)
	compare_estimates(kid_c_lm, post_kid_c; label="dhmc")
end

# ╔═╡ 3192ae68-fd02-5b25-8875-52cd965c166b
md"Centered at 0.5 and 100. The intercept is the prediction halfway between the two education groups, at an IQ of 100."

# ╔═╡ 74b43e39-f4bc-5848-861f-d2556c7578ab
kid_c2_lm = lm(@formula(kid_score ~ c2_mom_hs + c2_mom_iq + c2_mom_hs & c2_mom_iq), kidiq)

# ╔═╡ 564467a0-4bfd-5552-a0d2-42c83545d31d
begin
	fit_kid_c2 = fit_linreg(kid_c2_lm)
	post_kid_c2 = linreg_df(kid_c2_lm, fit_kid_c2)
	compare_estimates(kid_c2_lm, post_kid_c2; label="dhmc")
end

# ╔═╡ 86255ada-66e0-502e-a73a-c0f833514d7d
md"Divided by two standard deviations, which makes the coefficient of `mom_iq` comparable with that of the binary `mom_hs`."

# ╔═╡ fa2ff616-2b21-54cb-9da7-47e235ff1c9c
kid_z_lm = lm(@formula(kid_score ~ z_mom_hs + z_mom_iq + z_mom_hs & z_mom_iq), kidiq)

# ╔═╡ 8c722e80-a6c4-5f6d-a180-171bb187bc10
begin
	fit_kid_z = fit_linreg(kid_z_lm)
	post_kid_z = linreg_df(kid_z_lm, fit_kid_z)
	compare_estimates(kid_z_lm, post_kid_z; label="dhmc")
end

# ╔═╡ 6cc3e4aa-e829-578b-9b28-f738aef5a5f0
[round(sqrt(deviance(m) / dof_residual(m)); digits=3) for m in (kid_lm, kid_c_lm, kid_c2_lm, kid_z_lm)]

# ╔═╡ f732f098-a61a-5322-b9d4-8fba0eb7ef02
md"### 4.3 Correlation and regression to the mean."

# ╔═╡ 3eff26ce-1064-598a-8521-9dab9fb215f6
md"There is no R script for this section. This is the idea of figure 4.2, with simulated data: the principal component line goes through the middle of the cloud of points, but the regression line is the better prediction of `y` from `x`. It is flatter: its slope is the correlation, since both variables have standard deviation 1."

# ╔═╡ f8a11523-7a74-5d0d-9e58-748bca326e32
let
	Random.seed!(43)
	rho = 0.5
	x = randn(1000)
	y = rho .* x .+ sqrt(1 - rho^2) .* randn(1000)
	f = Figure(; size=(1000, 500))
	for (i, (title, slope)) in enumerate(["Principal component line" => 1.0, "Regression line of y on x" => rho])
		ax = Axis(f[1, i]; title, aspect=1, limits=(-4, 4, -4, 4), xlabel="x", ylabel="y")
		scatter!(ax, x, y; color=:gray, markersize=4)
		lines!(ax, [-4, 4], slope .* [-4, 4]; color=:darkred, linewidth=2)
	end
	f
end

# ╔═╡ 114451e8-dc20-5ff4-8a1f-765d98fd2e10
md"### 4.4 Logarithmic transformations."

# ╔═╡ 368bdcc8-2483-5e44-9a1e-26eea6f1cd29
begin
	earn_log = DataFrame(earn=Float64.(earnings.earn), height=Float64.(earnings.height), male=2 .- earnings.sex)
	earn_log.log_earn = log.(earn_log.earn)
	earn_log.log10_earn = log10.(earn_log.earn)
	earn_log.z_height = (earn_log.height .- mean(earn_log.height)) ./ std(earn_log.height)
	earn_log.log_height = log.(earn_log.height)
	earn_log
end

# ╔═╡ 99129de6-d8ca-5211-8b8e-cb3edd716f20
log1_lm = lm(@formula(log_earn ~ height), earn_log)

# ╔═╡ 8160c8fd-ed5c-5c20-a65d-d2495b288bf9
begin
	fit_log1 = fit_linreg(log1_lm)
	post_log1 = linreg_df(log1_lm, fit_log1)
	compare_estimates(log1_lm, post_log1; label="dhmc")
end

# ╔═╡ 80fc43eb-79ac-5a5c-95a1-1caba89b99c3
md" ###### Figure 4.3. The grey lines are 20 draws from the posterior distribution. On the original scale the lines are curved."

# ╔═╡ 7f528c31-8d41-5682-8ebd-27abfbbc205e
let
	Random.seed!(44)
	f = Figure(; size=default_figure_resolution)
	h = jitter.(earn_log.height, 0.2)
	a, b = mean(post_log1.a), mean(post_log1[!, "b.1"])
	ax1 = Axis(f[1, 1]; title="Log regression, plotted on log scale", xlabel="Height", ylabel="log(earnings)")
	ax2 = Axis(f[1, 2]; title="Log regression, plotted on original scale", xlabel="Height", ylabel="Earnings")
	for (ax, y, g) in ((ax1, earn_log.log_earn, identity), (ax2, earn_log.earn, exp))
		scatter!(ax, h, y; color=:black, markersize=4)
		for r in eachrow(post_log1[1:200:4000, :])
			lines!(ax, 57:0.5:77, x -> g(r.a + r["b.1"] * x); color=:lightgray)
		end
		lines!(ax, 57:0.5:77, x -> g(a + b * x); color=:darkred)
	end
	f
end

# ╔═╡ 593617b9-f750-5b0d-a734-eb759b128558
md" ##### Logarithm to base 10. The coefficients are those of the natural logarithm divided by `log(10) = 2.3`."

# ╔═╡ 1e730a1a-032c-5210-a2e9-09e99291075f
log10_lm = lm(@formula(log10_earn ~ height), earn_log)

# ╔═╡ bbbaf43e-3d6c-51e8-9d52-1feb129cf695
begin
	fit_log10 = fit_linreg(log10_lm)
	post_log10 = linreg_df(log10_lm, fit_log10)
	compare_estimates(log10_lm, post_log10; label="dhmc")
end

# ╔═╡ 12451283-f428-5bb6-9f99-707d69d853c6
md" ##### Adding sex."

# ╔═╡ 1e8fd0c3-3405-5b54-9d76-a972e4132ef7
log2_lm = lm(@formula(log_earn ~ height + male), earn_log)

# ╔═╡ 696a4597-cbb3-5af5-9311-026e9b27efeb
begin
	fit_log2 = fit_linreg(log2_lm)
	post_log2 = linreg_df(log2_lm, fit_log2)
	compare_estimates(log2_lm, post_log2; label="dhmc")
end

# ╔═╡ e4b54e47-11b4-5e96-ba51-dc729d7257e4
md"The coefficient of `male` is a difference on the log scale: at the same height, men earn `exp(0.42) - 1`, about 50%, more than women."

# ╔═╡ d856c976-34ae-59b8-a224-8085f5aad8d6
(exp(mean(post_log2[!, "b.2"])) - 1, quantile(exp.(post_log2[!, "b.2"]) .- 1, [0.025, 0.975]))

# ╔═╡ 0799cfc9-639d-5519-a05d-d4875ed24ed0
md" ##### Including an interaction, first with the original and then with standardized height."

# ╔═╡ 600dbe07-d198-5993-86c2-797889846673
log3_lm = lm(@formula(log_earn ~ height + male + height & male), earn_log)

# ╔═╡ fdb97106-eb49-574e-895c-ac32b24165c9
begin
	fit_log3 = fit_linreg(log3_lm)
	post_log3 = linreg_df(log3_lm, fit_log3)
	compare_estimates(log3_lm, post_log3; label="dhmc")
end

# ╔═╡ 2019fb5b-8c51-5628-b9e9-1e167e8ff67d
log4_lm = lm(@formula(log_earn ~ z_height + male + z_height & male), earn_log)

# ╔═╡ 78a4573c-56c2-5dc7-a8f2-0c1256f19ec5
begin
	fit_log4 = fit_linreg(log4_lm)
	post_log4 = linreg_df(log4_lm, fit_log4)
	compare_estimates(log4_lm, post_log4; label="dhmc")
end

# ╔═╡ 3c6a7f7f-8da3-523b-9c2d-b2c20db9f6c3
md" ##### Log-log model: a height difference of 1% goes with a difference in earnings of `b.1` percent."

# ╔═╡ b0d138e0-d1c4-51fe-94bf-346c4490e8d4
log5_lm = lm(@formula(log_earn ~ log_height + male), earn_log)

# ╔═╡ 78259421-f3c1-5b71-bc20-410ad5a654d2
begin
	fit_log5 = fit_linreg(log5_lm)
	post_log5 = linreg_df(log5_lm, fit_log5)
	compare_estimates(log5_lm, post_log5; label="dhmc")
end

# ╔═╡ dc9fe0cd-17f3-57e4-a92e-7f10c5d47f45
md"### 4.5 Other transformations."

# ╔═╡ f21777ca-b659-56e8-ba2b-5129f1a0daeb
md"The mother's work status has four categories, so it enters as three indicators; the intercept is the average score in category 1."

# ╔═╡ 401ca93e-0027-5598-a2a2-136295443dd9
work_lm = lm(@formula(kid_score ~ mom_work), kidiq; contrasts=Dict(:mom_work => DummyCoding()))

# ╔═╡ c491e57e-b3e5-5a6d-8e18-86f9cd13e625
begin
	fit_work = fit_linreg(work_lm)
	post_work = linreg_df(work_lm, fit_work)
	compare_estimates(work_lm, post_work; label="dhmc")
end

# ╔═╡ 34015d0a-39e0-51a0-9541-ffa294530360
md"### 4.6 Building regression models for prediction: mesquite bushes."

# ╔═╡ 9d1d4488-5b2c-5551-b027-ec7f25531897
begin
	mesquite = CSV.read(arm_datadir("mesquite", "mesquite.csv"), DataFrame)
	mesquite.grp = Int.(mesquite.group .!= "MCD")
	mesquite.volume = mesquite.diam1 .* mesquite.diam2 .* mesquite.canht
	mesquite.area = mesquite.diam1 .* mesquite.diam2
	mesquite.shape = mesquite.diam1 ./ mesquite.diam2
	mesquite
end

# ╔═╡ f963ad95-247b-5a9c-b955-920765489554
describe(mesquite[:, [:leafwt, :diam1, :diam2, :canht, :totht, :dens, :grp]], :min, :q25, :median, :q75, :max, (x -> iqr(x)) => :iqr)

# ╔═╡ 0f36b946-a8db-54a5-8f33-74cc74bb20d7
md"The first model, on the original scale."

# ╔═╡ 2bf55dc8-0c92-5dd4-9514-846235fdc6f3
mes1_lm = lm(@formula(leafwt ~ diam1 + diam2 + canht + totht + dens + grp), mesquite)

# ╔═╡ 1e3337b1-25fe-5a70-85ce-6116ca1a1a9d
begin
	fit_mes1 = fit_linreg(mes1_lm)
	post_mes1 = linreg_df(mes1_lm, fit_mes1)
	compare_estimates(mes1_lm, post_mes1; label="dhmc")
end

# ╔═╡ 9b83a431-954d-59e5-84ba-9f6689f553d6
md"On the log scale, so that the effects multiply."

# ╔═╡ 7bd3f037-7949-5d89-b784-b66152d66a0d
mes2_lm = lm(@formula(log(leafwt) ~ log(diam1) + log(diam2) + log(canht) + log(totht) + log(dens) + grp), mesquite)

# ╔═╡ 93861307-45f7-5da1-898b-3148895a5888
begin
	fit_mes2 = fit_linreg(mes2_lm)
	post_mes2 = linreg_df(mes2_lm, fit_mes2)
	compare_estimates(mes2_lm, post_mes2; label="dhmc")
end

# ╔═╡ 3d04673e-28dc-5c24-a780-acce8f624ff1
md"Canopy volume only."

# ╔═╡ dae84557-770d-5777-9ed2-eb43d78641b1
mes3_lm = lm(@formula(log(leafwt) ~ log(volume)), mesquite)

# ╔═╡ 1068034f-e8b8-515f-b2cc-712ac6be1f08
begin
	fit_mes3 = fit_linreg(mes3_lm)
	post_mes3 = linreg_df(mes3_lm, fit_mes3)
	compare_estimates(mes3_lm, post_mes3; label="dhmc")
end

# ╔═╡ 4fc727f2-5716-5a1d-9d19-5583dd7cb0a8
md"Volume, area and shape: the same predictors as in the second model, combined in another way."

# ╔═╡ 8105413b-68a0-5dc2-9e9a-5679d4372f7e
mes4_lm = lm(@formula(log(leafwt) ~ log(volume) + log(area) + log(shape) + log(totht) + log(dens) + grp), mesquite)

# ╔═╡ 676d8db7-e5d3-5ce7-b91c-bafbdb7fa59b
begin
	fit_mes4 = fit_linreg(mes4_lm)
	post_mes4 = linreg_df(mes4_lm, fit_mes4)
	compare_estimates(mes4_lm, post_mes4; label="dhmc")
end

# ╔═╡ fb37d271-cdd6-55b0-873b-39b0cd53b09e
md"A simpler model."

# ╔═╡ 8c5a31f8-9522-59ce-96f5-c4c74064ab62
mes5_lm = lm(@formula(log(leafwt) ~ log(volume) + log(area) + grp), mesquite)

# ╔═╡ 68aa1563-2de2-506b-9dfb-0869ae8ce9a5
begin
	fit_mes5 = fit_linreg(mes5_lm)
	post_mes5 = linreg_df(mes5_lm, fit_mes5)
	compare_estimates(mes5_lm, post_mes5; label="dhmc")
end

# ╔═╡ 03f6bed3-16e0-5fcf-b643-62157b398f52
md"The last model leaves out only the density."

# ╔═╡ 8ba928ec-43ba-57ee-9ba3-a4a78390cb57
mes6_lm = lm(@formula(log(leafwt) ~ log(volume) + log(area) + log(shape) + log(totht) + grp), mesquite)

# ╔═╡ cc0c85ee-bf1b-511d-a50a-ff4cd379a5f7
begin
	fit_mes6 = fit_linreg(mes6_lm)
	post_mes6 = linreg_df(mes6_lm, fit_mes6)
	compare_estimates(mes6_lm, post_mes6; label="dhmc")
end

# ╔═╡ 32464602-d15b-511f-92e1-d83dcfd334ad
md"### 4.7 Fitting a series of regressions."

# ╔═╡ 8ce5eb94-ce2a-54b9-9275-2eb4ceb8fd71
md"Party identification (1 is strong Democrat, 7 strong Republican) is regressed on the same predictors in each presidential election year from 1972 to 2000. Respondents with a missing value are left out, as `lm` does in R."

# ╔═╡ aa012e93-0ace-5570-b7f9-ca869eee69e2
nes47 = let
	df = CSV.read(arm_datadir("nes", "nes.csv"), DataFrame; missingstring="NA")
	df = df[:, [:year, :partyid7, :real_ideo, :race_adj, :age_discrete, :educ1, :gender, :income]]
	dropmissing!(df[df.year .∈ Ref(1972:4:2000), :])
end

# ╔═╡ b8ffd2a4-d0d5-5b86-9b58-91fd7a6e0bf7
begin
	partyid_lm = Dict(yr => lm(
		@formula(partyid7 ~ real_ideo + race_adj + age_discrete + educ1 + gender + income),
		nes47[nes47.year .== yr, :]; contrasts=Dict(:age_discrete => DummyCoding())) for yr in 1972:4:2000)
	partyid_fits = Dict(yr => fit_linreg(m) for (yr, m) in partyid_lm)
	partyid_posts = Dict(yr => linreg_df(partyid_lm[yr], f) for (yr, f) in partyid_fits)
	compare_estimates(partyid_lm[2000], partyid_posts[2000]; label="dhmc")
end

# ╔═╡ 877dd510-c2f2-5b76-92f9-56a21991714b
md" ###### Figure 4.6. Posterior means with 50% intervals."

# ╔═╡ 8fbc13fc-c2b3-55be-bfbb-21d3834a5e71
let
	labels = ["Intercept", "Ideology", "Black", "Age 30-44", "Age 45-64", "Age 65 up", "Education", "Female", "Income"]
	pars = ["a"; ["b.$i" for i in 1:8]]
	years = 1972:4:2000
	f = Figure(; size=(1200, 550))
	for (k, (label, par)) in enumerate(zip(labels, pars))
		ax = Axis(f[fldmod1(k, 5)...]; title=label, xticks=[1972, 1986, 2000])
		draws = [partyid_posts[yr][!, par] for yr in years]
		hlines!(ax, 0; color=:gray, linestyle=:dash)
		rangebars!(ax, years, quantile.(draws, 0.25), quantile.(draws, 0.75); color=:black)
		scatter!(ax, years, mean.(draws); color=:black, markersize=7)
	end
	f
end



# ╔═╡ 8a6b143a-7871-53d2-9d1d-a85d78f68cb1
md" ### Comparison with Stan."

# ╔═╡ 79dc1dfa-a9d7-5750-9d97-a781e320ceed
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ acd849df-40b0-5fa8-afa1-6d8c4919f9c5
stan_results = if compare_stan
	earn_1 = compare_with_stan("earn ~ height", earnings_stan,
		(N=nrow(earnings), h=earnings.height, e=earnings.earn), post_earnings)
	earn_2 = compare_with_stan("earn ~ height, standardized", earn_1.model,
		(N=nrow(earnings), h=earnings.height_s, e=earnings.earn_s), post_earnings_s)
	# The other fits all use `linreg_stan`. `theta` is left out: its sign depends on the QR decomposition
	sm = StanModel("linreg", linreg_stan)
	fits = [
		"kid" => (kid_lm, post_kid),
		"kid_c" => (kid_c_lm, post_kid_c),
		"kid_c2" => (kid_c2_lm, post_kid_c2),
		"kid_z" => (kid_z_lm, post_kid_z),
		"log1" => (log1_lm, post_log1),
		"log10" => (log10_lm, post_log10),
		"log2" => (log2_lm, post_log2),
		"log3" => (log3_lm, post_log3),
		"log4" => (log4_lm, post_log4),
		"log5" => (log5_lm, post_log5),
		"work" => (work_lm, post_work),
		"mes1" => (mes1_lm, post_mes1),
		"mes2" => (mes2_lm, post_mes2),
		"mes3" => (mes3_lm, post_mes3),
		"mes4" => (mes4_lm, post_mes4),
		"mes5" => (mes5_lm, post_mes5),
		"mes6" => (mes6_lm, post_mes6),
		["partyid7, $yr" => (partyid_lm[yr], partyid_posts[yr]) for yr in 1972:4:2000]...]
	linreg_results = map(fits) do (name, (m, post))
		X = modelmatrix(m)[:, 2:end]
		compare_with_stan(name, sm, (N=size(X, 1), K=size(X, 2), X=X, y=response(m)), post; params=[:a, :b, :sigma])
	end
	[earn_1; earn_2; linreg_results]
end;

# ╔═╡ d4784655-b48d-5c63-b3ba-ecb8b35dbe90
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ 4a25c999-7e66-5ea3-bb6d-3fb651e4b4d4
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ a89047e2-e958-5d78-9533-a2cb4fdc3a95
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─eb7ea04a-da52-4e69-ac3e-87dc7f014652
# ╟─cf39df58-3371-4535-88e4-f3f6c0404500
# ╠═0616ece8-ccf8-4281-bfed-9c1192edf88e
# ╟─4755dab0-d228-41d3-934a-56f2863a5652
# ╠═5084b8f0-65ac-4704-b1fc-2a9008132bd7
# ╠═d7753cf6-7452-421a-a3ec-76e07646f808
# ╠═550371ad-d411-4e66-9d63-7329322c6ea1
# ╟─90437765-2943-5c0d-9cc4-686d949e4fa5
# ╠═fc7ee8b4-02ca-5bd5-bb47-c5e3c5b9a9bb
# ╠═fc318f64-7edc-55c7-be0a-35d06ad7f7dc
# ╟─0391fc17-09b7-47d7-b799-6dc6de13e82b
# ╠═7c5fee1e-f422-4f02-8b5f-94e8d92e6e6d
# ╠═b4b29300-aded-436a-9a45-c3393549a36e
# ╠═8825b7c3-e88d-463a-bd99-d6d7665dad3c
# ╠═d8814455-faec-56a1-8eac-79c076ec570a
# ╠═dfc77504-80b7-5459-a831-f48554811aa8
# ╠═c47421ca-abe8-4801-9764-80c6c369bf00
# ╠═6e003acc-9e4e-4358-a782-8f0948cecba3
# ╠═3c6f88c8-5073-4547-a17f-661caf625379
# ╠═d044755e-b385-4a3c-8c79-1c22db71d785
# ╠═2fc9dddd-5543-42bd-9553-e5ed4ebdd91a
# ╠═629839d7-afc7-4f4f-9173-c0b632a361d5
# ╠═007eaa98-dfbc-4ef5-92dd-3d32a9a76f08
# ╠═aa647432-2b23-4b6f-9679-c276d0f1cca5
# ╟─a3e51d29-1fcf-582a-bebc-c137e65bb491
# ╟─f5f25f74-1025-562a-ae25-9a2721c8a090
# ╠═79cf1e18-e3cc-5dc2-96a4-0649ee2a3450
# ╠═6fe9f28b-c2e4-5c30-b11c-a4720afe674d
# ╠═0fd1ee08-9a9d-5bbf-b0f7-468b74be67bb
# ╠═b4aaa3d4-21fb-52d4-8621-4e7f4225defc
# ╠═019705f5-46ce-55bd-b76f-9d72dfea2124
# ╠═4b5c9c4b-fc7f-5bfb-834e-f4b16c4a4752
# ╟─1517b5eb-80fb-5825-8d09-fe070bc850b9
# ╠═fc5e918c-3f2d-594e-bd22-9c8936bd9172
# ╠═099d83a0-b5c9-51a6-9f91-154cc8bfed98
# ╟─9c4328d0-6d34-5e6a-86fd-f25f54ad761d
# ╠═7df9597c-1be0-5c46-a65f-8e7e8123a768
# ╠═4f906906-af80-59e9-a664-8b36d539410d
# ╟─3192ae68-fd02-5b25-8875-52cd965c166b
# ╠═74b43e39-f4bc-5848-861f-d2556c7578ab
# ╠═564467a0-4bfd-5552-a0d2-42c83545d31d
# ╟─86255ada-66e0-502e-a73a-c0f833514d7d
# ╠═fa2ff616-2b21-54cb-9da7-47e235ff1c9c
# ╠═8c722e80-a6c4-5f6d-a180-171bb187bc10
# ╠═6cc3e4aa-e829-578b-9b28-f738aef5a5f0
# ╟─f732f098-a61a-5322-b9d4-8fba0eb7ef02
# ╟─3eff26ce-1064-598a-8521-9dab9fb215f6
# ╠═f8a11523-7a74-5d0d-9e58-748bca326e32
# ╟─114451e8-dc20-5ff4-8a1f-765d98fd2e10
# ╠═368bdcc8-2483-5e44-9a1e-26eea6f1cd29
# ╠═99129de6-d8ca-5211-8b8e-cb3edd716f20
# ╠═8160c8fd-ed5c-5c20-a65d-d2495b288bf9
# ╟─80fc43eb-79ac-5a5c-95a1-1caba89b99c3
# ╠═7f528c31-8d41-5682-8ebd-27abfbbc205e
# ╟─593617b9-f750-5b0d-a734-eb759b128558
# ╠═1e730a1a-032c-5210-a2e9-09e99291075f
# ╠═bbbaf43e-3d6c-51e8-9d52-1feb129cf695
# ╟─12451283-f428-5bb6-9f99-707d69d853c6
# ╠═1e8fd0c3-3405-5b54-9d76-a972e4132ef7
# ╠═696a4597-cbb3-5af5-9311-026e9b27efeb
# ╟─e4b54e47-11b4-5e96-ba51-dc729d7257e4
# ╠═d856c976-34ae-59b8-a224-8085f5aad8d6
# ╟─0799cfc9-639d-5519-a05d-d4875ed24ed0
# ╠═600dbe07-d198-5993-86c2-797889846673
# ╠═fdb97106-eb49-574e-895c-ac32b24165c9
# ╠═2019fb5b-8c51-5628-b9e9-1e167e8ff67d
# ╠═78a4573c-56c2-5dc7-a8f2-0c1256f19ec5
# ╟─3c6a7f7f-8da3-523b-9c2d-b2c20db9f6c3
# ╠═b0d138e0-d1c4-51fe-94bf-346c4490e8d4
# ╠═78259421-f3c1-5b71-bc20-410ad5a654d2
# ╟─dc9fe0cd-17f3-57e4-a92e-7f10c5d47f45
# ╟─f21777ca-b659-56e8-ba2b-5129f1a0daeb
# ╠═401ca93e-0027-5598-a2a2-136295443dd9
# ╠═c491e57e-b3e5-5a6d-8e18-86f9cd13e625
# ╟─34015d0a-39e0-51a0-9541-ffa294530360
# ╠═9d1d4488-5b2c-5551-b027-ec7f25531897
# ╠═f963ad95-247b-5a9c-b955-920765489554
# ╟─0f36b946-a8db-54a5-8f33-74cc74bb20d7
# ╠═2bf55dc8-0c92-5dd4-9514-846235fdc6f3
# ╠═1e3337b1-25fe-5a70-85ce-6116ca1a1a9d
# ╟─9b83a431-954d-59e5-84ba-9f6689f553d6
# ╠═7bd3f037-7949-5d89-b784-b66152d66a0d
# ╠═93861307-45f7-5da1-898b-3148895a5888
# ╟─3d04673e-28dc-5c24-a780-acce8f624ff1
# ╠═dae84557-770d-5777-9ed2-eb43d78641b1
# ╠═1068034f-e8b8-515f-b2cc-712ac6be1f08
# ╟─4fc727f2-5716-5a1d-9d19-5583dd7cb0a8
# ╠═8105413b-68a0-5dc2-9e9a-5679d4372f7e
# ╠═676d8db7-e5d3-5ce7-b91c-bafbdb7fa59b
# ╟─fb37d271-cdd6-55b0-873b-39b0cd53b09e
# ╠═8c5a31f8-9522-59ce-96f5-c4c74064ab62
# ╠═68aa1563-2de2-506b-9dfb-0869ae8ce9a5
# ╟─03f6bed3-16e0-5fcf-b643-62157b398f52
# ╠═8ba928ec-43ba-57ee-9ba3-a4a78390cb57
# ╠═cc0c85ee-bf1b-511d-a50a-ff4cd379a5f7
# ╟─32464602-d15b-511f-92e1-d83dcfd334ad
# ╟─8ce5eb94-ce2a-54b9-9275-2eb4ceb8fd71
# ╠═aa012e93-0ace-5570-b7f9-ca869eee69e2
# ╠═b8ffd2a4-d0d5-5b86-9b58-91fd7a6e0bf7
# ╟─877dd510-c2f2-5b76-92f9-56a21991714b
# ╠═8fbc13fc-c2b3-55be-bfbb-21d3834a5e71
# ╟─8a6b143a-7871-53d2-9d1d-a85d78f68cb1
# ╟─79dc1dfa-a9d7-5750-9d97-a781e320ceed
# ╠═acd849df-40b0-5fa8-afa1-6d8c4919f9c5
# ╠═d4784655-b48d-5c63-b3ba-ecb8b35dbe90
# ╟─4a25c999-7e66-5ea3-bb6d-3fb651e4b4d4
# ╠═a89047e2-e958-5d78-9533-a2cb4fdc3a95
