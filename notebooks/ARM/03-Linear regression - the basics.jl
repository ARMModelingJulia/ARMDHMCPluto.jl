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
md"## 03-Linear regression: the basics."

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

# ╔═╡ ab775479-20e1-5a97-81f2-17c6ae8f6567
md"""
This notebook follows the R scripts `3.1_One predictor.R` to `3.7_Prediction.R` and `Exercise 3.3b.R`. It is the DynamicHMC version of the chapter 3 notebook in ARMCmdStanPluto.jl.

The book fits these models by least squares (`lm`). Each model is fitted twice here: with `lm` from GLM.jl, which gives the same numbers as R, and with DynamicHMC.jl. Below each Stan program is its translation:

* a struct with the data;
* a method that returns the log density for a NamedTuple of parameters `θ`, as the `model` block does;
* a transformation with the constraints of the `parameters` block (`asℝ` for `real`, `asℝ₊` for `real<lower=0>`).

The models have no explicit priors, so all parameters have flat priors and the log density is the log likelihood. The posterior means and standard deviations should then be close to the least squares estimates and standard errors.
"""

# ╔═╡ eeb15ffb-8835-5557-9d61-d66633dc59cb
md"The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation."

# ╔═╡ 692bbd76-18e7-5f6e-9cd2-2e232383bc7c
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ e11c1e63-0b8f-5ded-97c6-0456da406dbe
if compare_stan
	using CmdStan
end

# ╔═╡ 6ed68b75-fa03-5d69-b8b4-45acf0d32834
# Least squares and DynamicHMC estimates side by side; `pars` in the order of the lm coefficients
function compare_with_lm(lmfit, post, pars)
    ms = model_summary(post, [pars; :sigma])
    DataFrame(
        parameter = ms.parameters,
        lm_estimate = round.([coef(lmfit); sqrt(deviance(lmfit) / dof_residual(lmfit))]; digits=3),
        lm_se = [round.(stderror(lmfit); digits=3); missing],
        dhmc_mean = ms.mean,
        dhmc_sd = ms.std)
end

# ╔═╡ 0391fc17-09b7-47d7-b799-6dc6de13e82b
md"### 3.1 One predictor."

# ╔═╡ d8d8694e-5f61-4ac6-81a3-c6bac32fbb60
kiddata = CSV.read(arm_datadir("KidIQ", "kidiq.csv"), DataFrame)

# ╔═╡ 9033c35e-14d4-4b02-a5bc-ebe5fefbb489
begin
	kiddata_nohs = kiddata[kiddata.mom_hs .== 0, :]
	kiddata_hs = kiddata[kiddata.mom_hs .== 1, :]
end;

# ╔═╡ 78da3c8a-5bf6-4bb8-9440-2b33ead5df9e
md" ##### Regression with a binary predictor."

# ╔═╡ 52cbc564-3cfd-4898-89cf-c8bd6a9431b3
hs_lm = lm(@formula(kid_score ~ mom_hs), kiddata)

# ╔═╡ 3d56fdb1-6a6e-46e6-ac10-4a9e085f8011
one_predictor_stan = "
data {
	int<lower=1> N;
	vector[N] y;
	vector[N] x;
}
parameters {
	real a;
	real b;
	real<lower=0> sigma;
}
model {
	y ~ normal(a + b * x, sigma);
}";

# ╔═╡ 7ff3f848-19b2-5b9e-8b92-041ec5856e8b
begin
	struct OnePredictor
		y::Vector{Float64}
		x::Vector{Float64}
	end

	function (m::OnePredictor)(θ)
		(; a, b, sigma) = θ
		sum(logpdf(Normal(a + b * m.x[i], sigma), m.y[i]) for i in eachindex(m.y))
	end
end

# ╔═╡ a7465167-c9e4-542d-9e0c-dfc678252235
t_one = as((a=asℝ, b=asℝ, sigma=asℝ₊))

# ╔═╡ eaf6313a-758b-4b52-b66f-6db68bbf0601
begin
	fit_hs = dhmc_sample(OnePredictor(kiddata.kid_score, kiddata.mom_hs), t_one)
	dhmc_summary(fit_hs)
end

# ╔═╡ cf87a014-0619-45e6-a9cf-6bbb81a5b512
post_hs = posterior_df(fit_hs)

# ╔═╡ 5145a75b-6f76-41bc-91e4-1762db5bccb3
compare_with_lm(hs_lm, post_hs, [:a, :b])

# ╔═╡ 503c871b-7e58-566d-ab6d-26f370da3c7b
md"The book reports `kid_score = 78 + 12 * mom_hs + error`. The two coefficients describe the averages of the two groups:"

# ╔═╡ 7dc910ab-aeef-53ae-b71f-e730f202008e
(no_hs=mean(kiddata_nohs.kid_score), hs=mean(kiddata_hs.kid_score))

# ╔═╡ bbdca064-b2d0-5bfa-bb3f-d858917a973c
# 0 becomes a value in (0, 0.05), 1 a value in (0.95, 1), as in the R scripts
jitter_binary(a, jitt=0.05) = a == 0 ? jitt * rand() : 1 - jitt * rand()

# ╔═╡ a7e8c1b9-3704-506a-87ab-97bfca8f12d4
md" ###### Figure 3.1. The grey lines are 20 draws from the posterior distribution."

# ╔═╡ 046c94ac-1493-406a-bafa-6dd87e5e5f78
let
	Random.seed!(31)
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="kid_score ~ mom_hs", xticks=[0, 1], yticks=20:40:140,
		xlabel="Mother completed high school", ylabel="Child test score")
	scatter!(jitter_binary.(kiddata.mom_hs), jitter.(kiddata.kid_score); color=:black, markersize=5)
	for r in eachrow(post_hs[1:200:4000, :])
		lines!([0, 1], [r.a, r.a + r.b]; color=:lightgray)
	end
	lines!([0, 1], cumsum(coef(hs_lm)); color=:darkred)
	f
end

# ╔═╡ 470ce91f-2049-408c-b396-e3da2699afc3
md" ##### Regression with a continuous predictor."

# ╔═╡ 480af2b5-f3c5-5bfe-a012-9fe56e6aa180
iq_lm = lm(@formula(kid_score ~ mom_iq), kiddata)

# ╔═╡ 064bfef3-ad33-4586-a5d5-2e3007744ca2
begin
	fit_iq = dhmc_sample(OnePredictor(kiddata.kid_score, kiddata.mom_iq), t_one)
	dhmc_summary(fit_iq)
end

# ╔═╡ 45dc9e7f-56bb-400b-8fab-f7b0f8dc131b
post_iq = posterior_df(fit_iq)

# ╔═╡ 2c5010b8-ffe3-495d-a67d-b1e311674654
compare_with_lm(iq_lm, post_iq, [:a, :b])

# ╔═╡ e21d9e4f-7a14-53ec-afe1-033ce4a71e0d
md"The book reports `kid_score = 26 + 0.6 * mom_iq + error`."

# ╔═╡ d8685a27-5d3d-5492-8b53-b4f2aa7ffa01
md" ###### Figure 3.2."

# ╔═╡ ae723d91-1ec0-42f9-98fd-e0a5a716dabb
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="kid_score ~ mom_iq", xticks=80:20:140, yticks=20:40:140,
		xlabel="Mother IQ score", ylabel="Child test score")
	scatter!(kiddata.mom_iq, kiddata.kid_score; color=:black, markersize=5)
	â, b̂ = mean(post_iq.a), mean(post_iq.b)
	lines!(70..140, x -> â + b̂ * x; color=:darkred)
	f
end

# ╔═╡ a27c6fb6-6f06-41f3-a05a-df0f7ded838d
md" ### 3.2 Regression with multiple predictors."

# ╔═╡ c98af998-0c73-469a-8d96-14f1405a5fdb
hs_iq_lm = lm(@formula(kid_score ~ mom_hs + mom_iq), kiddata)

# ╔═╡ 8a176895-38f7-5ae8-a0bf-05c34c444ddf
md"The generated quantity `y_new` is a prediction for one new child. It is used in section 3.7. In the translation it is not part of the model: it is computed from the draws."

# ╔═╡ 449c2a7c-fa52-41bb-8f64-0de1d669d070
hs_iq_stan = "
data {
	int<lower=1> N;
	vector[N] y;
	vector[N] hs;
	vector[N] iq;
	real hs_new;
	real iq_new;
}
parameters {
	real a;
	real b_hs;
	real b_iq;
	real<lower=0> sigma;
}
model {
	y ~ normal(a + b_hs * hs + b_iq * iq, sigma);
}
generated quantities {
	real y_new = normal_rng(a + b_hs * hs_new + b_iq * iq_new, sigma);
}";

# ╔═╡ d1f6270d-1fcf-5d50-93d7-c6eb3c6959cd
begin
	struct HsIq
		y::Vector{Float64}
		hs::Vector{Float64}
		iq::Vector{Float64}
	end

	function (m::HsIq)(θ)
		(; a, b_hs, b_iq, sigma) = θ
		sum(logpdf(Normal(a + b_hs * m.hs[i] + b_iq * m.iq[i], sigma), m.y[i]) for i in eachindex(m.y))
	end
end

# ╔═╡ 5ecfd465-15fa-5f35-a7a6-e33a2f577212
t_hs_iq = as((a=asℝ, b_hs=asℝ, b_iq=asℝ, sigma=asℝ₊))

# ╔═╡ ebca6cf2-da08-47be-8b0f-738718f3d4f5
begin
	fit_hs_iq = dhmc_sample(HsIq(kiddata.kid_score, kiddata.mom_hs, kiddata.mom_iq), t_hs_iq)
	dhmc_summary(fit_hs_iq)
end

# ╔═╡ c4902fa7-0d87-4478-b8ba-64d5e2bf3c31
begin
	post_hs_iq = posterior_df(fit_hs_iq)
	# y_new, for a mother who finished high school (hs = 1) and has an IQ of 100
	post_hs_iq.y_new = rand.(Normal.(post_hs_iq.a .+ post_hs_iq.b_hs * 1 .+ post_hs_iq.b_iq * 100, post_hs_iq.sigma))
	post_hs_iq
end

# ╔═╡ f398e007-9027-4e44-9023-dbfe78c6c94d
compare_with_lm(hs_iq_lm, post_hs_iq, [:a, :b_hs, :b_iq])

# ╔═╡ b375676b-e56e-58a7-8bfd-23822b545889
md"The book reports `kid_score = 26 + 6 * mom_hs + 0.6 * mom_iq + error`."

# ╔═╡ 6d1d2548-5f73-5d0e-97e7-9f96f3f9493a
function plot_by_hs!(ax, line_hs, line_nohs, xs)
	scatter!(ax, kiddata_nohs.mom_iq, kiddata_nohs.kid_score; color=:black, markersize=6, label="No high school")
	scatter!(ax, kiddata_hs.mom_iq, kiddata_hs.kid_score; color=:gray70, markersize=6, label="High school")
	lines!(ax, xs, line_nohs.(xs); color=:black, linewidth=2, label="No high school")
	lines!(ax, xs, line_hs.(xs); color=:gray50, linewidth=2, label="High school")
	return ax
end

# ╔═╡ f2d52984-fc96-5d8c-9ef1-09b7848afd45
md" ###### Figure 3.3. Without an interaction the two lines are parallel."

# ╔═╡ 5d6ceaa2-4cba-460e-b092-44ef23c6306d
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="kid_score ~ mom_hs + mom_iq", xticks=80:20:140, yticks=20:40:140,
		xlabel="Mother IQ score", ylabel="Child test score")
	â, b̂_hs, b̂_iq = mean.([post_hs_iq.a, post_hs_iq.b_hs, post_hs_iq.b_iq])
	plot_by_hs!(ax, x -> â + b̂_hs + b̂_iq * x, x -> â + b̂_iq * x, [70, 140])
	Legend(f[1, 2], ax; merge=true)
	f
end

# ╔═╡ 0c6f98a0-3537-4a2c-af4f-953a589f416a
md" ### 3.3 Interactions."

# ╔═╡ 658d42a3-1b67-4209-ade0-851d5fbd06b9
inter_lm = lm(@formula(kid_score ~ mom_hs + mom_iq + mom_hs & mom_iq), kiddata)

# ╔═╡ 4a4b9067-1425-4a78-af90-a31c0b878a4f
inter_stan = "
data {
	int<lower=1> N;
	vector[N] y;
	vector[N] hs;
	vector[N] iq;
}
parameters {
	real a;
	real b_hs;
	real b_iq;
	real b_hs_iq; // interaction
	real<lower=0> sigma;
}
model {
	y ~ normal(a + b_hs * hs + b_iq * iq + b_hs_iq * hs .* iq, sigma);
}";

# ╔═╡ 934237e8-939f-5ca0-ac77-810aee5c82b3
begin
	struct Interaction
		y::Vector{Float64}
		hs::Vector{Float64}
		iq::Vector{Float64}
	end

	function (m::Interaction)(θ)
		(; a, b_hs, b_iq, b_hs_iq, sigma) = θ
		sum(logpdf(Normal(a + b_hs * m.hs[i] + b_iq * m.iq[i] + b_hs_iq * m.hs[i] * m.iq[i], sigma), m.y[i])
			for i in eachindex(m.y))
	end
end

# ╔═╡ a5183cf6-e961-5659-9a64-8fcb1050540e
t_inter = as((a=asℝ, b_hs=asℝ, b_iq=asℝ, b_hs_iq=asℝ, sigma=asℝ₊))

# ╔═╡ fd5b9e3a-fc82-402a-a833-f945c33cf812
begin
	fit_inter = dhmc_sample(Interaction(kiddata.kid_score, kiddata.mom_hs, kiddata.mom_iq), t_inter)
	dhmc_summary(fit_inter)
end

# ╔═╡ 2361cc3e-a09a-4e91-baa2-b8ac3399a924
post_inter = posterior_df(fit_inter)

# ╔═╡ e4a20bd2-951f-480d-8d59-5742fc3d5cf3
compare_with_lm(inter_lm, post_inter, [:a, :b_hs, :b_iq, :b_hs_iq])

# ╔═╡ 763378c6-f1de-57ea-90ee-c6adac33de1a
md"The book reports `kid_score = -11 + 51 * mom_hs + 1.1 * mom_iq - 0.5 * mom_hs * mom_iq + error`."

# ╔═╡ 9c2196f4-c325-5c96-941e-c6da049ad4ad
md" ###### Figure 3.4. The right panel extends the horizontal axis to zero to show the intercepts."

# ╔═╡ bc49f417-d1d1-487e-b259-b2e050bb29e3
let
	f = Figure(; size=(1000, 450))
	â, b̂_hs, b̂_iq, b̂_hs_iq = mean.([post_inter.a, post_inter.b_hs, post_inter.b_iq, post_inter.b_hs_iq])
	line_hs(x) = â + b̂_hs + (b̂_iq + b̂_hs_iq) * x
	line_nohs(x) = â + b̂_iq * x
	ax1 = Axis(f[1, 1]; title="(a)", xticks=80:20:140, yticks=20:40:140,
		xlabel="Mother IQ score", ylabel="Child test score")
	plot_by_hs!(ax1, line_hs, line_nohs, [70, 140])
	ax2 = Axis(f[1, 2]; title="(b)", limits=(0, 150, -15, 150),
		xlabel="Mother IQ score", ylabel="Child test score")
	plot_by_hs!(ax2, line_hs, line_nohs, [0, 150])
	Legend(f[1, 3], ax1; merge=true)
	f
end

# ╔═╡ 5967733c-004d-41f0-a468-c8fcce773e63
md" ### 3.4 Statistical inference."

# ╔═╡ ceddd149-d4db-480f-b2f6-7a7b0e9348a9
md"The R script prints the fit with two predictors with `display`, `print` and `summary`. The coefficient table is the output of `hs_iq_lm` in section 3.2. These are the other numbers `display` shows:"

# ╔═╡ 79120268-4e19-5ce2-b6b8-95c754ffbf17
(n=Int(nobs(hs_iq_lm)), k=length(coef(hs_iq_lm)),
	residual_sd=round(sqrt(deviance(hs_iq_lm) / dof_residual(hs_iq_lm)); digits=1),
	R2=round(r2(hs_iq_lm); digits=2))

# ╔═╡ a9eb9e18-0c34-5391-8d8d-25d8283b1c99
md"The posterior distribution gives the same information directly. These are 95% intervals from the DynamicHMC fit and from least squares:"

# ╔═╡ 88863515-11c7-5616-9dbe-48e50aca29e6
DataFrame(
	parameter=["a", "b_hs", "b_iq"],
	dhmc_lower=[quantile(post_hs_iq[:, p], 0.025) for p in [:a, :b_hs, :b_iq]],
	dhmc_upper=[quantile(post_hs_iq[:, p], 0.975) for p in [:a, :b_hs, :b_iq]],
	lm_lower=confint(hs_iq_lm)[:, 1],
	lm_upper=confint(hs_iq_lm)[:, 2])

# ╔═╡ 41725e4d-fd74-4729-afcc-e53252bd09cc
md" ### 3.5 Graphical display of data and fitted model."

# ╔═╡ e55fd39e-f3e4-41ef-82ab-68e022b3bab0
md"The regression line as a function of one input variable is figure 3.2. The two fitted regression lines, without and with an interaction, are figures 3.3 and 3.4."

# ╔═╡ 676c6812-d3b6-54b7-9ae9-675f089a7c4a
md" ###### Figure 3.10. Uncertainty in the fitted regression. The R script uses `sim`; here the grey lines are 10 posterior draws."

# ╔═╡ cb93a44f-3bc4-5d7e-95c5-6a16d00c4b0e
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="kid_score ~ mom_iq", xlabel="Mother IQ score", ylabel="Child test score")
	scatter!(kiddata.mom_iq, kiddata.kid_score; color=:black, markersize=5)
	for r in eachrow(post_iq[1:400:4000, :])
		lines!([70, 140], r.a .+ r.b .* [70, 140]; color=:gray)
	end
	lines!([70, 140], mean(post_iq.a) .+ mean(post_iq.b) .* [70, 140]; color=:red)
	f
end

# ╔═╡ 95b56c01-f837-565a-ae19-1b68a8ac60c8
md" ###### Figure 3.11. One plot for each input variable, with the other input at its average."

# ╔═╡ 3a604ab3-d8d7-50c5-b7e9-ee9088cf1cdb
let
	Random.seed!(311)
	f = Figure(; size=(1000, 450))
	draws = post_hs_iq[1:400:4000, :]
	est = (a=mean(post_hs_iq.a), b_hs=mean(post_hs_iq.b_hs), b_iq=mean(post_hs_iq.b_iq))
	hs_mean, iq_mean = mean(kiddata.mom_hs), mean(kiddata.mom_iq)

	ax1 = Axis(f[1, 1]; xticks=80:20:140, yticks=20:40:140,
		xlabel="Mother IQ score", ylabel="Child test score")
	scatter!(ax1, kiddata.mom_iq, kiddata.kid_score; color=:black, markersize=5)
	xs = [70, 140]
	for r in eachrow(draws)
		lines!(ax1, xs, r.a .+ r.b_hs * hs_mean .+ r.b_iq .* xs; color=:gray)
	end
	lines!(ax1, xs, est.a .+ est.b_hs * hs_mean .+ est.b_iq .* xs; color=:red)

	ax2 = Axis(f[1, 2]; xticks=[0, 1], yticks=0:50:150,
		xlabel="Mother completed high school", ylabel="Child test score")
	scatter!(ax2, jitter_binary.(kiddata.mom_hs), jitter.(kiddata.kid_score); color=:black, markersize=5)
	hs = [0, 1]
	for r in eachrow(draws)
		lines!(ax2, hs, r.a .+ r.b_hs .* hs .+ r.b_iq * iq_mean; color=:gray)
	end
	lines!(ax2, hs, est.a .+ est.b_hs .* hs .+ est.b_iq * iq_mean; color=:red)
	f
end

# ╔═╡ f5026f11-d432-4ea4-90bc-0cafd4c7a351
md" ### 3.6 Assumptions and diagnostics."

# ╔═╡ 45ad9c8f-7a13-5a1e-82ee-f93c954c9e67
md" ###### Figure 3.12. Residuals of kid_score ~ mom_iq. The dashed lines are one residual standard deviation from zero."

# ╔═╡ 70e53d64-1604-4ac8-bf92-a0e1fee91dec
let
	resid = kiddata.kid_score .- (mean(post_iq.a) .+ mean(post_iq.b) .* kiddata.mom_iq)
	sd_resid = std(resid)
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Mother IQ score", ylabel="Residuals")
	scatter!(kiddata.mom_iq, resid; color=:black, markersize=5)
	hlines!([0]; color=:black)
	hlines!([-sd_resid, sd_resid]; color=:black, linestyle=:dash)
	f
end

# ╔═╡ 339fdffb-3674-4100-8b6c-b6f8774cc287
md" ### 3.7 Prediction and validation."

# ╔═╡ ea6f7511-aae3-5a52-91aa-9e038938fe9f
md" ##### Prediction for a child whose mother finished high school and has an IQ of 100."

# ╔═╡ 07f2f5fd-afa8-56c3-b2a3-9fc73c040607
predict(hs_iq_lm, DataFrame(mom_hs=[1], mom_iq=[100]); interval=:prediction, level=0.95)

# ╔═╡ 6aee0c64-f8fd-5057-96ec-54b81cbc91c6
(prediction=mean(post_hs_iq.y_new), lower=quantile(post_hs_iq.y_new, 0.025),
	upper=quantile(post_hs_iq.y_new, 0.975))

# ╔═╡ cc2b6f83-d8d8-40a9-af82-e4ee7300aa7b
md" ##### External validation."

# ╔═╡ 2700283b-ca77-5649-8cbc-03cda2b2e39a
md"""
The model is fitted to one group of children and used to predict the test scores (`ppvt`) of another group. The files come from the folder `Data for figure 3.13`. The first group has the same 434 children and test scores as `kidiq.csv`, so the fit repeats the one in section 3.2.

`afqt` is the mother's test score, rescaled to a mean of 100 and a standard deviation of 15. For the new children the R script subtracts the mean of the *first* group but divides by the standard deviation of the *new* group. This notebook does the same.
"""

# ╔═╡ de56a9df-4aa3-56fe-b877-a06e0623f098
begin
	kid_iq = CSV.read(arm_datadir("KidIQ", "kid_iq.csv"), DataFrame)
	kid_iq_ev = CSV.read(arm_datadir("KidIQ", "kid_iq_ext_val.csv"), DataFrame)
	for df in (kid_iq, kid_iq_ev)
		df.afqt = (df.afqt_adj .- mean(kid_iq.afqt_adj)) .* (15 / std(df.afqt_adj)) .+ 100
		df.hs = Int.(df.educ_cat .!= 1)
	end
	(children=nrow(kid_iq), new_children=nrow(kid_iq_ev))
end

# ╔═╡ b4d5aaf9-6111-5a73-add4-184524c6398b
all_lm = lm(@formula(ppvt ~ hs + afqt), kid_iq)

# ╔═╡ 88118f35-3073-59cf-8214-02de71749f39
begin
	fit_all = dhmc_sample(HsIq(kid_iq.ppvt, kid_iq.hs, kid_iq.afqt), t_hs_iq)
	dhmc_summary(fit_all)
end

# ╔═╡ e5ecc2ff-c8de-5ace-a3c9-2a46f538a062
post_all = posterior_df(fit_all)

# ╔═╡ 5a40dfaa-0257-5097-b71f-88670a7b0247
compare_with_lm(all_lm, post_all, [:a, :b_hs, :b_iq])

# ╔═╡ 4b50a0e9-6c0b-5d12-876f-42457868513e
begin
	pred_ev = mean(post_all.a) .+ mean(post_all.b_hs) .* kid_iq_ev.hs .+ mean(post_all.b_iq) .* kid_iq_ev.afqt
	resid_ev = kid_iq_ev.ppvt .- pred_ev
	(mean_error=mean(resid_ev), sd_error=std(resid_ev))
end

# ╔═╡ b4c0ec96-e9a1-530d-ad01-f35f3c6e712d
md" ###### Figure 3.13. The dashed lines are one standard deviation of the prediction errors from zero."

# ╔═╡ 79f57a91-8df3-5419-8d02-e2a6ea801c2b
let
	f = Figure(; size=(1000, 450))
	ax1 = Axis(f[1, 1]; limits=(20, 140, 20, 140), xlabel="Predicted score", ylabel="Actual score")
	scatter!(ax1, pred_ev, kid_iq_ev.ppvt; color=:darkgray, markersize=6)
	lines!(ax1, [20, 140], [20, 140]; color=:black)
	ax2 = Axis(f[1, 2]; xlabel="Predicted score", ylabel="Prediction error")
	scatter!(ax2, pred_ev, resid_ev; color=:darkgray, markersize=6)
	hlines!(ax2, [0]; color=:black)
	hlines!(ax2, [-1, 1] .* std(resid_ev); color=:black, linestyle=:dash)
	f
end

# ╔═╡ 9f056cc7-a66f-562b-b1e7-6dab26442c83
md" ### Exercise 3.3 (b)."

# ╔═╡ 7a97ecf3-ac5a-5d0c-99c4-62fa35bf8d95
md"Regress two unrelated variables on each other 100 times and count how often the slope is more than two standard errors from zero. About 5 are expected by chance."

# ╔═╡ f51f6f71-bd0a-503e-9214-26ba434be89f
let
	Random.seed!(33)
	z_scores = map(1:100) do _
		df = DataFrame(var1=0.1 .+ randn(1000), var2=0.1 .+ randn(1000))
		m = lm(@formula(var2 ~ var1), df)
		coef(m)[2] / stderror(m)[2]
	end
	count(abs.(z_scores) .> 2)
end



# ╔═╡ fd66496f-2bdf-5b30-8622-959db89ed367
md" ### Comparison with Stan."

# ╔═╡ e4dbaa4a-6f3a-51a0-976c-c941a3d54304
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ 5d840150-e3f2-5faf-a173-cb39ce04e413
stan_results = if compare_stan
	N = nrow(kiddata)
	[
		compare_with_stan("kid_score ~ mom_hs", one_predictor_stan,
			(N=N, x=kiddata.mom_hs, y=kiddata.kid_score), post_hs),
		compare_with_stan("kid_score ~ mom_iq", one_predictor_stan,
			(N=N, x=kiddata.mom_iq, y=kiddata.kid_score), post_iq),
		compare_with_stan("kid_score ~ mom_hs + mom_iq", hs_iq_stan,
			(N=N, hs=kiddata.mom_hs, iq=kiddata.mom_iq, y=kiddata.kid_score, hs_new=1, iq_new=100), post_hs_iq),
		compare_with_stan("kid_score ~ mom_hs * mom_iq", inter_stan,
			(N=N, hs=kiddata.mom_hs, iq=kiddata.mom_iq, y=kiddata.kid_score), post_inter),
		compare_with_stan("ppvt ~ hs + afqt", hs_iq_stan,
			(N=nrow(kid_iq), hs=kid_iq.hs, iq=kid_iq.afqt, y=kid_iq.ppvt, hs_new=1, iq_new=100), post_all),
	]
end;

# ╔═╡ bb01c38e-a2f7-5315-a932-6f8eec1c9252
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ 8684eef1-9c98-5c43-b02e-0ed2562b9acc
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ 5690a3ce-9bc9-5881-b094-508737228121
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─eb7ea04a-da52-4e69-ac3e-87dc7f014652
# ╟─cf39df58-3371-4535-88e4-f3f6c0404500
# ╠═0616ece8-ccf8-4281-bfed-9c1192edf88e
# ╟─4755dab0-d228-41d3-934a-56f2863a5652
# ╠═5084b8f0-65ac-4704-b1fc-2a9008132bd7
# ╠═d7753cf6-7452-421a-a3ec-76e07646f808
# ╠═550371ad-d411-4e66-9d63-7329322c6ea1
# ╟─ab775479-20e1-5a97-81f2-17c6ae8f6567
# ╟─eeb15ffb-8835-5557-9d61-d66633dc59cb
# ╠═692bbd76-18e7-5f6e-9cd2-2e232383bc7c
# ╠═e11c1e63-0b8f-5ded-97c6-0456da406dbe
# ╠═6ed68b75-fa03-5d69-b8b4-45acf0d32834
# ╟─0391fc17-09b7-47d7-b799-6dc6de13e82b
# ╠═d8d8694e-5f61-4ac6-81a3-c6bac32fbb60
# ╠═9033c35e-14d4-4b02-a5bc-ebe5fefbb489
# ╟─78da3c8a-5bf6-4bb8-9440-2b33ead5df9e
# ╠═52cbc564-3cfd-4898-89cf-c8bd6a9431b3
# ╠═3d56fdb1-6a6e-46e6-ac10-4a9e085f8011
# ╠═7ff3f848-19b2-5b9e-8b92-041ec5856e8b
# ╠═a7465167-c9e4-542d-9e0c-dfc678252235
# ╠═eaf6313a-758b-4b52-b66f-6db68bbf0601
# ╠═cf87a014-0619-45e6-a9cf-6bbb81a5b512
# ╠═5145a75b-6f76-41bc-91e4-1762db5bccb3
# ╟─503c871b-7e58-566d-ab6d-26f370da3c7b
# ╠═7dc910ab-aeef-53ae-b71f-e730f202008e
# ╠═bbdca064-b2d0-5bfa-bb3f-d858917a973c
# ╟─a7e8c1b9-3704-506a-87ab-97bfca8f12d4
# ╠═046c94ac-1493-406a-bafa-6dd87e5e5f78
# ╟─470ce91f-2049-408c-b396-e3da2699afc3
# ╠═480af2b5-f3c5-5bfe-a012-9fe56e6aa180
# ╠═064bfef3-ad33-4586-a5d5-2e3007744ca2
# ╠═45dc9e7f-56bb-400b-8fab-f7b0f8dc131b
# ╠═2c5010b8-ffe3-495d-a67d-b1e311674654
# ╟─e21d9e4f-7a14-53ec-afe1-033ce4a71e0d
# ╟─d8685a27-5d3d-5492-8b53-b4f2aa7ffa01
# ╠═ae723d91-1ec0-42f9-98fd-e0a5a716dabb
# ╟─a27c6fb6-6f06-41f3-a05a-df0f7ded838d
# ╠═c98af998-0c73-469a-8d96-14f1405a5fdb
# ╟─8a176895-38f7-5ae8-a0bf-05c34c444ddf
# ╠═449c2a7c-fa52-41bb-8f64-0de1d669d070
# ╠═d1f6270d-1fcf-5d50-93d7-c6eb3c6959cd
# ╠═5ecfd465-15fa-5f35-a7a6-e33a2f577212
# ╠═ebca6cf2-da08-47be-8b0f-738718f3d4f5
# ╠═c4902fa7-0d87-4478-b8ba-64d5e2bf3c31
# ╠═f398e007-9027-4e44-9023-dbfe78c6c94d
# ╟─b375676b-e56e-58a7-8bfd-23822b545889
# ╠═6d1d2548-5f73-5d0e-97e7-9f96f3f9493a
# ╟─f2d52984-fc96-5d8c-9ef1-09b7848afd45
# ╠═5d6ceaa2-4cba-460e-b092-44ef23c6306d
# ╟─0c6f98a0-3537-4a2c-af4f-953a589f416a
# ╠═658d42a3-1b67-4209-ade0-851d5fbd06b9
# ╠═4a4b9067-1425-4a78-af90-a31c0b878a4f
# ╠═934237e8-939f-5ca0-ac77-810aee5c82b3
# ╠═a5183cf6-e961-5659-9a64-8fcb1050540e
# ╠═fd5b9e3a-fc82-402a-a833-f945c33cf812
# ╠═2361cc3e-a09a-4e91-baa2-b8ac3399a924
# ╠═e4a20bd2-951f-480d-8d59-5742fc3d5cf3
# ╟─763378c6-f1de-57ea-90ee-c6adac33de1a
# ╟─9c2196f4-c325-5c96-941e-c6da049ad4ad
# ╠═bc49f417-d1d1-487e-b259-b2e050bb29e3
# ╟─5967733c-004d-41f0-a468-c8fcce773e63
# ╟─ceddd149-d4db-480f-b2f6-7a7b0e9348a9
# ╠═79120268-4e19-5ce2-b6b8-95c754ffbf17
# ╟─a9eb9e18-0c34-5391-8d8d-25d8283b1c99
# ╠═88863515-11c7-5616-9dbe-48e50aca29e6
# ╟─41725e4d-fd74-4729-afcc-e53252bd09cc
# ╟─e55fd39e-f3e4-41ef-82ab-68e022b3bab0
# ╟─676c6812-d3b6-54b7-9ae9-675f089a7c4a
# ╠═cb93a44f-3bc4-5d7e-95c5-6a16d00c4b0e
# ╟─95b56c01-f837-565a-ae19-1b68a8ac60c8
# ╠═3a604ab3-d8d7-50c5-b7e9-ee9088cf1cdb
# ╟─f5026f11-d432-4ea4-90bc-0cafd4c7a351
# ╟─45ad9c8f-7a13-5a1e-82ee-f93c954c9e67
# ╠═70e53d64-1604-4ac8-bf92-a0e1fee91dec
# ╟─339fdffb-3674-4100-8b6c-b6f8774cc287
# ╟─ea6f7511-aae3-5a52-91aa-9e038938fe9f
# ╠═07f2f5fd-afa8-56c3-b2a3-9fc73c040607
# ╠═6aee0c64-f8fd-5057-96ec-54b81cbc91c6
# ╟─cc2b6f83-d8d8-40a9-af82-e4ee7300aa7b
# ╟─2700283b-ca77-5649-8cbc-03cda2b2e39a
# ╠═de56a9df-4aa3-56fe-b877-a06e0623f098
# ╠═b4d5aaf9-6111-5a73-add4-184524c6398b
# ╠═88118f35-3073-59cf-8214-02de71749f39
# ╠═e5ecc2ff-c8de-5ace-a3c9-2a46f538a062
# ╠═5a40dfaa-0257-5097-b71f-88670a7b0247
# ╠═4b50a0e9-6c0b-5d12-876f-42457868513e
# ╟─b4c0ec96-e9a1-530d-ad01-f35f3c6e712d
# ╠═79f57a91-8df3-5419-8d02-e2a6ea801c2b
# ╟─9f056cc7-a66f-562b-b1e7-6dab26442c83
# ╟─7a97ecf3-ac5a-5d0c-99c4-62fa35bf8d95
# ╠═f51f6f71-bd0a-503e-9214-26ba434be89f
# ╟─fd66496f-2bdf-5b30-8622-959db89ed367
# ╟─e4dbaa4a-6f3a-51a0-976c-c941a3d54304
# ╠═5d840150-e3f2-5faf-a173-cb39ce04e413
# ╠═bb01c38e-a2f7-5315-a932-6f8eec1c9252
# ╟─8684eef1-9c98-5c43-b02e-0ed2562b9acc
# ╠═5690a3ce-9bc9-5881-b094-508737228121
