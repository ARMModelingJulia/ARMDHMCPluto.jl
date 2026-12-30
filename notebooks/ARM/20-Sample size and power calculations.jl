### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ ddae28a4-7371-5a29-a5e7-1c2f460b3dd6
using Pkg

# ╔═╡ 4d8f2537-db9b-5fcd-aeb9-9541115972f9
Pkg.activate(expanduser("~/.julia/dev/ARMDHMCPluto"))

# ╔═╡ f4c58927-69a6-5006-aec8-b1ab80a88564
begin
    # Specific to this notebook
    using MixedModels
    using Random

    # Graphics related
    using CairoMakie

    # Include basic packages
    using ARMModeling, DynamicHMC, TransformVariables
end

# ╔═╡ c3c954aa-6b61-5a82-8e04-423b77dc3da8
md"## 20-Sample size and power calculations."

# ╔═╡ a422f177-32c2-54cc-9f21-0ecb4fcaf26f
md" ###### Widen the cells."

# ╔═╡ 77693f5a-b5db-543d-b6b3-188e7a6972cc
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

# ╔═╡ fde8dd70-2063-5960-a24e-5b83f4138e0b
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ e8e23a16-c96b-5043-b6bb-8a8b5ab49327
md"""
This is the DynamicHMC version of the chapter 20 notebook in ARMCmdStanPluto.jl. Below each Stan program is its translation: a struct with the data, a method that returns the log density, and a transformation with the constraints of the parameters.

The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation.
"""

# ╔═╡ 02da577b-35ba-5710-998d-5b0545aaa12e
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ d84ab832-0ff7-59fa-8c22-71cdfa44e3ed
if compare_stan
	using CmdStan
end

# ╔═╡ dc78c14f-40ea-54a8-a74a-a83051dbce77
md"""
This notebook follows the R script `20.5_Multilevel power calculation using fake-data simulation.R`. There are no R scripts for sections 20.1 to 20.4.
"""

# ╔═╡ e9a818f2-4000-5c12-b7a4-43a3d33976fc
md"### 20.5 Multilevel power calculation using fake-data simulation."

# ╔═╡ ad30cb0a-f206-585c-bf4e-e2bb5ffca43a
md"The CD4 percentages of HIV-positive children over time. As in the script, only the children in the control group (`treatmnt == 1`) who were between 1 and 5 years old at the start are used. The outcome is the square root of the percentage, and `time` is in years since the start."

# ╔═╡ 1e262ef5-fa3c-5f49-89e3-b8f83c13f6f2
cd4 = let
	df = CSV.read(arm_datadir("cd4", "allvar.csv"), DataFrame)
	df = dropmissing(df[:, [:newpid, :treatmnt, :cd4pct, :baseage, :visage]], [:treatmnt, :cd4pct, :baseage, :visage])
	df = df[(df.treatmnt .== 1) .& (1 .< df.baseage .< 5), :]
	df.y = sqrt.(df.cd4pct)
	df.time = df.visage .- df.baseage
	ids = unique(df.newpid)
	df.person = [findfirst(==(p), ids) for p in df.newpid]
	df
end;

# ╔═╡ c50f0ee9-3f27-5f30-adeb-f53c4f3e76b4
first(cd4, 5)

# ╔═╡ 014805d8-d385-5607-9e63-782b5245dec7
(measurements=nrow(cd4), children=maximum(cd4.person))

# ╔═╡ 5b64c00f-6d5a-569f-b50c-dc94fc331239
m1 = fit(MixedModel, @formula(y ~ time + (1 + time | person)), cd4; REML=true, contrasts=Dict(:person => Grouping()))

# ╔═╡ 50a4a17e-d5ef-53d5-ba69-ecf114fdb36e
md" ##### The same model with DynamicHMC.jl. The intercept and slope of each child have a bivariate normal distribution."

# ╔═╡ 0086bfe6-4efc-542b-986d-fdec7b31f96c
cd4_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of children
	array[N] int<lower=1, upper=J> person;
	vector[N] time;
	vector[J] treatment;                     // 0 for all children in the observed data
	int<lower=0, upper=1> with_treatment;
	vector[N] y;
}
parameters {
	real mu_a;
	real g_0;                                // mean slope
	array[with_treatment] real g_1;          // effect of the treatment on the slope
	real<lower=0> sigma_a;
	real<lower=0> sigma_b;
	real<lower=-1, upper=1> rho;
	real<lower=0> sigma_y;
	vector[J] eta_a;
	vector[J] eta_b;
}
transformed parameters {
	vector[J] a = mu_a + sigma_a * eta_a;
	vector[J] b = g_0 + sigma_b * (rho * eta_a + sqrt(1 - square(rho)) * eta_b);
	if (with_treatment) b += g_1[1] * treatment;
}
model {
	eta_a ~ std_normal();
	eta_b ~ std_normal();
	y ~ normal(a[person] + b[person] .* time, sigma_y);
}";

# ╔═╡ f6dee33b-a5e5-5bae-9a1a-29488050c3a2
begin
	struct Cd4
		person::Vector{Int}
		time::Vector{Float64}
		treatment::Vector{Float64}               # of each child
		y::Vector{Float64}
	end

	# The `transformed parameters` block. `g_1` is a vector of length 0 for the model without a treatment
	function coefficients(m::Cd4, θ)
		(; mu_a, g_0, g_1, sigma_a, sigma_b, rho, eta_a, eta_b) = θ
		a = mu_a .+ sigma_a .* eta_a
		b = g_0 .+ sigma_b .* (rho .* eta_a .+ sqrt(1 - rho^2) .* eta_b)
		(; a, b=isempty(g_1) ? b : b .+ g_1[1] .* m.treatment)
	end

	function (m::Cd4)(θ)
		(; a, b) = coefficients(m, θ)
		sum(logpdf.(Normal(), θ.eta_a)) + sum(logpdf.(Normal(), θ.eta_b)) +
			sum(logpdf.(Normal.(a[m.person] .+ b[m.person] .* m.time, θ.sigma_y), m.y))
	end
end

# ╔═╡ a3b1350d-b479-5377-92ee-2d3c87b52122
# `as_interval(-1, 1)` is Stan's `<lower=-1, upper=1>`
t_cd4(J, with_treatment) = as((mu_a=asℝ, g_0=asℝ, g_1=as(Vector, with_treatment), sigma_a=asℝ₊, sigma_b=asℝ₊, rho=as_interval(-1, 1),
	sigma_y=asℝ₊, eta_a=as(Vector, J), eta_b=as(Vector, J)))

# ╔═╡ 6bf68980-ff2f-597f-993d-30e33fbd1196
begin
	J_cd4 = maximum(cd4.person)
	cd4_model = Cd4(cd4.person, cd4.time, zeros(J_cd4), cd4.y)
	# ReverseDiff is faster than the default ForwardDiff for models with many parameters
	fit_cd4 = dhmc_sample(cd4_model, t_cd4(J_cd4, 0); ad=:ReverseDiff)
	post_cd4 = posterior_df(θ -> coefficients(cd4_model, θ), fit_cd4)
	dhmc_summary(post_cd4, [:mu_a, :g_0, :sigma_a, :sigma_b, :rho, :sigma_y])
end

# ╔═╡ b67ab9fd-c74f-5338-b358-3350a5bf45ac
compare_estimates(m1, post_cd4, [:mu_a, :g_0]; label="dhmc")

# ╔═╡ df991dd6-7570-5fff-92cd-cdb305542e2b
md" ###### Figure 20.5a and b. The measurements of each child, and the estimated trend lines."

# ╔═╡ b716b6e1-04df-59ce-98e9-ee3b9c6e3619
let
	f = Figure(; size=(1000, 400))
	ax = Axis(f[1, 1]; title="observed data", xlabel="time (years)", ylabel="sqrt(CD4%)", limits=(0, 2, 0, 8))
	for g in groupby(cd4, :person)
		scatterlines!(ax, g.time, g.y; color=(:black, 0.5), linewidth=0.7, markersize=3)
	end
	ax = Axis(f[1, 2]; title="estimated trend lines", xlabel="time (years)", limits=(0, 2, 0, 8))
	for j in 1:J_cd4
		a, b = median(post_cd4[:, "a.$j"]), median(post_cd4[:, "b.$j"])
		lines!(ax, [0, 2], [a, a + 2b]; color=(:black, 0.5), linewidth=0.7)
	end
	f
end

# ╔═╡ 26f1461c-9683-55c9-a1aa-689ade2080e1
md" #### Simulating the hypothetical data."

# ╔═╡ 476ed211-fbd1-59a9-87c2-c6e29242dd6f
md"The CD4 percentages of children without treatment go down by 0.5 a year on the square root scale. How many children are needed to detect a treatment that stops this decline? A study has `J` children, half of them treated, with `K` measurements each during one year. The other parameters are close to the estimates above."

# ╔═╡ eee41474-0eb3-5181-8b22-c623ca9680e8
function cd4_fake(J, K)
	person = repeat(1:J; inner=K)
	time = repeat(range(0, 1; length=K), J)
	treatment = shuffle(repeat(0:1, J ÷ 2))
	mu_a, g_0, g_1 = 4.8, -0.5, 0.5
	sigma_y, sigma_a, sigma_b = 0.7, 1.3, 0.7
	a = rand(Normal(mu_a, sigma_a), J)
	b = rand.(Normal.(g_0 .+ g_1 .* treatment, sigma_b))
	y = rand.(Normal.(a[person] .+ b[person] .* time, sigma_y))
	DataFrame(; y, time, person, treatment=treatment[person], time_treatment=time .* treatment[person])
end

# ╔═╡ 96777699-1ff4-572c-bb4d-644d253f19e9
begin
	Random.seed!(205)
	fake = cd4_fake(130, 7)
	fake_mm = fit(MixedModel, @formula(y ~ time + time_treatment + (1 + time | person)), fake; REML=true, contrasts=Dict(:person => Grouping()))
end

# ╔═╡ 90a607e4-e6ec-5424-a4a8-e6620d4bd5d6
md" ##### One simulated study with DynamicHMC.jl. `Pr(g_1 > 0)` is the posterior probability that the treatment works."

# ╔═╡ aca95b12-4577-5552-bff1-d72717b25f41
begin
	fake_treatment = combine(groupby(fake, :person), :treatment => first => :t).t
	fake_model = Cd4(fake.person, fake.time, fake_treatment, fake.y)
	fit_fake = dhmc_sample(fake_model, t_cd4(130, 1); ad=:ReverseDiff)
	post_fake = posterior_df(θ -> coefficients(fake_model, θ), fit_fake)
	dhmc_summary(post_fake, [:mu_a, :g_0, :g_1, :sigma_a, :sigma_b, :rho, :sigma_y])
end

# ╔═╡ 65d707b4-adc4-51fd-bc59-9ff45c37733a
compare_estimates(fake_mm, post_fake, ["mu_a", "g_0", "g_1.1"]; label="dhmc")

# ╔═╡ 1383bba0-284c-54f4-a759-c584a1c58d93
round(mean(post_fake[:, "g_1.1"] .> 0); digits=3)

# ╔═╡ 983e83c7-aedb-5a65-baad-24bc86e46803
md" #### Checking the power."

# ╔═╡ 4223c579-6790-5646-93b3-f85c7a53d7b4
md"The power is the share of simulated studies in which the estimated treatment effect is more than 2 standard errors above 0. MixedModels.jl fits each model in a few milliseconds, so this uses it for all 1000 studies, as the script does with `lmer`."

# ╔═╡ 25a6201f-2160-5807-8dbf-f76b8bac6cd2
function cd4_power(J, K; n_sims=1000)
	mean(1:n_sims) do _
		m = fit(MixedModel, @formula(y ~ time + time_treatment + (1 + time | person)), cd4_fake(J, K); REML=true, progress=false,
			contrasts=Dict(:person => Grouping()))
		coef(m)[3] - 2 * stderror(m)[3] > 0
	end
end

# ╔═╡ dc4057c3-c2ae-5c5b-90b0-ef299339e1c3
begin
	Random.seed!(206)
	power = DataFrame(J=[repeat([10, 20, 50, 100, 150, 200, 300, 400]; inner=2);], K=repeat([3, 7], 8))
	power.power = [cd4_power(J, K) for (J, K) in zip(power.J, power.K)]
	unstack(power, :J, :K, :power; renamecols=k -> "K = $k")
end

# ╔═╡ 0085fb15-d683-51a8-920c-22d2066e51bb
md" ###### The power against the number of children, with 3 and 7 measurements per child. The dashed line is a power of 80%."

# ╔═╡ 349a13d6-8f89-57ec-88ee-36bc0e54dd49
let
	f = Figure(; size=(600, 400))
	ax = Axis(f[1, 1]; xlabel="number of children J", ylabel="power", limits=(0, 410, 0, 1))
	for (K, color) in ((3, :darkblue), (7, :darkred))
		d = power[power.K .== K, :]
		scatterlines!(ax, d.J, d.power; color, label="K = $K")
	end
	hlines!(ax, 0.8; color=:gray, linestyle=:dash)
	axislegend(ax; position=:rb)
	f
end

# ╔═╡ d7f030be-4fc1-51ed-860b-4a29dc7edfb9
md"More measurements per child help less than more children, because the slopes of the children differ (`sigma_b` = 0.7), however precisely each of them is measured."



# ╔═╡ ce254ba5-542d-5d36-aa0c-877472ff6db5
md" ### Comparison with Stan."

# ╔═╡ 9226f0a0-6ce4-552f-8cfb-c6b828859319
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ 49d9bc1b-e4d9-5018-a2c1-39063a1ff835
stan_results = if compare_stan
	cd4_data(m::Cd4, with_treatment) = (N=length(m.y), J=length(m.treatment), m.person, m.time, m.treatment, with_treatment, m.y)
	params = [:mu_a, :g_0, :sigma_a, :sigma_b, :rho, :sigma_y, :a, :b]
	result_cd4 = compare_with_stan("CD4", cd4_stan, cd4_data(cd4_model, 0), post_cd4; params)
	result_fake = compare_with_stan("simulated study", result_cd4.model, cd4_data(fake_model, 1), post_fake; params=[params; :g_1])
	[result_cd4, result_fake]
end;

# ╔═╡ fbb45585-e0ed-5333-a267-7b5dbc50d748
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ e7d067b7-847b-5097-b02c-663109f3155c
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ f22f08cd-c91a-5b06-87be-ae27e1bac889
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─c3c954aa-6b61-5a82-8e04-423b77dc3da8
# ╟─a422f177-32c2-54cc-9f21-0ecb4fcaf26f
# ╠═77693f5a-b5db-543d-b6b3-188e7a6972cc
# ╟─fde8dd70-2063-5960-a24e-5b83f4138e0b
# ╠═ddae28a4-7371-5a29-a5e7-1c2f460b3dd6
# ╠═4d8f2537-db9b-5fcd-aeb9-9541115972f9
# ╠═f4c58927-69a6-5006-aec8-b1ab80a88564
# ╟─e8e23a16-c96b-5043-b6bb-8a8b5ab49327
# ╠═02da577b-35ba-5710-998d-5b0545aaa12e
# ╠═d84ab832-0ff7-59fa-8c22-71cdfa44e3ed
# ╟─dc78c14f-40ea-54a8-a74a-a83051dbce77
# ╟─e9a818f2-4000-5c12-b7a4-43a3d33976fc
# ╟─ad30cb0a-f206-585c-bf4e-e2bb5ffca43a
# ╠═1e262ef5-fa3c-5f49-89e3-b8f83c13f6f2
# ╠═c50f0ee9-3f27-5f30-adeb-f53c4f3e76b4
# ╠═014805d8-d385-5607-9e63-782b5245dec7
# ╠═5b64c00f-6d5a-569f-b50c-dc94fc331239
# ╟─50a4a17e-d5ef-53d5-ba69-ecf114fdb36e
# ╠═0086bfe6-4efc-542b-986d-fdec7b31f96c
# ╠═f6dee33b-a5e5-5bae-9a1a-29488050c3a2
# ╠═a3b1350d-b479-5377-92ee-2d3c87b52122
# ╠═6bf68980-ff2f-597f-993d-30e33fbd1196
# ╠═b67ab9fd-c74f-5338-b358-3350a5bf45ac
# ╟─df991dd6-7570-5fff-92cd-cdb305542e2b
# ╠═b716b6e1-04df-59ce-98e9-ee3b9c6e3619
# ╟─26f1461c-9683-55c9-a1aa-689ade2080e1
# ╟─476ed211-fbd1-59a9-87c2-c6e29242dd6f
# ╠═eee41474-0eb3-5181-8b22-c623ca9680e8
# ╠═96777699-1ff4-572c-bb4d-644d253f19e9
# ╟─90a607e4-e6ec-5424-a4a8-e6620d4bd5d6
# ╠═aca95b12-4577-5552-bff1-d72717b25f41
# ╠═65d707b4-adc4-51fd-bc59-9ff45c37733a
# ╠═1383bba0-284c-54f4-a759-c584a1c58d93
# ╟─983e83c7-aedb-5a65-baad-24bc86e46803
# ╟─4223c579-6790-5646-93b3-f85c7a53d7b4
# ╠═25a6201f-2160-5807-8dbf-f76b8bac6cd2
# ╠═dc4057c3-c2ae-5c5b-90b0-ef299339e1c3
# ╟─0085fb15-d683-51a8-920c-22d2066e51bb
# ╠═349a13d6-8f89-57ec-88ee-36bc0e54dd49
# ╟─d7f030be-4fc1-51ed-860b-4a29dc7edfb9
# ╟─ce254ba5-542d-5d36-aa0c-877472ff6db5
# ╟─9226f0a0-6ce4-552f-8cfb-c6b828859319
# ╠═49d9bc1b-e4d9-5018-a2c1-39063a1ff835
# ╠═fbb45585-e0ed-5333-a267-7b5dbc50d748
# ╟─e7d067b7-847b-5097-b02c-663109f3155c
# ╠═f22f08cd-c91a-5b06-87be-ae27e1bac889
