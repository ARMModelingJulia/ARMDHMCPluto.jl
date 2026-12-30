### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 2e831d56-7f03-5bfd-9e4a-84745b97f121
using Pkg

# ╔═╡ bf465c00-4efc-5e6e-9af4-30526a3e5dc9
Pkg.activate(expanduser("~/.julia/dev/ARMDHMCPluto"))

# ╔═╡ 5050a549-d0f5-53dd-9bfb-f0aaa7960194
begin
    # Specific to this notebook
    using GLM
    using Statistics

    # Graphics related
    using CairoMakie

    # Include basic packages
    using ARMModeling, DynamicHMC, TransformVariables
end

# ╔═╡ 9d02edaf-c76e-5742-86c7-efedaae3110d
md"## 09-Causal inference using regression on the treatment variable."

# ╔═╡ 23d16d54-0fa2-5ede-91eb-b1f487587ece
md" ###### Widen the cells."

# ╔═╡ bd3aa363-2944-518d-b45e-3b097d33979a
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

# ╔═╡ 737838d0-dd06-5699-92d0-71b4b685a2c5
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ a50e18de-926e-56fa-869d-08b3ff0df5d0
md"""
This is the DynamicHMC version of the chapter 9 notebook in ARMCmdStanPluto.jl. Below each Stan program is its translation: a struct with the data, a method that returns the log density, and a transformation with the constraints of the parameters.

The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation.
"""

# ╔═╡ edbfb0b9-d0cd-5cff-ad77-edc7c978d419
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ 44e9d408-64ca-5f4a-98b0-a8c35d3f88e7
if compare_stan
	using CmdStan
end

# ╔═╡ c35902a7-15de-568d-ab2a-10d073c18009
md"""
This notebook follows the R scripts `9.3_Randomized experiments.R`, `9.4_Treatment interactions & poststratification.R` and `9.5_Observational studies.R`. There are no R scripts for sections 9.1 and 9.2, and for figures 9.10 and 9.11.
"""

# ╔═╡ bc0b8e07-a1c4-5960-9508-576d9977593d
md"### 9.3 Randomized experiments."

# ╔═╡ b5885ed4-f2b5-5014-a0d6-f38b5fdd448a
md"The Electric Company experiment: in each of 96 pairs of classes in grades 1 to 4, one class was chosen at random to watch an educational television show. The outcome is the average score of the class on a reading test at the end of the year."

# ╔═╡ 7e891de3-9054-540a-8a68-0204421fb57a
electric = CSV.read(arm_datadir("electric", "electric.csv"), DataFrame)

# ╔═╡ fdb936aa-0ffc-5273-a5cf-29f9b55295cb
md" ###### Figure 9.4. The test scores after the experiment."

# ╔═╡ cb34ee7c-747c-57ed-b7b5-d3c4513dca8b
let
	f = Figure(; size=(900, 900))
	for (j, (title, score)) in enumerate(["control" => :control_posttest, "treated" => :treated_posttest]), k in 1:4
		y = electric[electric.grade .== k, score]
		ax = Axis(f[k, j]; title="Grade $k, $title classes: mean = $(round(Int, mean(y))), sd = $(round(Int, std(y)))",
			limits=(0, 125, 0, 12))
		hideydecorations!(ax)
		hist!(ax, y; bins=0:5:125, color=:lightgray, strokewidth=1)
	end
	f
end

# ╔═╡ a08cd759-652f-56b4-917e-fc0b7c3e9612
md"One row per class. `supp` is 1 for treated classes that watched the show as a supplement to the reading program, 0 if it replaced part of the program, and missing for control classes."

# ╔═╡ 257a19ea-4d51-5ff0-953e-ec351e8de275
classes = let
	treated = DataFrame(grade=electric.grade, treatment=1, pre_test=electric.treated_pretest,
		post_test=electric.treated_posttest, supp=Int.(electric.supplement .== "S"))
	control = DataFrame(grade=electric.grade, treatment=0, pre_test=electric.control_pretest,
		post_test=electric.control_posttest, supp=missing)
	vcat(treated, control)
end

# ╔═╡ 357c6c4a-46b6-5c74-93b3-ea895bde867c
grade_data(k) = classes[classes.grade .== k, :]

# ╔═╡ be66f0e6-fe34-5000-8bc4-0083c693f4d6
md"This model is used for all regressions in the notebook. The predictors enter as the matrix `X`, and `Q` and `R_inv` are its QR decomposition. That only makes the sampling faster: `a` and `b` are the intercept and the coefficients of the original predictors. There are no explicit priors, so all parameters have flat priors."

# ╔═╡ 427b9de7-8a9f-5801-9be6-b0eebacc3fe2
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

# ╔═╡ 75fb8994-c29a-54b3-be46-e041bb64c5fc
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

# ╔═╡ 6c1ca52a-97b7-509f-b856-5553a7ea8be6
t_linreg(K) = as((a_c=asℝ, theta=as(Vector, K), sigma=asℝ₊))

# ╔═╡ f47a0ed1-5454-5988-b5c1-2fb1aafa3a0e
# Sample the model of a least squares fit, with the same predictors and outcome.
# ReverseDiff is faster than the default ForwardDiff for this model.
function fit_linreg(m)
	X = modelmatrix(m)[:, 2:end]
	dhmc_sample(LinReg(response(m), X), t_linreg(size(X, 2)); ad=:ReverseDiff)
end

# ╔═╡ 4e7d49ff-97fe-566c-b549-fa5a64a66898
# The draws with `b` and `a`, the generated quantities of the Stan program
function linreg_df(m, fit)
	(; R_inv, x_mean) = LinReg(response(m), modelmatrix(m)[:, 2:end])
	posterior_df(fit) do θ
		b = R_inv * θ.theta
		(; b, a=θ.a_c - dot(x_mean, b))
	end
end

# ╔═╡ ed19e77f-7b70-59d8-8e22-0135d2e031a3
md" ##### A regression on the treatment indicator only, for each grade. The coefficient is the difference between the average scores of treated and control classes."

# ╔═╡ 5b835211-2898-5ed4-ba38-6ea1ea064e86
begin
	treat_lm = Dict(k => lm(@formula(post_test ~ treatment), grade_data(k)) for k in 1:4)
	treat_fits = Dict(k => fit_linreg(m) for (k, m) in treat_lm)
	treat_posts = Dict(k => linreg_df(treat_lm[k], f) for (k, f) in treat_fits)
	vcat([insertcols(compare_estimates(treat_lm[k], treat_posts[k]; label="dhmc"), 1, :grade => k) for k in 1:4]...)
end

# ╔═╡ d0f23492-f1fd-5f58-b4e8-3ccb9ca6b93d
md" ##### Controlling for the test score before the experiment. The estimates are more precise."

# ╔═╡ 7eb12e71-48d7-5127-b60e-8aeea537585c
begin
	pre_lm = Dict(k => lm(@formula(post_test ~ treatment + pre_test), grade_data(k)) for k in 1:4)
	pre_fits = Dict(k => fit_linreg(m) for (k, m) in pre_lm)
	pre_posts = Dict(k => linreg_df(pre_lm[k], f) for (k, f) in pre_fits)
	vcat([insertcols(compare_estimates(pre_lm[k], pre_posts[k]; label="dhmc"), 1, :grade => k) for k in 1:4]...)
end

# ╔═╡ 2ebee70b-e506-53c4-8aaf-6a431f59a9bd
# Posterior means, 50% and 95% intervals of the parameter `par` in each grade
function plot_grades!(ax, posts, par)
	for k in 1:4
		draws = posts[k][!, par]
		rangebars!(ax, [k], [quantile(draws, 0.025)], [quantile(draws, 0.975)]; direction=:x, color=:black)
		rangebars!(ax, [k], [quantile(draws, 0.25)], [quantile(draws, 0.75)]; direction=:x, color=:black, linewidth=4)
		scatter!(ax, [mean(draws)], [k]; color=:black, markersize=11)
	end
	vlines!(ax, 0; color=:gray, linestyle=:dash)
	ylims!(ax, 4.5, 0.5)
end

# ╔═╡ 63acaeef-3cd8-5352-89cb-d597c8dff75e
md" ###### Figure 9.5. The estimated effect of the show in each grade, with 50% and 95% intervals."

# ╔═╡ b9700062-d7ba-5610-a27b-e7df25a6b848
let
	f = Figure(; size=(1000, 350))
	yticks = (1:4, ["Grade $k" for k in 1:4])
	ax1 = Axis(f[1, 1]; title="Regression on treatment indicator", yticks)
	ax2 = Axis(f[1, 2]; title="Controlling for pre-test", yticks)
	plot_grades!(ax1, treat_posts, "b.1")
	plot_grades!(ax2, pre_posts, "b.1")
	linkxaxes!(ax1, ax2)
	f
end

# ╔═╡ de2e280b-d360-5905-8a18-0463408b7e8a
# Scores after against scores before the experiment; `line(k, t)` gives the intercept and slope for group `t` in grade `k`
function plot_pre_post(line)
	f = Figure(; size=(1200, 370))
	for k in 1:4
		ax = Axis(f[1, k]; title="Grade $k", xlabel="Pre-test", ylabel="Post-test", limits=(0, 125, 0, 125), aspect=1)
		d = grade_data(k)
		for (t, color, linestyle) in ((0, :black, :dash), (1, :darkred, :solid))
			g = d[d.treatment .== t, :]
			scatter!(ax, g.pre_test, g.post_test; color, markersize=6, marker=t == 1 ? :circle : :xcross)
			a, b = line(k, t)
			lines!(ax, [0, 125], a .+ b .* [0, 125]; color, linestyle)
		end
	end
	f
end

# ╔═╡ b44719dc-266b-54f9-a105-a70f37031d46
md" ###### Figure 9.6. Treated classes are red circles with a solid line, control classes black crosses with a dashed line."

# ╔═╡ 8324a21e-ae0c-5bca-8657-27b20015dd97
plot_pre_post() do k, t
	p = pre_posts[k]
	(mean(p.a) + t * mean(p[!, "b.1"]), mean(p[!, "b.2"]))
end

# ╔═╡ d247ae2e-c91d-5875-bc07-d3a27f5f127e
md"### 9.4 Treatment interactions and poststratification."

# ╔═╡ 7f31a65e-8cf5-575e-9097-c7f4571b0807
md" ##### The effect of the treatment can depend on the score before the experiment."

# ╔═╡ 800eb8e3-4645-5ca4-bfbb-3ab15b82f18c
begin
	inter_lm = Dict(k => lm(@formula(post_test ~ treatment + pre_test + treatment & pre_test), grade_data(k)) for k in 1:4)
	inter_fits = Dict(k => fit_linreg(m) for (k, m) in inter_lm)
	inter_posts = Dict(k => linreg_df(inter_lm[k], f) for (k, f) in inter_fits)
	vcat([insertcols(compare_estimates(inter_lm[k], inter_posts[k]; label="dhmc"), 1, :grade => k) for k in 1:4]...)
end

# ╔═╡ 719106ef-a1a7-5f45-b2f7-75327907949c
md" ###### Figure 9.7. With the interaction, the two lines need not be parallel."

# ╔═╡ 2a2a172e-2a8b-5e5c-b395-f5db7df10826
plot_pre_post() do k, t
	p = inter_posts[k]
	(mean(p.a) + t * mean(p[!, "b.1"]), mean(p[!, "b.2"]) + t * mean(p[!, "b.3"]))
end

# ╔═╡ 21b989ff-3f8c-5bce-a453-c4ae68b105b4
md" ###### Figure 9.8. The effect in grade 4 as a function of the pre-test score, with 20 draws from the posterior distribution."

# ╔═╡ d40fd75c-78e6-56bf-ba1f-5b9b73b49228
let
	p = inter_posts[4]
	x = collect(extrema(grade_data(4).pre_test))
	f = Figure(; size=(700, 450))
	ax = Axis(f[1, 1]; title="Treatment effect in grade 4", xlabel="Pre-test", ylabel="Treatment effect", limits=(x..., -5, 10))
	hlines!(ax, 0; color=:black, linestyle=:dash)
	for r in eachrow(p[1:200:4000, :])
		lines!(ax, x, r["b.1"] .+ r["b.3"] .* x; color=:lightgray)
	end
	lines!(ax, x, mean(p[!, "b.1"]) .+ mean(p[!, "b.3"]) .* x; color=:darkred)
	f
end

# ╔═╡ a439622e-0c73-510b-9266-47cffbd8c10a
md" ##### The average effect in grade 4, over the classes in the experiment. It is close to the estimate without interaction."

# ╔═╡ 3407f880-16e0-5b47-b178-b7e38b8cd989
let
	p = inter_posts[4]
	average_effect = p[!, "b.1"] .+ p[!, "b.3"] .* mean(grade_data(4).pre_test)
	(mean=round(mean(average_effect); digits=2), sd=round(std(average_effect); digits=2),
		without_interaction=round(mean(pre_posts[4][!, "b.1"]); digits=2))
end

# ╔═╡ 020db7d3-1ba7-5aa3-8560-52fafd4fbd9a
md"### 9.5 Observational studies."

# ╔═╡ 6273af34-ae2c-5d33-a3f5-ceaf8310fcb9
md"Whether the show was a supplement or a replacement was not randomized: the teachers chose. This compares the two groups of treated classes, controlling for the pre-test score."

# ╔═╡ dc8ab4d8-e976-5087-a190-f8d98a0e368e
begin
	supp_lm = Dict(k => lm(@formula(post_test ~ supp + pre_test), dropmissing(grade_data(k))) for k in 1:4)
	supp_fits = Dict(k => fit_linreg(m) for (k, m) in supp_lm)
	supp_posts = Dict(k => linreg_df(supp_lm[k], f) for (k, f) in supp_fits)
	vcat([insertcols(compare_estimates(supp_lm[k], supp_posts[k]; label="dhmc"), 1, :grade => k) for k in 1:4]...)
end

# ╔═╡ 429e3d13-8dac-5951-bde5-ef9981881e5c
md" ###### Figure 9.9. The estimated effect of a supplement, compared with a replacement."

# ╔═╡ f95ca76a-6809-5f63-93e1-89e12c66bc2d
let
	f = Figure(; size=(600, 350))
	ax = Axis(f[1, 1]; title="Effect of supplement, compared to replacement", yticks=(1:4, ["Grade $k" for k in 1:4]))
	plot_grades!(ax, supp_posts, "b.1")
	f
end

# ╔═╡ 93c9f80a-c5d1-5198-a6b5-2d16cc4f6bf5
md" ###### Figure 9.12. Overlap in the pre-test scores of the two groups: supplement in black, replacement in gray. Where one group has no classes, the comparison depends on the model."

# ╔═╡ a12671f2-539f-5a22-a17c-99a496639cd3
let
	f = Figure(; size=(900, 750))
	for k in 1:4
		d = dropmissing(grade_data(k))
		p = supp_posts[k]
		x = collect(extrema(d.pre_test))
		ax = Axis(f[fldmod1(k, 2)...]; title="Grade $k", xlabel="Pre-test", ylabel="Post-test")
		for (s, color) in ((0, :darkgray), (1, :black))
			g = d[d.supp .== s, :]
			scatter!(ax, g.pre_test, g.post_test; color)
			lines!(ax, x, mean(p.a) + s * mean(p[!, "b.1"]) .+ mean(p[!, "b.2"]) .* x; color)
		end
	end
	f
end



# ╔═╡ f24187da-558e-5d34-b51e-c883017455b3
md" ### Comparison with Stan."

# ╔═╡ fd1928e5-e37b-54be-983f-e05325c93e9e
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ 55c48b47-ad3f-5b45-83b9-fdb4eada192d
stan_results = if compare_stan
	sm = StanModel("linreg", linreg_stan)
	fits = ["treatment" => (treat_lm, treat_posts), "treatment and pre-test" => (pre_lm, pre_posts),
		"with interaction" => (inter_lm, inter_posts), "supplement" => (supp_lm, supp_posts)]
	# `theta` is left out: its sign depends on the QR decomposition
	vec([begin
		X = modelmatrix(lms[k])[:, 2:end]
		data = (N=size(X, 1), K=size(X, 2), X=X, y=response(lms[k]))
		compare_with_stan("$name, grade $k", sm, data, posts[k]; params=[:a, :b, :sigma])
	end for k in 1:4, (name, (lms, posts)) in fits])
end;

# ╔═╡ 31d20f94-46a0-5d24-87a3-8ecc58d1d11c
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ 03b74e15-18d1-5564-9d85-78bb10a158df
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ 4ee72079-4d10-5192-9fba-016330cac3e9
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─9d02edaf-c76e-5742-86c7-efedaae3110d
# ╟─23d16d54-0fa2-5ede-91eb-b1f487587ece
# ╠═bd3aa363-2944-518d-b45e-3b097d33979a
# ╟─737838d0-dd06-5699-92d0-71b4b685a2c5
# ╠═2e831d56-7f03-5bfd-9e4a-84745b97f121
# ╠═bf465c00-4efc-5e6e-9af4-30526a3e5dc9
# ╠═5050a549-d0f5-53dd-9bfb-f0aaa7960194
# ╟─a50e18de-926e-56fa-869d-08b3ff0df5d0
# ╠═edbfb0b9-d0cd-5cff-ad77-edc7c978d419
# ╠═44e9d408-64ca-5f4a-98b0-a8c35d3f88e7
# ╟─c35902a7-15de-568d-ab2a-10d073c18009
# ╟─bc0b8e07-a1c4-5960-9508-576d9977593d
# ╟─b5885ed4-f2b5-5014-a0d6-f38b5fdd448a
# ╠═7e891de3-9054-540a-8a68-0204421fb57a
# ╟─fdb936aa-0ffc-5273-a5cf-29f9b55295cb
# ╠═cb34ee7c-747c-57ed-b7b5-d3c4513dca8b
# ╟─a08cd759-652f-56b4-917e-fc0b7c3e9612
# ╠═257a19ea-4d51-5ff0-953e-ec351e8de275
# ╠═357c6c4a-46b6-5c74-93b3-ea895bde867c
# ╟─be66f0e6-fe34-5000-8bc4-0083c693f4d6
# ╠═427b9de7-8a9f-5801-9be6-b0eebacc3fe2
# ╠═75fb8994-c29a-54b3-be46-e041bb64c5fc
# ╠═6c1ca52a-97b7-509f-b856-5553a7ea8be6
# ╠═f47a0ed1-5454-5988-b5c1-2fb1aafa3a0e
# ╠═4e7d49ff-97fe-566c-b549-fa5a64a66898
# ╟─ed19e77f-7b70-59d8-8e22-0135d2e031a3
# ╠═5b835211-2898-5ed4-ba38-6ea1ea064e86
# ╟─d0f23492-f1fd-5f58-b4e8-3ccb9ca6b93d
# ╠═7eb12e71-48d7-5127-b60e-8aeea537585c
# ╠═2ebee70b-e506-53c4-8aaf-6a431f59a9bd
# ╟─63acaeef-3cd8-5352-89cb-d597c8dff75e
# ╠═b9700062-d7ba-5610-a27b-e7df25a6b848
# ╠═de2e280b-d360-5905-8a18-0463408b7e8a
# ╟─b44719dc-266b-54f9-a105-a70f37031d46
# ╠═8324a21e-ae0c-5bca-8657-27b20015dd97
# ╟─d247ae2e-c91d-5875-bc07-d3a27f5f127e
# ╟─7f31a65e-8cf5-575e-9097-c7f4571b0807
# ╠═800eb8e3-4645-5ca4-bfbb-3ab15b82f18c
# ╟─719106ef-a1a7-5f45-b2f7-75327907949c
# ╠═2a2a172e-2a8b-5e5c-b395-f5db7df10826
# ╟─21b989ff-3f8c-5bce-a453-c4ae68b105b4
# ╠═d40fd75c-78e6-56bf-ba1f-5b9b73b49228
# ╟─a439622e-0c73-510b-9266-47cffbd8c10a
# ╠═3407f880-16e0-5b47-b178-b7e38b8cd989
# ╟─020db7d3-1ba7-5aa3-8560-52fafd4fbd9a
# ╟─6273af34-ae2c-5d33-a3f5-ceaf8310fcb9
# ╠═dc8ab4d8-e976-5087-a190-f8d98a0e368e
# ╟─429e3d13-8dac-5951-bde5-ef9981881e5c
# ╠═f95ca76a-6809-5f63-93e1-89e12c66bc2d
# ╟─93c9f80a-c5d1-5198-a6b5-2d16cc4f6bf5
# ╠═a12671f2-539f-5a22-a17c-99a496639cd3
# ╟─f24187da-558e-5d34-b51e-c883017455b3
# ╟─fd1928e5-e37b-54be-983f-e05325c93e9e
# ╠═55c48b47-ad3f-5b45-83b9-fdb4eada192d
# ╠═31d20f94-46a0-5d24-87a3-8ecc58d1d11c
# ╟─03b74e15-18d1-5564-9d85-78bb10a158df
# ╠═4ee72079-4d10-5192-9fba-016330cac3e9
