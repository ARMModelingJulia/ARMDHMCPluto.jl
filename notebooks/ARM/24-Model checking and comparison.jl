### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ aff6070e-83c1-5af2-8cd2-d33a59cf1969
using Pkg

# ╔═╡ fb3d3524-3f75-55f6-9f08-8106d90494ad
Pkg.activate(expanduser("~/.julia/dev/ARMDHMCPluto"))

# ╔═╡ 43679c54-f043-513a-9ebe-f302260033af
begin
    # Specific to this notebook
    using GLM
    using Optim: Optim, optimize
    using Random

    # Graphics related
    using CairoMakie

    # Include basic packages
    using ARMModeling, DynamicHMC, TransformVariables
end

# ╔═╡ 9d949351-877b-5851-b55a-036ce56486b8
md"## 24-Model checking and comparison."

# ╔═╡ 612a00f5-b37c-58e7-a785-384620e7fe9a
md" ###### Widen the cells."

# ╔═╡ f43c88fc-a050-5b5c-a5c1-5cd36d081a54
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

# ╔═╡ 7a989c3f-8f9d-59be-a43b-f5d542102124
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ 998f1a38-7630-5fad-8768-31cf42ff6f34
md"""
This is the DynamicHMC version of the chapter 24 notebook in ARMCmdStanPluto.jl. Below each Stan program is its translation: a struct with the data, a method that returns the log density, and a transformation with the constraints of the parameters.

The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation.
"""

# ╔═╡ a30bd237-4a68-5a2c-bdd2-12015e979740
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ dd0cb90f-adbb-5fec-b254-0b187860fc05
if compare_stan
	using CmdStan
end

# ╔═╡ 8abb91d5-48a0-53f6-9967-c062ab0b2607
md"""
This notebook follows the scripts of section 24.2.
"""

# ╔═╡ 2188f383-f266-55c0-bb62-dc54088c90de
md"### 24.2 Example: a behavioral learning experiment."

# ╔═╡ 61b044d3-ca99-51f2-b25c-1af6a21e73cd
md"In each of 25 trials, 30 dogs could avoid a shock by jumping over a barrier in time. `y[j, t]` is 1 if dog `j` got a shock in trial `t` and 0 if it avoided the shock."

# ╔═╡ e75e3482-1cd7-5224-8f37-2a250ede6aa3
begin
	dogs = CSV.read(arm_datadir("dogs", "dogs.csv"), DataFrame)
	y = Matrix{Int}(dogs[:, r"^trial_"])
	n_dogs, n_trials = size(y)
	(; n_dogs, n_trials, shocks=sum(y))
end

# ╔═╡ f255b8ee-c3b4-581f-b08e-847daf98fb32
md" ##### The predictors are the numbers of earlier shocks and avoidances of the dog."

# ╔═╡ b4fa723b-cb5a-553e-a719-b86a1cb6b563
begin
	n_shock = hcat(zeros(Int, n_dogs), cumsum(y; dims=2)[:, 1:end-1])
	n_avoid = hcat(zeros(Int, n_dogs), cumsum(1 .- y; dims=2)[:, 1:end-1])
end;

# ╔═╡ 10fbc83c-9eca-5173-8274-0892531c77bb
md" #### The logistic regression model."

# ╔═╡ 296f2f7b-cb04-5f5a-8ec9-fb48294d16fe
logit_stan = "
data {
	int<lower=1> n_dogs;
	int<lower=2> n_trials;
	array[n_dogs, n_trials] int<lower=0, upper=1> y;
	matrix[n_dogs, n_trials] n_avoid;
	matrix[n_dogs, n_trials] n_shock;
}
parameters {
	real b_0;
	real b_1;
	real b_2;
}
model {
	for (j in 1:n_dogs)
		y[j] ~ bernoulli_logit(b_0 + b_1 * n_avoid[j]' + b_2 * n_shock[j]');
}";

# ╔═╡ bac1bd5e-4eba-5d7a-bd06-49ecd48f902a
begin
	struct Logit
		y::Matrix{Int}
		n_avoid::Matrix{Int}
		n_shock::Matrix{Int}
	end

	(m::Logit)(θ) = sum(logpdf.(BernoulliLogit.(θ.b_0 .+ θ.b_1 .* m.n_avoid .+ θ.b_2 .* m.n_shock), m.y))
end

# ╔═╡ 156b6371-98b9-59c5-80c3-48aa79030e02
begin
	fit_logit = dhmc_sample(Logit(y, n_avoid, n_shock), as((b_0=asℝ, b_1=asℝ, b_2=asℝ)))
	post_logit = posterior_df(fit_logit)
	dhmc_summary(fit_logit)
end

# ╔═╡ 9ee3263c-ca4d-5fec-8577-20d2faf1136e
begin
	dogs_long = DataFrame(; y=vec(y), n_avoid=vec(n_avoid), n_shock=vec(n_shock))
	logit_glm = glm(@formula(y ~ n_avoid + n_shock), dogs_long, Binomial())
end

# ╔═╡ 917ccfdd-7351-5cf7-a7f5-17dce46fecfd
compare_estimates(logit_glm, post_logit, [:b_0, :b_1, :b_2]; label="dhmc")

# ╔═╡ 306ab5e3-2961-557c-b22e-dd57cbc7a72f
md" #### Predictive replications."

# ╔═╡ f9022200-d811-55b5-9da4-fbbc02874725
md"A replicated data set has 30 new dogs. Their shocks and avoidances are simulated trial by trial, because the probability of a shock depends on the earlier trials of the replicated dog, not on those of the real dog. `prob(j, n_avoid, n_shock)` is the probability of a shock for dog `j`."

# ╔═╡ 744319d7-7e5a-55cb-a1da-2257b992cd24
function replicate_dogs(prob)
	y_rep = zeros(Int, n_dogs, n_trials)
	for j in 1:n_dogs
		avoided, shocked = 0, 0
		for t in 1:n_trials
			y_rep[j, t] = rand() < prob(j, avoided, shocked)
			shocked += y_rep[j, t]
			avoided += 1 - y_rep[j, t]
		end
	end
	y_rep
end

# ╔═╡ 48aceb1b-6147-59b2-b46d-84880b81180e
begin
	Random.seed!(242)
	draws_20 = rand(1:nrow(post_logit), 20)            # 20 draws from the posterior distribution
	logit_rep = map(draws_20) do s
		b_0, b_1, b_2 = post_logit[s, [:b_0, :b_1, :b_2]]
		replicate_dogs((j, avoided, shocked) -> 1 / (1 + exp(-(b_0 + b_1 * avoided + b_2 * shocked))))
	end
end;

# ╔═╡ 8930a842-d295-5fe5-9826-a23217548b2e
md" #### Direct comparison of simulated to real data."

# ╔═╡ 24083aae-0c10-57c8-920f-59f36b0bbd0c
md"The dogs are sorted by the trial of their last shock. A black square is a shock."

# ╔═╡ 946eb1df-a954-5b4f-a750-1b19cc47b4f4
begin
	last_shock(row) = something(findlast(==(1), row), 0)
	dogsort(y) = y[sortperm([last_shock(row) for row in eachrow(y)]), :]
	function plot_dogs(pairs)
		f = Figure(; size=(1000, 350))
		for (col, (title, data)) in enumerate(pairs)
			ax = Axis(f[1, col]; title, xlabel="trial", ylabel=col == 1 ? "dog" : "", yreversed=true)
			heatmap!(ax, 0:(n_trials-1), 1:n_dogs, permutedims(dogsort(data)); colormap=[:white, :black], colorrange=(0, 1))
		end
		f
	end
	plot_dogs(["real dogs" => y, "replicated, logistic model" => logit_rep[1], "another replication" => logit_rep[2]])
end

# ╔═╡ e11da2af-9af3-5ee1-8ef9-9d32e11a47eb
md" #### More focused model checks."

# ╔═╡ 523da5a5-2f11-5fe4-8ca4-e683dd80b03d
md" ###### Figure 24.2. The proportion of avoidances in each trial, and the difference between the data and the replications."

# ╔═╡ f6de2567-5dc5-5428-92d2-45777f978d92
begin
	test(data) = vec(mean(1 .- data; dims=1))
	function plot_check(reps, title)
		f = Figure(; size=(900, 350))
		ax = Axis(f[1, 1]; title="data and replicated data\n($title)", xlabel="Time", ylabel="Proportion of avoidances", limits=(0, 24, 0, 1))
		for r in reps
			lines!(ax, 0:(n_trials-1), test(r); color=:gray, linewidth=0.5)
		end
		lines!(ax, 0:(n_trials-1), test(y); color=:black, linewidth=3)
		ax = Axis(f[1, 2]; title="data minus replicated data\n($title)", xlabel="Time", limits=(0, 24, -0.5, 0.5))
		for r in reps
			lines!(ax, 0:(n_trials-1), test(y) .- test(r); color=:gray, linewidth=0.5)
		end
		hlines!(ax, 0; color=:black, linewidth=3)
		f
	end
	plot_check(logit_rep, "logit link")
end

# ╔═╡ 5ae73bf5-743a-5085-9fbe-439cb5f26b69
md"The logistic model predicts too many avoidances in the first trials: no dog avoided the first shock. It also misses the fast improvement after that."

# ╔═╡ 41ab4248-e901-51b8-a353-3af0f57018ac
md" #### A model with a logarithmic link."

# ╔═╡ f03faeab-f316-5be5-a3cf-f58e8f0b8d20
md"`Pr(shock) = exp(b_1 * n_avoid + b_2 * n_shock)`. Without a constant, the probability is 1 in the first trial, so that trial adds nothing to the likelihood. Both coefficients are negative. The upper limit of the prior of `b_2` in the Bugs code should be 0, with the lower limit -100."

# ╔═╡ 98925117-f919-57e0-bddc-bbacf8e4c19a
log_stan = "
data {
	int<lower=1> n_dogs;
	int<lower=2> n_trials;
	array[n_dogs, n_trials] int<lower=0, upper=1> y;
	matrix[n_dogs, n_trials] n_avoid;
	matrix[n_dogs, n_trials] n_shock;
}
parameters {
	real<lower=-100, upper=0> b_1;
	real<lower=-100, upper=0> b_2;
}
model {
	for (j in 1:n_dogs)
		y[j, 2:] ~ bernoulli(exp(b_1 * n_avoid[j, 2:]' + b_2 * n_shock[j, 2:]'));
}";

# ╔═╡ 720fac19-e7da-55fc-84de-031508bdcea9
begin
	struct Log
		y::Matrix{Int}
		n_avoid::Matrix{Int}
		n_shock::Matrix{Int}
	end

	# The log probability of `y`, for a shock with probability `exp(eta)`. `log1mexp(eta)` is `log(1 - exp(eta))`
	log_link_lpmf(y, eta) = y == 1 ? eta : log1mexp(eta)

	# Without the first trial, in which the probability is 1
	(m::Log)(θ) = sum(log_link_lpmf.(m.y[:, 2:end], θ.b_1 .* m.n_avoid[:, 2:end] .+ θ.b_2 .* m.n_shock[:, 2:end]))
end

# ╔═╡ 988c0bf4-d587-5b39-b184-1d66b727af72
begin
	log_model = Log(y, n_avoid, n_shock)
	# `as_interval(-100, 0)` is Stan's `<lower=-100, upper=0>`
	fit_log = dhmc_sample(log_model, as((b_1=as_interval(-100, 0), b_2=as_interval(-100, 0))); init=(b_1=-0.2, b_2=-0.1))
	post_log = posterior_df(fit_log)
	dhmc_summary(fit_log)
end

# ╔═╡ bfd76d02-f004-51eb-932b-5af1f60af2d1
md" ##### The maximum likelihood estimate, with Optim.jl. The coefficients are optimized as `log(-b)`, so they stay negative."

# ╔═╡ 5d37fdca-6239-57b2-8b6d-f9c3fc1d3f56
begin
	mle_log = optimize(v -> -log_model((b_1=-exp(v[1]), b_2=-exp(v[2]))), log.([0.2, 0.1]))
	(; b_1=-exp(Optim.minimizer(mle_log)[1]), b_2=-exp(Optim.minimizer(mle_log)[2]))
end

# ╔═╡ 0e2dca1d-ebe8-5812-9023-d1e4aa60fc8a
begin
	Random.seed!(243)
	log_rep = map(draws_20) do s
		b_1, b_2 = post_log[s, [:b_1, :b_2]]
		replicate_dogs((j, avoided, shocked) -> exp(b_1 * avoided + b_2 * shocked))
	end
	plot_check(log_rep, "log link")
end

# ╔═╡ b6b46902-e3f0-5a3d-9686-cc59b99723f4
md"This model fits the average learning curve better, above all in the first 10 trials. An avoidance teaches a dog more than a shock: `b_1` is about 3 times as large as `b_2`."

# ╔═╡ 7c60279b-89fb-5ede-bf5c-d03f26398135
md" #### Checking the variation between the dogs."

# ╔═╡ 1fa5a3f9-95b3-5447-ae08-7e4834721a87
md"The logistic and logarithmic models have the same coefficients for all dogs. Two summaries of the variation between the dogs show whether that is realistic: the standard deviation of the number of shocks per dog, and that of the trial of the last shock. `p` is the proportion of replications with at least as much variation as in the data."

# ╔═╡ 246eec34-d1b2-5de0-b6a7-c92f424a02df
begin
	dog_checks(data) = (sd_shocks=std(vec(sum(data; dims=2))), sd_last_shock=std([last_shock(row) for row in eachrow(data)]))
	function check_table(pairs)
		rows = map(pairs) do (model, reps)
			t = dog_checks.(reps)
			(; model, sd_shocks=round(mean(first.(t)); digits=2), p_shocks=mean(first.(t) .>= dog_checks(y).sd_shocks),
				sd_last_shock=round(mean(last.(t)); digits=2), p_last_shock=mean(last.(t) .>= dog_checks(y).sd_last_shock))
		end
		DataFrame([(model="data", sd_shocks=round(dog_checks(y).sd_shocks; digits=2), p_shocks=missing, sd_last_shock=round(dog_checks(y).sd_last_shock; digits=2), p_last_shock=missing); rows])
	end
	check_table(["logit" => logit_rep, "log" => log_rep])
end

# ╔═╡ 7f5179d8-f7e1-566d-bc75-aa074e0f4f61
md" #### A multilevel model with the same effect of shocks and avoidances."

# ╔═╡ cc4ec5ab-1eee-5ce4-af01-0e7808f550ab
md"Each dog has its own learning rate: `Pr(shock) = exp(b[j] * (n_avoid + n_shock))`, so the probability goes down by the same factor in each trial. `-b[j]` has a lognormal distribution."

# ╔═╡ f1dd9057-bb95-534a-95ce-f794770283c7
rate_stan = "
data {
	int<lower=1> n_dogs;
	int<lower=2> n_trials;
	array[n_dogs, n_trials] int<lower=0, upper=1> y;
	matrix[n_dogs, n_trials] n_avoid;
	matrix[n_dogs, n_trials] n_shock;
}
parameters {
	real mu_b;
	real<lower=0> sigma_b;
	vector[n_dogs] eta;
}
transformed parameters {
	vector<upper=0>[n_dogs] b = -exp(mu_b + sigma_b * eta);
}
model {
	eta ~ std_normal();
	mu_b ~ normal(0, 100);
	sigma_b ~ normal(0, 1);
	for (j in 1:n_dogs)
		y[j, 2:] ~ bernoulli(exp(b[j] * (n_avoid[j, 2:] + n_shock[j, 2:])'));
}";

# ╔═╡ de1ffd34-da25-5a24-b7ac-1a7a7eaa109a
begin
	struct Rate
		y::Matrix{Int}
		n_avoid::Matrix{Int}
		n_shock::Matrix{Int}
	end

	learning_rates(::Rate, θ) = -exp.(θ.mu_b .+ θ.sigma_b .* θ.eta)

	(m::Rate)(θ) = sum(logpdf.(Normal(), θ.eta)) + logpdf(Normal(0, 100), θ.mu_b) + logpdf(Normal(0, 1), θ.sigma_b) +
		sum(log_link_lpmf.(m.y[:, 2:end], learning_rates(m, θ) .* (m.n_avoid .+ m.n_shock)[:, 2:end]))
end

# ╔═╡ e100fd4b-4c46-59fd-b425-d0febd7a185f
md" #### The full multilevel model."

# ╔═╡ 2ecd5a34-e684-5098-a058-8bc350d57960
md"Both coefficients vary between the dogs, with a bivariate lognormal distribution. The Bugs code gives only the first element of the covariance matrix; here it has two standard deviations and a correlation."

# ╔═╡ d46d03d6-2235-55ea-8c43-d60e291f231e
full_stan = "
data {
	int<lower=1> n_dogs;
	int<lower=2> n_trials;
	array[n_dogs, n_trials] int<lower=0, upper=1> y;
	matrix[n_dogs, n_trials] n_avoid;
	matrix[n_dogs, n_trials] n_shock;
}
parameters {
	vector[2] mu_b;
	vector<lower=0>[2] sigma_b;
	cholesky_factor_corr[2] L_b;
	matrix[2, n_dogs] eta;
}
transformed parameters {
	matrix<upper=0>[2, n_dogs] b = -exp(rep_matrix(mu_b, n_dogs) + diag_pre_multiply(sigma_b, L_b) * eta);
}
model {
	to_vector(eta) ~ std_normal();
	mu_b ~ normal(0, 100);
	sigma_b ~ normal(0, 1);
	L_b ~ lkj_corr_cholesky(2);
	for (j in 1:n_dogs)
		y[j, 2:] ~ bernoulli(exp(b[1, j] * n_avoid[j, 2:]' + b[2, j] * n_shock[j, 2:]'));
}
generated quantities {
	real rho_b = L_b[2, 1];
}";

# ╔═╡ b0bab340-4e2b-5812-a628-fcea1e91d213
begin
	struct Full
		y::Matrix{Int}
		n_avoid::Matrix{Int}
		n_shock::Matrix{Int}
	end

	# The two learning rates of each dog
	function learning_rates(::Full, θ)
		(; mu_b, sigma_b, rho_b, eta_1, eta_2) = θ
		(b_1=-exp.(mu_b[1] .+ sigma_b[1] .* eta_1),
			b_2=-exp.(mu_b[2] .+ sigma_b[2] .* (rho_b .* eta_1 .+ sqrt(1 - rho_b^2) .* eta_2)))
	end

	function (m::Full)(θ)
		(; b_1, b_2) = learning_rates(m, θ)
		sum(logpdf.(Normal(), θ.eta_1)) + sum(logpdf.(Normal(), θ.eta_2)) +
			sum(logpdf.(Normal(0, 100), θ.mu_b)) + sum(logpdf.(Normal(0, 1), θ.sigma_b)) +
			log1p(-θ.rho_b^2) +                  # `lkj_corr_cholesky(2)`, for a 2×2 correlation matrix
			sum(log_link_lpmf.(m.y[:, 2:end], b_1 .* m.n_avoid[:, 2:end] .+ b_2 .* m.n_shock[:, 2:end]))
	end
end

# ╔═╡ 30a610e7-f590-52c1-8959-d3b06b6b38a4
begin
	rate = Rate(y, n_avoid, n_shock)
	# ReverseDiff is faster than the default ForwardDiff for models with many parameters
	fit_rate = dhmc_sample(rate, as((mu_b=asℝ, sigma_b=asℝ₊, eta=as(Vector, n_dogs))); delta=0.95, ad=:ReverseDiff,
		init=(mu_b=-2.0, sigma_b=0.3, eta=zeros(n_dogs)))
	post_rate = posterior_df(θ -> (; b=learning_rates(rate, θ)), fit_rate)
	dhmc_summary(post_rate, [:mu_b, :sigma_b])
end

# ╔═╡ 09246126-787d-52e4-8f12-67efab5b82d3
begin
	Random.seed!(244)
	rate_rep = map(draws_20) do s
		b = -exp.(post_rate.mu_b[s] .+ post_rate.sigma_b[s] .* randn(n_dogs))      # new dogs
		replicate_dogs((j, avoided, shocked) -> exp(b[j] * (avoided + shocked)))
	end
	plot_check(rate_rep, "log link, varying b")
end

# ╔═╡ de8b81d0-d20c-591d-8b60-cdeb265d0b7a
begin
	full = Full(y, n_avoid, n_shock)
	t_full = as((mu_b=as(Vector, 2), sigma_b=as(Vector, asℝ₊, 2), rho_b=as_interval(-1, 1), eta_1=as(Vector, n_dogs), eta_2=as(Vector, n_dogs)))
	fit_full = dhmc_sample(full, t_full; delta=0.99, ad=:ReverseDiff,
		init=(mu_b=[-1.5, -2.5], sigma_b=[0.3, 0.3], rho_b=0.0, eta_1=zeros(n_dogs), eta_2=zeros(n_dogs)))
	post_full = posterior_df(θ -> learning_rates(full, θ), fit_full)
	dhmc_summary(post_full, [:mu_b, :sigma_b, :rho_b])
end

# ╔═╡ 9c28ba90-22f2-5733-904e-e4958603c457
begin
	Random.seed!(245)
	full_rep = map(draws_20) do s
		p = post_full[s, :]
		z_1, z_2 = randn(n_dogs), randn(n_dogs)
		b_1 = -exp.(p["mu_b.1"] .+ p["sigma_b.1"] .* z_1)
		b_2 = -exp.(p["mu_b.2"] .+ p["sigma_b.2"] .* (p.rho_b .* z_1 .+ sqrt(1 - p.rho_b^2) .* z_2))
		replicate_dogs((j, avoided, shocked) -> exp(b_1[j] * avoided + b_2[j] * shocked))
	end
	plot_check(full_rep, "log link, varying b_1 and b_2")
end

# ╔═╡ 4e51dcc2-3d48-5f96-8cf1-9d65b21750fb
check_table(["logit" => logit_rep, "log" => log_rep, "log, varying b" => rate_rep, "log, varying b_1 and b_2" => full_rep])

# ╔═╡ fc67fab2-d2a4-5aee-8e77-434d866b2ef8
md"The number of shocks per dog varies in the real data about as much as in the replications of every model. The trial of the last shock varies less in the real data than in all 20 replications of the two multilevel models: these models let a few slow dogs get shocks for longer than any real dog did. So the data give little evidence that the dogs differ in how fast they learn. With only 20 replications, the proportions are rough."

# ╔═╡ 56ba8fc7-cfc6-58e5-910b-446da4d10ca0
plot_dogs(["real dogs" => y, "replicated, log link" => log_rep[1], "replicated, full multilevel model" => full_rep[1]])



# ╔═╡ 13906a0d-082b-51f9-800e-0d969665ab62
md" ### Comparison with Stan."

# ╔═╡ ed2cd0fd-6b92-5f28-b76c-f94782490de0
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ ce7eaa79-3b3a-533d-9a51-3cc3c708aca6
stan_results = if compare_stan
	dogs_data = (; n_dogs, n_trials, y, n_avoid, n_shock)
	# The Stan program has the two learning rates in one matrix, `b[1, j]` and `b[2, j]`
	full_b = rename(post_full, [["b_1.$j" => "b.1.$j" for j in 1:n_dogs]; ["b_2.$j" => "b.2.$j" for j in 1:n_dogs]])
	[
		compare_with_stan("logistic", logit_stan, dogs_data, post_logit),
		compare_with_stan("logarithmic", log_stan, dogs_data, post_log; init=(b_1=-0.2, b_2=-0.1)),
		compare_with_stan("one learning rate per dog", rate_stan, dogs_data, post_rate; params=[:mu_b, :sigma_b, :b], method=Sample(; delta=0.95),
			init=(mu_b=-2.0, sigma_b=0.3, eta=zeros(n_dogs))),
		compare_with_stan("two learning rates per dog", full_stan, dogs_data, full_b; params=[:mu_b, :sigma_b, :rho_b, :b], method=Sample(; delta=0.99),
			init=(mu_b=[-1.5, -2.5], sigma_b=[0.3, 0.3], L_b=[1.0 0; 0 1], eta=zeros(2, n_dogs))),
	]
end;

# ╔═╡ dd2da5f3-4fe5-5280-99c5-4f76ab1705d4
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ 1f5f3190-3385-571c-98e3-d5c2718a1861
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ f134b03a-1060-536b-8651-64fd19cbdbdc
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─9d949351-877b-5851-b55a-036ce56486b8
# ╟─612a00f5-b37c-58e7-a785-384620e7fe9a
# ╠═f43c88fc-a050-5b5c-a5c1-5cd36d081a54
# ╟─7a989c3f-8f9d-59be-a43b-f5d542102124
# ╠═aff6070e-83c1-5af2-8cd2-d33a59cf1969
# ╠═fb3d3524-3f75-55f6-9f08-8106d90494ad
# ╠═43679c54-f043-513a-9ebe-f302260033af
# ╟─998f1a38-7630-5fad-8768-31cf42ff6f34
# ╠═a30bd237-4a68-5a2c-bdd2-12015e979740
# ╠═dd0cb90f-adbb-5fec-b254-0b187860fc05
# ╟─8abb91d5-48a0-53f6-9967-c062ab0b2607
# ╟─2188f383-f266-55c0-bb62-dc54088c90de
# ╟─61b044d3-ca99-51f2-b25c-1af6a21e73cd
# ╠═e75e3482-1cd7-5224-8f37-2a250ede6aa3
# ╟─f255b8ee-c3b4-581f-b08e-847daf98fb32
# ╠═b4fa723b-cb5a-553e-a719-b86a1cb6b563
# ╟─10fbc83c-9eca-5173-8274-0892531c77bb
# ╠═296f2f7b-cb04-5f5a-8ec9-fb48294d16fe
# ╠═bac1bd5e-4eba-5d7a-bd06-49ecd48f902a
# ╠═156b6371-98b9-59c5-80c3-48aa79030e02
# ╠═9ee3263c-ca4d-5fec-8577-20d2faf1136e
# ╠═917ccfdd-7351-5cf7-a7f5-17dce46fecfd
# ╟─306ab5e3-2961-557c-b22e-dd57cbc7a72f
# ╟─f9022200-d811-55b5-9da4-fbbc02874725
# ╠═744319d7-7e5a-55cb-a1da-2257b992cd24
# ╠═48aceb1b-6147-59b2-b46d-84880b81180e
# ╟─8930a842-d295-5fe5-9826-a23217548b2e
# ╟─24083aae-0c10-57c8-920f-59f36b0bbd0c
# ╠═946eb1df-a954-5b4f-a750-1b19cc47b4f4
# ╟─e11da2af-9af3-5ee1-8ef9-9d32e11a47eb
# ╟─523da5a5-2f11-5fe4-8ca4-e683dd80b03d
# ╠═f6de2567-5dc5-5428-92d2-45777f978d92
# ╟─5ae73bf5-743a-5085-9fbe-439cb5f26b69
# ╟─41ab4248-e901-51b8-a353-3af0f57018ac
# ╟─f03faeab-f316-5be5-a3cf-f58e8f0b8d20
# ╠═98925117-f919-57e0-bddc-bbacf8e4c19a
# ╠═720fac19-e7da-55fc-84de-031508bdcea9
# ╠═988c0bf4-d587-5b39-b184-1d66b727af72
# ╟─bfd76d02-f004-51eb-932b-5af1f60af2d1
# ╠═5d37fdca-6239-57b2-8b6d-f9c3fc1d3f56
# ╠═0e2dca1d-ebe8-5812-9023-d1e4aa60fc8a
# ╟─b6b46902-e3f0-5a3d-9686-cc59b99723f4
# ╟─7c60279b-89fb-5ede-bf5c-d03f26398135
# ╟─1fa5a3f9-95b3-5447-ae08-7e4834721a87
# ╠═246eec34-d1b2-5de0-b6a7-c92f424a02df
# ╟─7f5179d8-f7e1-566d-bc75-aa074e0f4f61
# ╟─cc4ec5ab-1eee-5ce4-af01-0e7808f550ab
# ╠═f1dd9057-bb95-534a-95ce-f794770283c7
# ╠═de1ffd34-da25-5a24-b7ac-1a7a7eaa109a
# ╠═30a610e7-f590-52c1-8959-d3b06b6b38a4
# ╠═09246126-787d-52e4-8f12-67efab5b82d3
# ╟─e100fd4b-4c46-59fd-b425-d0febd7a185f
# ╟─2ecd5a34-e684-5098-a058-8bc350d57960
# ╠═d46d03d6-2235-55ea-8c43-d60e291f231e
# ╠═b0bab340-4e2b-5812-a628-fcea1e91d213
# ╠═de8b81d0-d20c-591d-8b60-cdeb265d0b7a
# ╠═9c28ba90-22f2-5733-904e-e4958603c457
# ╠═4e51dcc2-3d48-5f96-8cf1-9d65b21750fb
# ╟─fc67fab2-d2a4-5aee-8e77-434d866b2ef8
# ╠═56ba8fc7-cfc6-58e5-910b-446da4d10ca0
# ╟─13906a0d-082b-51f9-800e-0d969665ab62
# ╟─ed2cd0fd-6b92-5f28-b76c-f94782490de0
# ╠═ce7eaa79-3b3a-533d-9a51-3cc3c708aca6
# ╠═dd2da5f3-4fe5-5280-99c5-4f76ab1705d4
# ╟─1f5f3190-3385-571c-98e3-d5c2718a1861
# ╠═f134b03a-1060-536b-8651-64fd19cbdbdc
