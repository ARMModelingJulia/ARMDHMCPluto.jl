### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 2d883582-241c-54eb-8c36-de17b4bc6edb
using Pkg

# ╔═╡ 5f13f8f5-99f5-5858-8a39-1a86c9c2b920
Pkg.activate(expanduser("~/.julia/dev/ARMDHMCPluto"))

# ╔═╡ 2e521534-b5ac-5e92-972d-0129beb82fed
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

# ╔═╡ 25a673ca-8479-528a-9e21-5797dbd69084
md"## 07-Simulation of probability models and statistical inferences."

# ╔═╡ dd44fe4c-efea-5b23-866e-5482d3d04943
md" ###### Widen the cells."

# ╔═╡ b298a303-d6ae-55be-9065-888f81c091a5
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

# ╔═╡ 22360e4a-7d0b-53d3-8162-5ceda99c80d9
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ 7bc7c114-da6c-5797-8b40-e2d9e3d565b1
md"""
This is the DynamicHMC version of the chapter 7 notebook in ARMCmdStanPluto.jl. Below each Stan program is its translation: a struct with the data, a method that returns the log density, and a transformation with the constraints of the parameters.

The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation.
"""

# ╔═╡ 0fc1a361-5f80-5d5d-8a13-f9f0648b3cf8
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ a5f40921-8770-5b7a-a4de-8032f1f6c007
if compare_stan
	using CmdStan
end

# ╔═╡ 8873c88d-5af9-53e6-b6fe-b9c228af3053
md"""
This notebook follows the R scripts `7.1_Simulation of probability models.R` to `7.4_Predictive simulation for glm.R`.

In the book, `sim` draws the coefficients of a fitted regression from their approximate distribution. Here those draws are the posterior draws of a DynamicHMC fit. The models have flat priors, so the results should be close to those of `sim`.
"""

# ╔═╡ 253dc3b0-da35-519a-9c01-39354ece59af
md"### 7.1 Simulation of probability models."

# ╔═╡ 6898952c-738b-5135-bc84-2a084203caf2
md" ##### How many girls in 400 births?"

# ╔═╡ 74ddaef7-11fc-587c-a394-8aadfe597772
Random.seed!(71);

# ╔═╡ 3596cd1b-1aa9-55d5-9d06-94aea65681e7
rand(Binomial(400, 0.488))

# ╔═╡ 49700df7-00d1-5f4c-a9d0-56628f1ac1ad
function plot_histogram(x, xlabel; bins=20)
	f = Figure(; size=(700, 350))
	ax = Axis(f[1, 1]; xlabel, ylabel="Simulations")
	hist!(ax, x; bins, color=:lightgray, strokewidth=1)
	f
end

# ╔═╡ 581affce-abf9-5007-8ba2-e3fef547672c
begin
	n_girls = rand(Binomial(400, 0.488), 1000)
	plot_histogram(n_girls, "Number of girls in 400 births")
end

# ╔═╡ 51290455-da38-5c91-b204-2057e87d05a7
md" ##### Accounting for twins. Of 125 births, about 5 are fraternal twins, and one in 300 births is a pair of identical twins."

# ╔═╡ ffbf9356-ac68-515b-943a-5fe5b1f9156d
function girls_with_twins(n_births)
	sum(1:n_births) do _
		u = rand()
		if u < 1 / 25                    # fraternal twins
			rand(Binomial(2, 0.495))
		elseif u < 1 / 25 + 1 / 300      # identical twins
			2 * rand(Bernoulli(0.495))
		else                             # single birth
			Int(rand(Bernoulli(0.488)))
		end
	end
end

# ╔═╡ 137ec839-57d2-5372-9d0c-fcaa9fc908f5
begin
	n_girls_twins = [girls_with_twins(400) for _ in 1:1000]
	plot_histogram(n_girls_twins, "Number of girls in 400 births, with twins")
end

# ╔═╡ 6c9b0a6c-01e9-5f34-8455-f19783591160
DataFrame(model=["single births", "with twins"], mean=mean.([n_girls, n_girls_twins]), sd=std.([n_girls, n_girls_twins]))

# ╔═╡ fafa0d0f-4fa8-5a48-9874-d69e79cb4b23
md" ##### Heights of 10 adults: 52% women, with heights from normal(64.5, 2.7), and men from normal(69.1, 2.9). Figure 7.1 shows the average height."

# ╔═╡ 569c2b24-1fbe-5e69-a2f8-34f6dd43c81d
sim_heights(n_adults) = [rand(Bernoulli(0.52)) ? rand(Normal(64.5, 2.7)) : rand(Normal(69.1, 2.9)) for _ in 1:n_adults]

# ╔═╡ c944991a-4c14-5985-860c-f936e164296b
begin
	avg_height = [mean(sim_heights(10)) for _ in 1:1000]
	plot_histogram(avg_height, "Average height of 10 adults")
end

# ╔═╡ 19c7c464-4f32-5f84-810a-bb175796c490
begin
	max_height = [maximum(sim_heights(10)) for _ in 1:1000]
	plot_histogram(max_height, "Maximum height of 10 adults")
end

# ╔═╡ 063f8be4-9c97-5cc9-92f8-9ec0a0c998e3
md"### 7.2 Summarizing linear regressions using simulation: an informal Bayesian approach."

# ╔═╡ b5f4cf9b-e90b-565f-aa8b-478e4315e5a9
md"The model of log earnings with height, sex and their interaction, from section 4.4. `log_earn_new` is a prediction for a man of 68 inches."

# ╔═╡ acc40d78-614e-56c5-9c46-923ddc9895f0
begin
	heights = CSV.read(arm_datadir("earnings", "heights.csv"), DataFrame; missingstring="NA")
	heights = dropmissing(heights[:, [:earn, :height, :sex]])
	heights.male = 2 .- heights.sex
	heights.earn_pos = Int.(heights.earn .> 0)
	heights_pos = heights[heights.earn .> 0, :]
end

# ╔═╡ 4c9099e2-846c-5b85-8932-c7522284b9dd
earn_lm = lm(@formula(log(earn) ~ height + male + height & male), heights_pos)

# ╔═╡ e518b416-1d7d-510d-a5d4-7359b3c3ae68
earn_stan = "
data {
	int<lower=1> N;
	vector[N] height;
	vector[N] male;
	vector<lower=0>[N] earn;
}
transformed data {
	real h_mean = mean(height);
	vector[N] h = height - h_mean;      // centered, which makes sampling faster
	vector[N] log_earn = log(earn);
}
parameters {
	real a_c;
	real b_height;
	real b_male_c;
	real b_height_male;
	real<lower=0> sigma;
}
model {
	log_earn ~ normal(a_c + b_height * h + b_male_c * male + b_height_male * h .* male, sigma);
}
generated quantities {
	real a = a_c - b_height * h_mean;
	real b_male = b_male_c - b_height_male * h_mean;
	real log_earn_new = normal_rng(a + b_height * 68 + b_male + b_height_male * 68, sigma);
}";

# ╔═╡ 66378202-4adc-5c2c-b50c-50b44a4c0812
begin
	struct Earn
		h::Vector{Float64}
		male::Vector{Int}
		log_earn::Vector{Float64}
		h_mean::Float64
	end
	# The `transformed data` block
	Earn(df::DataFrame) = Earn(df.height .- mean(df.height), df.male, log.(df.earn), mean(df.height))

	function (m::Earn)(θ)
		(; a_c, b_height, b_male_c, b_height_male, sigma) = θ
		mu = a_c .+ b_height .* m.h .+ b_male_c .* m.male .+ b_height_male .* m.h .* m.male
		sum(logpdf.(Normal.(mu, sigma), m.log_earn))
	end
end

# ╔═╡ 69e646d9-6f36-5ce3-b210-d20a51ef5c9a
t_earn = as((a_c=asℝ, b_height=asℝ, b_male_c=asℝ, b_height_male=asℝ, sigma=asℝ₊))

# ╔═╡ 124a7f17-9a38-5964-ae20-3709ce492abb
begin
	earn = Earn(heights_pos)
	fit_earn = dhmc_sample(earn, t_earn)
	# The `generated quantities` block
	post_earn = posterior_df(fit_earn) do θ
		(; a_c, b_height, b_male_c, b_height_male, sigma) = θ
		a = a_c - b_height * earn.h_mean
		b_male = b_male_c - b_height_male * earn.h_mean
		log_earn_new = rand(Normal(a + b_height * 68 + b_male + b_height_male * 68, sigma))
		(; a, b_male, log_earn_new)
	end
	compare_estimates(earn_lm, post_earn, [:a, :b_height, :b_male, :b_height_male]; label="dhmc")
end

# ╔═╡ c3b30dd0-cd70-57d0-abba-d0f8afb13017
md" ##### 95% prediction interval for the earnings of a man of 68 inches: with least squares, and from the simulated predictions."

# ╔═╡ dbdd514c-8a09-56d8-8052-666a67584b64
let
	p = predict(earn_lm, DataFrame(height=[68.0], male=[1]); interval=:prediction, level=0.95)
	least_squares = exp.([only(p.prediction), only(p.lower), only(p.upper)])
	simulated = quantile(exp.(post_earn.log_earn_new), [0.5, 0.025, 0.975])
	DataFrame(quantity=["median", "2.5%", "97.5%"], least_squares=round.(least_squares; digits=-2), simulated=round.(simulated; digits=-2))
end

# ╔═╡ 24a042ef-cd61-5cb4-8df5-d86b34b1360d
md" ###### Figure 7.2. The simulated predictions on the log scale, and on the original scale up to 200,000 dollars."

# ╔═╡ 1c0e834f-2449-524e-a687-8a3930e9ea89
let
	f = Figure(; size=(1000, 350))
	ax1 = Axis(f[1, 1]; xlabel="log(earnings)")
	hist!(ax1, post_earn.log_earn_new; bins=30, color=:lightgray, strokewidth=1)
	ax2 = Axis(f[1, 2]; xlabel="earnings")
	hist!(ax2, filter(<(200_000), exp.(post_earn.log_earn_new)); bins=40, color=:lightgray, strokewidth=1)
	f
end

# ╔═╡ 031b8e29-bfbd-50e5-bed4-29530dc892c9
md" ##### Why simulation? The difference and the ratio of the earnings of a random man and a random woman, both 68 inches tall, are easy to simulate."

# ╔═╡ 8a6bd4be-fabc-5b83-8ef6-77fecf46a26d
let
	r = post_earn
	man = exp.(r.log_earn_new)
	woman = exp.(rand.(Normal.(r.a .+ 68 .* r.b_height, r.sigma)))
	(difference=round.(quantile(man .- woman, [0.025, 0.25, 0.5, 0.75, 0.975]); digits=-2),
		ratio=round.(quantile(man ./ woman, [0.025, 0.25, 0.5, 0.75, 0.975]); digits=2))
end

# ╔═╡ e8eeca8b-f2bd-51f9-bf26-84f5f43b20cf
md" ##### Uncertainty in the coefficients. The coefficient of height is `b_height` for women, and the sum of two parameters for men."

# ╔═╡ 79450590-7b6e-5a96-a452-1cad2dff7955
let
	height_men = post_earn.b_height .+ post_earn.b_height_male
	map([("height, women", post_earn.b_height), ("height, men", height_men)]) do (coefficient, x)
		lower, upper = round.(quantile(x, [0.025, 0.975]); digits=3)
		(; coefficient, mean=round(mean(x); digits=3), sd=round(std(x); digits=3), lower, upper)
	end |> DataFrame
end

# ╔═╡ 922bd758-6bad-5d48-8101-aa45e52d667a
md"### 7.3 Simulation for nonlinear predictions: congressional elections."

# ╔═╡ 37112e6d-6074-5128-93b2-05fb846e1dd7
begin
	congress = CSV.read(arm_datadir("congress", "congress.csv"), DataFrame)
	# Democratic share of the two-party vote; -9 is a missing value
	dem_share(d, r) = d == -9 || r == -9 ? missing : d / (d + r)
	congress.v = dem_share.(congress.dem_votes, congress.rep_votes)
	# The districts are in the same order in 1986, 1988 and 1990
	c86, c88, c90 = [congress[congress.year .== yr, :] for yr in (1986, 1988, 1990)]
	@assert c86.district == c88.district == c90.district && c86.state == c88.state == c90.state
	elections = DataFrame(v86=c86.v, v88=c88.v, v90=c90.v, inc88=c88.inc, inc90=c90.inc)
end

# ╔═╡ 63ed261a-5eaf-5573-8362-e18b18aff3cc
md" ###### Figure 7.3. The 1988 elections. The bars at the ends are uncontested districts."

# ╔═╡ e5f036c2-024e-52ff-958c-ceb1e0b49e09
let
	f = Figure(; size=(700, 350))
	ax = Axis(f[1, 1]; title="Congressional elections in 1988", xlabel="Democratic share of the two-party vote", ylabel="Districts")
	v = map(x -> x < 0.1 ? 0.0001 : x > 0.9 ? 0.9999 : x, skipmissing(elections.v88))
	hist!(ax, v; bins=0:0.05:1, color=:lightgray, strokewidth=1)
	f
end

# ╔═╡ 2c621e03-33c1-595b-96ef-a1baa0f18799
md" ##### The 1988 vote given the 1986 vote and incumbency (1 for a Democratic and -1 for a Republican incumbent, 0 for an open seat). Only districts that were contested in 1988 are used; uncontested elections in 1986 count as 0.25 or 0.75."

# ╔═╡ b0cca328-a963-5f00-9f25-e1080dade613
begin
	contested(v) = !ismissing(v) && 0.1 < v < 0.9
	adjust(v) = ismissing(v) ? missing : v < 0.1 ? 0.25 : v > 0.9 ? 0.75 : v
	elections.v86_adj = adjust.(elections.v86)
	fit_data = dropmissing(elections[contested.(elections.v88), [:v88, :v86_adj, :inc88]])
	vote_lm = lm(@formula(v88 ~ v86_adj + inc88), fit_data)
end

# ╔═╡ 41ecf9dd-e58f-5764-9142-33a462e68d02
vote_stan = "
data {
	int<lower=1> N;
	vector[N] v88;
	vector[N] v86;
	vector[N] inc88;
	// Districts in 1990
	int<lower=1> N_new;
	vector[N_new] v88_new;
	vector[N_new] inc90;
}
parameters {
	real a;
	real b_v86;
	real b_inc;
	real<lower=0> sigma;
}
model {
	v88 ~ normal(a + b_v86 * v86 + b_inc * inc88, sigma);
}
generated quantities {
	array[N_new] real v90 = normal_rng(a + b_v86 * v88_new + b_inc * inc90, sigma);
}";

# ╔═╡ 17637833-565c-5560-bcd0-d77326260850
begin
	struct Vote
		v88::Vector{Float64}
		v86::Vector{Float64}
		inc88::Vector{Int}
	end

	function (m::Vote)(θ)
		mu = θ.a .+ θ.b_v86 .* m.v86 .+ θ.b_inc .* m.inc88
		sum(logpdf.(Normal.(mu, θ.sigma), m.v88))
	end
end

# ╔═╡ 14eda441-4d65-5c49-983f-6545509e6c16
t_vote = as((a=asℝ, b_v86=asℝ, b_inc=asℝ, sigma=asℝ₊))

# ╔═╡ 8d73441e-8a8a-58ec-b693-610071c4e427
md"The script predicts the 1990 vote from the 1988 vote as it was, so without adjusting the uncontested districts. The 19 districts with a missing 1988 vote have no prediction, and don't count as Democratic."

# ╔═╡ 71a7645f-1a96-5b8c-ae20-b4fd648de6e1
begin
	pred_data = dropmissing(elections[:, [:v88, :inc90]])
	fit_vote = dhmc_sample(Vote(fit_data.v88, fit_data.v86_adj, fit_data.inc88), t_vote)
	# The `generated quantities` block
	post_vote = posterior_df(fit_vote) do θ
		(; v90=rand.(Normal.(θ.a .+ θ.b_v86 .* pred_data.v88 .+ θ.b_inc .* pred_data.inc90, θ.sigma)))
	end
	compare_estimates(vote_lm, post_vote, [:a, :b_v86, :b_inc]; label="dhmc")
end

# ╔═╡ 952e8694-7ea2-530b-a235-e8c77d7a4ed8
md" ###### Figure 7.4. The data, and the data used in the regression: contested districts, with adjusted votes for 1986."

# ╔═╡ 74f5dff7-f583-5b02-8f96-1c6e12f37a78
let
	Random.seed!(74)
	f = Figure(; size=(1000, 500))
	jitter_ends(v) = contested(v) ? v : clamp(jitter(v, 0.02), -0.02, 1.02)
	raw = dropmissing(elections[:, [:v86, :v88, :inc88]])
	adj = (jitter_ends.(raw.v86), jitter_ends.(raw.v88), raw.inc88)
	for (i, title, (x, y, inc)) in ((1, "Raw data (jittered at 0 and 1)", adj),
			(2, "Adjusted data (imputing 0's and 1's to .25 and .75)", (fit_data.v86_adj, fit_data.v88, fit_data.inc88)))
		ax = Axis(f[1, i]; title, aspect=1, limits=(-0.03, 1.03, -0.03, 1.03),
			xlabel="Democratic vote share in 1986", ylabel="Democratic vote share in 1988")
		lines!(ax, [0, 1], [0, 1]; color=:gray)
		for (k, marker, label) in ((0, :circle, "open seat"), (1, :utriangle, "Democratic incumbent"), (-1, :xcross, "Republican incumbent"))
			scatter!(ax, x[inc .== k], y[inc .== k]; marker, markersize=7, label,
				color=Dict(0 => :black, 1 => :darkblue, -1 => :darkred)[k])
		end
		i == 2 && axislegend(ax; position=:rb)
	end
	f
end

# ╔═╡ e05470fc-ae22-5384-83e0-ac321b6fcafd
md" ##### The number of districts won by the Democrats in 1990: a nonlinear function of the predictions, with its uncertainty."

# ╔═╡ cd9d8c47-0cf6-54b4-8ab7-fc4e56b82007
begin
	v90_draws = Matrix(post_vote[:, filter(startswith("v90."), names(post_vote))])
	dems_90 = vec(sum(v90_draws .> 0.5; dims=2))
	(mean=round(mean(dems_90); digits=1), sd=round(std(dems_90); digits=1),
		actual=count(v -> !ismissing(v) && v > 0.5, elections.v90))
end

# ╔═╡ 3640c5e8-5352-5c8e-98f4-47146b39053a
plot_histogram(dems_90, "Predicted number of Democratic districts in 1990"; bins=235:1:262)

# ╔═╡ fcab17c8-9908-57e8-8bec-68f39706fb8b
md"The Democrats won more districts than all but a few simulations predict. The model leaves out changes that all districts share, such as a national swing between two elections."

# ╔═╡ 389786ff-c528-5390-94fc-c51b56b95dd4
md"### 7.4 Predictive simulation for generalized linear models."

# ╔═╡ 852df69b-cd51-597c-b1da-3b08e1a0ebe7
wells = CSV.read(arm_datadir("wells", "wells.csv"), DataFrame)

# ╔═╡ adaca5b4-1ed4-5197-bc50-1a2d93a2d4d8
switch_lm = glm(@formula(switch ~ dist), wells, Binomial())

# ╔═╡ b9947d50-4e2c-570b-90fb-7c7a629cb834
switch_stan = "
data {
	int<lower=1> N;
	vector[N] dist;
	array[N] int<lower=0, upper=1> y;
}
transformed data {
	vector[N] dist100 = dist / 100;     // a scale that suits the sampler
}
parameters {
	real a;
	real b100;
}
model {
	y ~ bernoulli_logit(a + b100 * dist100);
}
generated quantities {
	real b = b100 / 100;
}";

# ╔═╡ 70e65ea2-1ee2-5c29-9403-0753fc5933f2
begin
	struct Switch
		dist100::Vector{Float64}
		y::Vector{Int}
	end

	(m::Switch)(θ) = sum(logpdf.(BernoulliLogit.(θ.a .+ θ.b100 .* m.dist100), m.y))
end

# ╔═╡ 0117b051-edd2-5f14-b1ea-2716b9a6663c
t_switch = as((a=asℝ, b100=asℝ))

# ╔═╡ b56fdf5b-5616-5f31-aae5-cc2146d59be5
begin
	fit_switch = dhmc_sample(Switch(wells.dist ./ 100, wells.switch), t_switch)
	post_switch = posterior_df(θ -> (; b=θ.b100 / 100), fit_switch)
	compare_estimates(switch_lm, post_switch, [:a, :b]; digits=4, label="dhmc")
end

# ╔═╡ 9a177a54-5410-5c13-b7ca-869023fb8eb7
md" ###### Figure 7.6. The draws of the two coefficients, and 20 curves that go with them."

# ╔═╡ 177160f9-a2a0-57cd-a034-c8cd51e88f97
let
	f = Figure(; size=(1000, 400))
	ax1 = Axis(f[1, 1]; xlabel="β₀", ylabel="β₁")
	scatter!(ax1, post_switch.a[1:4:end], post_switch.b[1:4:end]; color=:black, markersize=4)
	ax2 = Axis(f[1, 2]; xlabel="Distance (in meters) to the nearest safe well", ylabel="Pr(switching)")
	scatter!(ax2, wells.dist, wells.switch; color=:black, markersize=4)
	for r in eachrow(post_switch[1:200:4000, :])
		lines!(ax2, 0:340, x -> logistic(r.a + r.b * x); color=:lightgray)
	end
	lines!(ax2, 0:340, x -> logistic(coef(switch_lm)[1] + coef(switch_lm)[2] * x); color=:darkred)
	f
end

# ╔═╡ 683ed34c-71f8-5e11-a298-c913a153bdf5
md" ##### Predictions for 3020 new households at the same distances, in two equivalent ways: with the binomial distribution, and with a latent logistic variable."

# ╔═╡ 0bbe205e-8c10-544b-b614-1bb261dfc9ef
let
	Random.seed!(76)
	draws = eachrow(post_switch[1:4:end, :])
	binomial = [mean(rand(length(wells.dist)) .< logistic.(r.a .+ r.b .* wells.dist)) for r in draws]
	latent = [mean(r.a .+ r.b .* wells.dist .+ rand(Logistic(), nrow(wells)) .> 0) for r in draws]
	DataFrame(method=["binomial", "latent"], share_switching=round.(mean.([binomial, latent]); digits=3),
		sd=round.(std.([binomial, latent]); digits=3), observed=round(mean(wells.switch); digits=3))
end

# ╔═╡ 2867e176-b4e6-5213-9763-1a56cfac46f7
md" ##### Compound models: earnings, with the two parts of section 6.7."

# ╔═╡ da7c2621-4b71-5047-8249-f5fddd77acd2
pos_lm = glm(@formula(earn_pos ~ height + male), heights, Binomial())

# ╔═╡ 6c6346bf-62fe-50bd-9098-e296fab7773a
amount_lm = lm(@formula(log(earn) ~ height + male), heights_pos)

# ╔═╡ 4da082f2-d480-5e73-96d2-7cbd594d2193
compound_stan = "
data {
	int<lower=1> N;
	vector[N] height;
	vector[N] male;
	vector<lower=0>[N] earn;
}
transformed data {
	real h_mean = mean(height);
	vector[N] h = height - h_mean;
}
parameters {
	real a1_c;
	real b1_height;
	real b1_male;
	real a2_c;
	real b2_height;
	real b2_male;
	real<lower=0> sigma;
}
model {
	for (n in 1:N) {
		// Does this person have any earnings?
		(earn[n] > 0) ~ bernoulli_logit(a1_c + b1_height * h[n] + b1_male * male[n]);
		// If so, how much?
		if (earn[n] > 0)
			earn[n] ~ lognormal(a2_c + b2_height * h[n] + b2_male * male[n], sigma);
	}
}
generated quantities {
	real a1 = a1_c - b1_height * h_mean;
	real a2 = a2_c - b2_height * h_mean;
}";

# ╔═╡ 7773b369-b781-57dc-a394-8da340fea10f
begin
	struct Compound
		h::Vector{Float64}
		male::Vector{Int}
		earn::Vector{Float64}
	end

	function (m::Compound)(θ)
		(; a1_c, b1_height, b1_male, a2_c, b2_height, b2_male, sigma) = θ
		sum(eachindex(m.earn)) do n
			# Does this person have any earnings?
			lp = logpdf(BernoulliLogit(a1_c + b1_height * m.h[n] + b1_male * m.male[n]), m.earn[n] > 0)
			# If so, how much?
			m.earn[n] > 0 ?
				lp + logpdf(LogNormal(a2_c + b2_height * m.h[n] + b2_male * m.male[n], sigma), m.earn[n]) : lp
		end
	end
end

# ╔═╡ caaeca10-ef9b-57c1-97e3-61884625208b
t_compound = as((a1_c=asℝ, b1_height=asℝ, b1_male=asℝ, a2_c=asℝ, b2_height=asℝ, b2_male=asℝ, sigma=asℝ₊))

# ╔═╡ e74f3c97-a8ce-56c6-a657-7c0f05fc0dfa
begin
	h_mean = mean(heights.height)
	fit_compound = dhmc_sample(Compound(heights.height .- h_mean, heights.male, heights.earn), t_compound)
	post_compound = posterior_df(θ -> (a1=θ.a1_c - θ.b1_height * h_mean, a2=θ.a2_c - θ.b2_height * h_mean), fit_compound)
	compare_estimates(pos_lm, post_compound, [:a1, :b1_height, :b1_male]; label="dhmc")
end

# ╔═╡ a0150a53-2b7d-5675-af60-c23cbe156528
compare_estimates(amount_lm, post_compound, [:a2, :b2_height, :b2_male]; label="dhmc")

# ╔═╡ 97e658d2-944b-5455-92ff-1e0f693d2bad
# Simulated earnings of one person for each posterior draw
function sim_earnings(height, male)
	map(eachrow(post_compound)) do r
		p = logistic(r.a1 + r.b1_height * height + r.b1_male * male)
		rand() < p ? rand(LogNormal(r.a2 + r.b2_height * height + r.b2_male * male, r.sigma)) : 0.0
	end
end

# ╔═╡ 2bc01a28-a1d1-5221-88d5-47da47e5e7c1
md"A man of 68 inches: the probability of no earnings, and the average earnings."

# ╔═╡ 6cd25588-4b65-5564-879e-79030381c00e
let
	Random.seed!(77)
	e = sim_earnings(68, 1)
	(no_earnings=mean(e .== 0), mean=round(mean(e); digits=-2), median=round(median(e); digits=-2))
end

# ╔═╡ 4bef0205-21df-5d01-91cc-6f811202a2ba
md"""
The average earnings for each height from 60 to 75 inches. An average of simulated earnings varies a lot, because of a few very high values, so the points are irregular. The lines are the exact averages given the parameters, `p * exp(μ + σ² / 2)`, averaged over the draws.
"""

# ╔═╡ e2548b46-0a8d-571a-b8af-958ca2162ee0
let
	Random.seed!(78)
	f = Figure(; size=(800, 450))
	ax = Axis(f[1, 1]; xlabel="Height", ylabel="Average earnings")
	r = post_compound
	hs = 60:75
	for (male, color, label) in ((0, :darkred, "women"), (1, :darkblue, "men"))
		expected = [mean(@. logistic(r.a1 + r.b1_height * h + r.b1_male * male) *
			exp(r.a2 + r.b2_height * h + r.b2_male * male + r.sigma^2 / 2)) for h in hs]
		lines!(ax, hs, expected; color, label)
		scatter!(ax, hs, [mean(sim_earnings(h, male)) for h in hs]; color)
	end
	axislegend(ax; position=:lt)
	f
end



# ╔═╡ 5d8c563f-6492-54b1-bea3-8285c2b1fb2c
md" ### Comparison with Stan."

# ╔═╡ 40a140d1-c3f2-5685-acfa-0976f61332c8
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ b4f18cf1-f205-57fa-9f1a-346dc7274f71
stan_results = if compare_stan
	earn_data(df) = (N=nrow(df), height=df.height, male=df.male, earn=df.earn)
	# The predictions are left out: they are simulated
	[
		compare_with_stan("earnings", earn_stan, earn_data(heights_pos), post_earn;
			params=[:a, :b_height, :b_male, :b_height_male, :sigma]),
		compare_with_stan("congress", vote_stan,
			(N=nrow(fit_data), v88=fit_data.v88, v86=fit_data.v86_adj, inc88=fit_data.inc88,
				N_new=nrow(pred_data), v88_new=pred_data.v88, inc90=pred_data.inc90), post_vote;
			params=[:a, :b_v86, :b_inc, :sigma]),
		compare_with_stan("switch ~ dist", switch_stan, (N=nrow(wells), dist=wells.dist, y=wells.switch), post_switch),
		compare_with_stan("compound", compound_stan, earn_data(heights), post_compound),
	]
end;

# ╔═╡ 0dd64a37-122e-529b-b040-bac2e83dcc4e
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ 0ade4557-299d-589e-bdaf-01fd2532b6a1
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ 70bb5eea-7505-51d5-b6af-105012d9e75d
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─25a673ca-8479-528a-9e21-5797dbd69084
# ╟─dd44fe4c-efea-5b23-866e-5482d3d04943
# ╠═b298a303-d6ae-55be-9065-888f81c091a5
# ╟─22360e4a-7d0b-53d3-8162-5ceda99c80d9
# ╠═2d883582-241c-54eb-8c36-de17b4bc6edb
# ╠═5f13f8f5-99f5-5858-8a39-1a86c9c2b920
# ╠═2e521534-b5ac-5e92-972d-0129beb82fed
# ╟─7bc7c114-da6c-5797-8b40-e2d9e3d565b1
# ╠═0fc1a361-5f80-5d5d-8a13-f9f0648b3cf8
# ╠═a5f40921-8770-5b7a-a4de-8032f1f6c007
# ╟─8873c88d-5af9-53e6-b6fe-b9c228af3053
# ╟─253dc3b0-da35-519a-9c01-39354ece59af
# ╟─6898952c-738b-5135-bc84-2a084203caf2
# ╠═74ddaef7-11fc-587c-a394-8aadfe597772
# ╠═3596cd1b-1aa9-55d5-9d06-94aea65681e7
# ╠═49700df7-00d1-5f4c-a9d0-56628f1ac1ad
# ╠═581affce-abf9-5007-8ba2-e3fef547672c
# ╟─51290455-da38-5c91-b204-2057e87d05a7
# ╠═ffbf9356-ac68-515b-943a-5fe5b1f9156d
# ╠═137ec839-57d2-5372-9d0c-fcaa9fc908f5
# ╠═6c9b0a6c-01e9-5f34-8455-f19783591160
# ╟─fafa0d0f-4fa8-5a48-9874-d69e79cb4b23
# ╠═569c2b24-1fbe-5e69-a2f8-34f6dd43c81d
# ╠═c944991a-4c14-5985-860c-f936e164296b
# ╠═19c7c464-4f32-5f84-810a-bb175796c490
# ╟─063f8be4-9c97-5cc9-92f8-9ec0a0c998e3
# ╟─b5f4cf9b-e90b-565f-aa8b-478e4315e5a9
# ╠═acc40d78-614e-56c5-9c46-923ddc9895f0
# ╠═4c9099e2-846c-5b85-8932-c7522284b9dd
# ╠═e518b416-1d7d-510d-a5d4-7359b3c3ae68
# ╠═66378202-4adc-5c2c-b50c-50b44a4c0812
# ╠═69e646d9-6f36-5ce3-b210-d20a51ef5c9a
# ╠═124a7f17-9a38-5964-ae20-3709ce492abb
# ╟─c3b30dd0-cd70-57d0-abba-d0f8afb13017
# ╠═dbdd514c-8a09-56d8-8052-666a67584b64
# ╟─24a042ef-cd61-5cb4-8df5-d86b34b1360d
# ╠═1c0e834f-2449-524e-a687-8a3930e9ea89
# ╟─031b8e29-bfbd-50e5-bed4-29530dc892c9
# ╠═8a6bd4be-fabc-5b83-8ef6-77fecf46a26d
# ╟─e8eeca8b-f2bd-51f9-bf26-84f5f43b20cf
# ╠═79450590-7b6e-5a96-a452-1cad2dff7955
# ╟─922bd758-6bad-5d48-8101-aa45e52d667a
# ╠═37112e6d-6074-5128-93b2-05fb846e1dd7
# ╟─63ed261a-5eaf-5573-8362-e18b18aff3cc
# ╠═e5f036c2-024e-52ff-958c-ceb1e0b49e09
# ╟─2c621e03-33c1-595b-96ef-a1baa0f18799
# ╠═b0cca328-a963-5f00-9f25-e1080dade613
# ╠═41ecf9dd-e58f-5764-9142-33a462e68d02
# ╠═17637833-565c-5560-bcd0-d77326260850
# ╠═14eda441-4d65-5c49-983f-6545509e6c16
# ╟─8d73441e-8a8a-58ec-b693-610071c4e427
# ╠═71a7645f-1a96-5b8c-ae20-b4fd648de6e1
# ╟─952e8694-7ea2-530b-a235-e8c77d7a4ed8
# ╠═74f5dff7-f583-5b02-8f96-1c6e12f37a78
# ╟─e05470fc-ae22-5384-83e0-ac321b6fcafd
# ╠═cd9d8c47-0cf6-54b4-8ab7-fc4e56b82007
# ╠═3640c5e8-5352-5c8e-98f4-47146b39053a
# ╟─fcab17c8-9908-57e8-8bec-68f39706fb8b
# ╟─389786ff-c528-5390-94fc-c51b56b95dd4
# ╠═852df69b-cd51-597c-b1da-3b08e1a0ebe7
# ╠═adaca5b4-1ed4-5197-bc50-1a2d93a2d4d8
# ╠═b9947d50-4e2c-570b-90fb-7c7a629cb834
# ╠═70e65ea2-1ee2-5c29-9403-0753fc5933f2
# ╠═0117b051-edd2-5f14-b1ea-2716b9a6663c
# ╠═b56fdf5b-5616-5f31-aae5-cc2146d59be5
# ╟─9a177a54-5410-5c13-b7ca-869023fb8eb7
# ╠═177160f9-a2a0-57cd-a034-c8cd51e88f97
# ╟─683ed34c-71f8-5e11-a298-c913a153bdf5
# ╠═0bbe205e-8c10-544b-b614-1bb261dfc9ef
# ╟─2867e176-b4e6-5213-9763-1a56cfac46f7
# ╠═da7c2621-4b71-5047-8249-f5fddd77acd2
# ╠═6c6346bf-62fe-50bd-9098-e296fab7773a
# ╠═4da082f2-d480-5e73-96d2-7cbd594d2193
# ╠═7773b369-b781-57dc-a394-8da340fea10f
# ╠═caaeca10-ef9b-57c1-97e3-61884625208b
# ╠═e74f3c97-a8ce-56c6-a657-7c0f05fc0dfa
# ╠═a0150a53-2b7d-5675-af60-c23cbe156528
# ╠═97e658d2-944b-5455-92ff-1e0f693d2bad
# ╟─2bc01a28-a1d1-5221-88d5-47da47e5e7c1
# ╠═6cd25588-4b65-5564-879e-79030381c00e
# ╟─4bef0205-21df-5d01-91cc-6f811202a2ba
# ╠═e2548b46-0a8d-571a-b8af-958ca2162ee0
# ╟─5d8c563f-6492-54b1-bea3-8285c2b1fb2c
# ╟─40a140d1-c3f2-5685-acfa-0976f61332c8
# ╠═b4f18cf1-f205-57fa-9f1a-346dc7274f71
# ╠═0dd64a37-122e-529b-b040-bac2e83dcc4e
# ╟─0ade4557-299d-589e-bdaf-01fd2532b6a1
# ╠═70bb5eea-7505-51d5-b6af-105012d9e75d
