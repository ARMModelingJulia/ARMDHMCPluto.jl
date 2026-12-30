### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 07becf27-d0d8-5251-b69e-0c8118ecd293
using Pkg

# ╔═╡ 097ff738-801f-5d52-9fe8-4b0f28c94333
Pkg.activate(expanduser("~/.julia/dev/ARMDHMCPluto"))

# ╔═╡ f3407c7d-2f9b-5bc9-8688-febd360b4d87
begin
    # Specific to this notebook
    using MixedModels

    # Graphics related
    using CairoMakie

    # Include basic packages
    using ARMModeling, DynamicHMC, TransformVariables
end

# ╔═╡ 7109ce8f-0607-5b83-a064-bca37104de1b
md"## 14-Multilevel logistic regression."

# ╔═╡ e67d2dc0-9e43-5159-b1b7-c76d9cdce50e
md" ###### Widen the cells."

# ╔═╡ e73b73b8-4351-5e27-bfbc-ce0a39b8cb07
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

# ╔═╡ 67ddd001-e1bc-57d6-958d-0c7daa728e4d
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ daecc0da-92c4-5819-ad66-c10b25c3d2dd
md"""
This is the DynamicHMC version of the chapter 14 notebook in ARMCmdStanPluto.jl. Below each Stan program is its translation: a struct with the data, a method that returns the log density, and a transformation with the constraints of the parameters.

The Stan programs are only shown, not run, unless `compare_stan` is `true`. The last section then compares the two samplers. Set it here, or start Julia with the environment variable `ARM_STAN=true`. It needs CmdStan.jl in your default environment and a CmdStan installation.
"""

# ╔═╡ 813441b6-93d3-5902-ad97-5d9af741d731
compare_stan = get(ENV, "ARM_STAN", "false") == "true"

# ╔═╡ a7b1d386-aac7-5a8b-97db-ada2addd2a4d
if compare_stan
	using CmdStan
end

# ╔═╡ 5856ba18-cca8-5200-9669-2ee735b3c78e
md"""
This notebook follows the R script `14.1_State-level opinions from national polls.R` and its Bugs model `election88.M2.bug`. Sections 14.2 and 14.3 have no R script.

Two files of the script are not available. `candidate_effects.dat` corrects the earlier votes for the home states of the candidates, so here `v_prev` is not corrected. `election88.dta` has the result of the 1988 election.
"""

# ╔═╡ a6a457ad-dba2-503d-b864-9a1fb4ab6a8f
md"### 14.1 State-level opinions from national polls."

# ╔═╡ 083f51e8-cd3a-5d1f-847a-15f4547825b1
md"The last CBS News poll before the 1988 presidential election: `bush` is 1 for Bush, 0 for Dukakis, and missing without an opinion. The survey numbers in `polls.csv` run from 1 to 8; the last one is survey 9158 of the script."

# ╔═╡ 54e50896-ca9b-54fc-abc6-5bb5873fe254
begin
	state_abbr = split("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY")
	# 1 = northeast, 2 = north central, 3 = south, 4 = west, 5 = D.C. (the script's comment has 2 and 3 the other way around)
	region = [3,4,4,3,4,4,1,1,5,3,3,4,4,2,2,2,2,3,3,1,1,1,2,2,3,2,4,2,4,1,1,4,1,3,2,2,3,4,1,1,3,2,3,3,4,1,3,4,1,2,4]
	region_names = ["Northeast", "North Central", "South", "West", "D.C."]
	age_names = ["18-29", "30-44", "45-64", "65+"]
	edu_names = ["no h.s.", "high school", "some college", "college grad"]
	# the Republican share of the votes for president in 1976, 1980 and 1984
	v_prev = CSV.read(arm_datadir("election88", "presvote.csv"), DataFrame).g76_84pr
end;

# ╔═╡ 7ce8d2c3-3f23-55a5-8df1-00f1baa73908
polls = let
	df = CSV.read(arm_datadir("election88", "polls.csv"), DataFrame)
	df = dropmissing(df[df.survey .== 8, :], :bush)
	df.v_prev = v_prev[df.state]
	df.region = region[df.state]
	df.age_edu = 4 .* (df.age .- 1) .+ df.edu
	df
end;

# ╔═╡ 5e980635-c82a-5113-9c4a-5999456d48a2
first(polls, 5)

# ╔═╡ a59d8dd8-abc4-5ea0-8374-b05b92845707
md" ##### The share for Bush in the poll, unweighted and weighted."

# ╔═╡ 8ddb6efd-d826-58a0-9689-65fa2f9f9a27
(raw=round(mean(polls.bush); digits=3), weighted=round(sum(polls.weight .* polls.bush) / sum(polls.weight); digits=3))

# ╔═╡ 40f236e8-cc52-5cdc-b290-dbd8cccccb62
md" ##### The weighted averages per state. No one was polled in the two states that are missing."

# ╔═╡ 591fbd17-92e7-5bfc-a128-81a93c43f7e1
raw_weighted = combine(groupby(polls, :state; sort=true), nrow => :n, [:weight, :bush] => ((w, y) -> sum(w .* y) / sum(w)) => :share)

# ╔═╡ 8f9f47c7-5c97-5815-9cda-7abac8e41d1a
[state_abbr[j] for j in 1:51 if !(j in polls.state)]

# ╔═╡ 083d8533-4d59-579c-b6bf-33191198b0cf
md" #### A model with sex, race and state."

# ╔═╡ daf4c90f-242b-5a0d-93a0-e5af7d1f0f5b
m1 = fit(MixedModel, @formula(bush ~ black + female + (1 | state)), polls, Bernoulli(); contrasts=Dict(:state => Grouping()))

# ╔═╡ b510a838-1d69-5c8b-ae70-28a4c9219b07
m1_stan = "
data {
	int<lower=1> N;
	int<lower=1> n_state;
	array[N] int<lower=0, upper=1> y;
	vector[N] female;
	vector[N] black;
	array[N] int<lower=1, upper=n_state> state;
}
parameters {
	real b_0;
	real b_black;
	real b_female;
	real<lower=0> sigma_state;
	vector[n_state] eta_state;
}
transformed parameters {
	vector[n_state] a_state = sigma_state * eta_state;
}
model {
	eta_state ~ std_normal();                // so a_state ~ normal(0, sigma_state)
	sigma_state ~ normal(0, 1);
	y ~ bernoulli_logit(b_0 + b_black * black + b_female * female + a_state[state]);
}";

# ╔═╡ 1a8b75ca-6b89-5b4c-b0b1-b7b1d1d4daf0
begin
	struct M1
		y::Vector{Int}
		female::Vector{Int}
		black::Vector{Int}
		state::Vector{Int}
	end

	function (m::M1)(θ)
		(; b_0, b_black, b_female, sigma_state, eta_state) = θ
		a_state = sigma_state .* eta_state
		eta = b_0 .+ b_black .* m.black .+ b_female .* m.female .+ a_state[m.state]
		sum(logpdf.(Normal(), eta_state)) +      # so a_state ~ normal(0, sigma_state)
			logpdf(Normal(0, 1), sigma_state) + sum(logpdf.(BernoulliLogit.(eta), m.y))
	end
end

# ╔═╡ 17731c98-d661-5bae-9476-d0ced4ba8347
t_m1 = as((b_0=asℝ, b_black=asℝ, b_female=asℝ, sigma_state=asℝ₊, eta_state=as(Vector, 51)))

# ╔═╡ 07ca9471-7b99-5e96-8db9-e8b15b3c3402
begin
	# ReverseDiff is faster than the default ForwardDiff for models with many parameters
	fit_m1 = dhmc_sample(M1(polls.bush, polls.female, polls.black, polls.state), t_m1; ad=:ReverseDiff)
	dhmc_summary(fit_m1, [:b_0, :b_black, :b_female, :sigma_state])
end

# ╔═╡ 40bc488f-9236-59ad-9d60-c2d93f1ccd03
compare_estimates(m1, posterior_df(fit_m1), [:b_0, :b_black, :b_female]; label="dhmc")

# ╔═╡ 2efb90b0-3dbb-589f-9b96-13b0177ffd1d
md" #### A fuller model."

# ╔═╡ f7d38d03-e459-5ecb-ac40-9c674843d8e8
md"This adds the interaction of sex and race, effects for age, education and their combination, and state effects that depend on the region and the earlier votes."

# ╔═╡ c6b80ea0-f8fc-59e5-992f-9b6ce96d0cb3
begin
	groups = Dict(k => Grouping() for k in (:age, :edu, :age_edu, :state, :region))
	m2 = fit(MixedModel, @formula(bush ~ black * female + v_prev + (1 | age) + (1 | edu) + (1 | age_edu) + (1 | state) + (1 | region)),
		polls, Bernoulli(); contrasts=groups)
end

# ╔═╡ 20192a6c-6812-5aee-8871-5e559de6a94d
md"The group effects are written with standard normal `eta`, which samples well when a standard deviation can be close to 0. The standard deviations have half-normal priors with scale 1, where the Bugs model has uniform priors between 0 and 100. The coefficients have flat priors. `v_prev` is centered, so `b_0` is the intercept for a state with average earlier votes."

# ╔═╡ 78bed7d0-b2af-540c-b9e6-a055160fc2c1
m2_stan = "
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
	vector[n_age] a_age = sigma_age * eta_age;
	vector[n_edu] a_edu = sigma_edu * eta_edu;
	matrix[n_age, n_edu] a_age_edu = sigma_age_edu * eta_age_edu;
	vector[n_region] a_region = sigma_region * eta_region;
	vector[n_state] a_state = a_region[region] + b_v_prev * (v_prev - mean(v_prev)) + sigma_state * eta_state;
}
model {
	vector[N] Xbeta = b_0 + b_female * female + b_black * black + b_female_black * female .* black
		+ a_age[age] + a_edu[edu] + a_state[state];
	for (i in 1:N) Xbeta[i] += a_age_edu[age[i], edu[i]];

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

# ╔═╡ e4f36539-9e62-53dc-baf0-cf51dff0b0e2
begin
	struct M2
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
	function group_effects(m::M2, θ)
		a_region = θ.sigma_region .* θ.eta_region
		(a_age=θ.sigma_age .* θ.eta_age, a_edu=θ.sigma_edu .* θ.eta_edu, a_age_edu=θ.sigma_age_edu .* θ.eta_age_edu, a_region,
			a_state=a_region[m.region] .+ θ.b_v_prev .* (m.v_prev .- mean(m.v_prev)) .+ θ.sigma_state .* θ.eta_state)
	end

	function (m::M2)(θ)
		(; a_age, a_edu, a_age_edu, a_state) = group_effects(m, θ)
		Xbeta = θ.b_0 .+ θ.b_female .* m.female .+ θ.b_black .* m.black .+ θ.b_female_black .* m.female .* m.black .+
			a_age[m.age] .+ a_edu[m.edu] .+ a_age_edu[CartesianIndex.(m.age, m.edu)] .+ a_state[m.state]
		sum(sum(logpdf.(Normal(), eta)) for eta in (θ.eta_age, θ.eta_edu, θ.eta_age_edu, θ.eta_state, θ.eta_region)) +
			sum(logpdf(Normal(0, 1), sigma) for sigma in (θ.sigma_age, θ.sigma_edu, θ.sigma_age_edu, θ.sigma_state, θ.sigma_region)) +
			sum(logpdf.(BernoulliLogit.(Xbeta), m.y))
	end
end

# ╔═╡ 8ed6c2c5-e9c6-5f85-a8c3-061295333c46
t_m2 = as((b_0=asℝ, b_female=asℝ, b_black=asℝ, b_female_black=asℝ, b_v_prev=asℝ,
	sigma_age=asℝ₊, sigma_edu=asℝ₊, sigma_age_edu=asℝ₊, sigma_state=asℝ₊, sigma_region=asℝ₊,
	eta_age=as(Vector, 4), eta_edu=as(Vector, 4), eta_age_edu=as(Array, 4, 4), eta_state=as(Vector, 51), eta_region=as(Vector, 5)))

# ╔═╡ 8200b8d7-a1b0-5180-a956-dc198e79ffd6
begin
	election = M2(polls.bush, polls.female, polls.black, polls.age, polls.edu, polls.state, region, v_prev)
	fit_m2 = dhmc_sample(election, t_m2; ad=:ReverseDiff, delta=0.998)
	post = posterior_df(θ -> group_effects(election, θ), fit_m2)
	dhmc_summary(fit_m2, [:b_0, :b_female, :b_black, :b_female_black, :b_v_prev, :sigma_age, :sigma_edu, :sigma_age_edu, :sigma_state, :sigma_region])
end

# ╔═╡ 3d68f79b-73fc-58af-8faf-1ee000578af7
md" ##### The coefficients in the order of `m2`, without the intercept, which is that of an uncentered `v_prev` in `m2`."

# ╔═╡ b1b3a53c-c8b3-526c-aa2d-02a89b81a14b
let
	pars = ["b_black", "b_female", "b_v_prev", "b_female_black"]
	DataFrame(coefficient=pars, estimate=round.(coef(m2)[2:end]; digits=3), se=round.(stderror(m2)[2:end]; digits=3),
		dhmc_mean=[round(mean(post[:, k]); digits=3) for k in pars], dhmc_sd=[round(std(post[:, k]); digits=3) for k in pars])
end

# ╔═╡ 477b2a89-de04-5a5a-b00b-e951c6d1d1df
md" ###### Figure 14.1. The coefficients of sex and race, and the effects of age and education: medians, 50% and 95% intervals."

# ╔═╡ eba3a875-95a7-57cd-afa1-ce98d49cfbd6
let
	labels = ["female"; "black"; "female x black"; age_names; edu_names; ["$a x $e" for a in age_names for e in edu_names]]
	pars = ["b_female"; "b_black"; "b_female_black"; ["a_age.$i" for i in 1:4]; ["a_edu.$i" for i in 1:4]; ["a_age_edu.$i.$j" for i in 1:4 for j in 1:4]]
	draws = [post[:, k] for k in pars]
	y = [1:3; 5:8; 10:13; 15:18; 20:23; 25:28; 30:33]
	f = Figure(; size=(800, 800))
	ax = Axis(f[1, 1]; yticks=(y, labels), yreversed=true, xlabel="coefficient (logit scale)", ygridvisible=false)
	vlines!(ax, 0; color=:gray)
	rangebars!(ax, y, quantile.(draws, 0.025), quantile.(draws, 0.975); direction=:x, color=:black)
	rangebars!(ax, y, quantile.(draws, 0.25), quantile.(draws, 0.75); direction=:x, color=:black, linewidth=4)
	scatter!(ax, median.(draws), y; color=:black)
	f
end

# ╔═╡ 5613a8b0-d232-5ddf-92ad-3b9ccd33c8b5
md" ###### Figure 14.2. The probability of support for Bush in eight states, given the linear predictor without the state effect: 20 draws (gray), the median (black) and the respondents. No one was polled in Alaska."

# ╔═╡ 359bffa9-b90f-584a-920f-087e842bfe87
let
	linpred = map(eachrow(polls)) do r
		mean(post.b_0 .+ post.b_female .* r.female .+ post.b_black .* r.black .+ post.b_female_black .* (r.female * r.black) .+
			post[:, "a_age.$(r.age)"] .+ post[:, "a_edu.$(r.edu)"] .+ post[:, "a_age_edu.$(r.age).$(r.edu)"])
	end
	x = range(extrema(linpred)...; length=100)
	f = Figure(; size=(1100, 550))
	for (i, j) in enumerate([2, 3, 4, 8, 6, 7, 5, 9])
		ax = Axis(f[fldmod1(i, 4)...]; title=String(state_abbr[j]), xlabel="linear predictor", ylabel="Pr(support Bush)", limits=(nothing, (0, 1)))
		a = post[:, "a_state.$j"]
		for s in round.(Int, range(1, length(a); length=20))
			lines!(ax, x, logistic.(a[s] .+ x); color=(:gray, 0.5), linewidth=0.5)
		end
		lines!(ax, x, logistic.(median(a) .+ x); color=:black, linewidth=2)
		k = polls.state .== j
		any(k) && scatter!(ax, linpred[k], jitter_binary.(polls.bush[k]); color=:darkred, markersize=5)
	end
	f
end

# ╔═╡ 9ea90af2-0368-53ed-8db8-900ba9d3cf8e
md" ###### Figure 14.3. The state effects, with 50% intervals, against the earlier votes, and the fitted line of each region. The slope of the lines is `b_v_prev`; the script has the median of the earlier votes in that place."

# ╔═╡ 5f926766-ce78-580d-9696-b7f5e719d1d2
let
	f = Figure(; size=(1200, 350))
	not_dc = setdiff(1:51, 9)
	x = range(extrema(v_prev[not_dc])...; length=50)
	for k in 1:4
		ax = Axis(f[1, k]; title=region_names[k], xlabel="Republican vote in earlier elections", ylabel="state effect", limits=(nothing, (-1.1, 1.1)))
		j = findall(==(k), region)
		draws = [post[:, "a_state.$i"] for i in j]
		rangebars!(ax, v_prev[j], quantile.(draws, 0.25), quantile.(draws, 0.75); color=:gray)
		text!(ax, v_prev[j], median.(draws); text=String.(state_abbr[j]), align=(:center, :center), fontsize=12)
		lines!(ax, x, median(post[:, "a_region.$k"]) .+ median(post.b_v_prev) .* (x .- mean(v_prev)); color=:darkred)
	end
	f
end

# ╔═╡ 04aa00d9-1dda-552f-981f-f1413eb2a812
md" #### The average opinion in each state."

# ╔═╡ a3edbbef-97f7-5764-b87e-f5a6098b77ce
md"The census has the number of people for each combination of sex, race, age, education and state. The model gives the probability of support in each of these 3264 groups, and the average over the groups in a state, weighted by their size, is the estimate for the state."

# ╔═╡ f4088dbb-be6c-58c2-8c76-8e75bdd711de
census = CSV.read(arm_datadir("election88", "census88.csv"), DataFrame);

# ╔═╡ de82fcbc-67d0-5252-8067-75c95f66d340
first(census, 5)

# ╔═╡ c0d7aca7-d35a-520e-aefc-000a804d8863
begin
	# A row per draw, a column per state
	state_share = zeros(nrow(post), 51)
	for r in eachrow(census)
		state_share[:, r.state] .+= r.n .* logistic.(post.b_0 .+ post.b_female .* r.female .+ post.b_black .* r.black .+
			post.b_female_black .* (r.female * r.black) .+ post[:, "a_age.$(r.age)"] .+ post[:, "a_edu.$(r.edu)"] .+
			post[:, "a_age_edu.$(r.age).$(r.edu)"] .+ post[:, "a_state.$(r.state)"])
	end
	population = [sum(census.n[census.state .== j]) for j in 1:51]
	state_share ./= population'
end;

# ╔═╡ 5ab61103-6315-5a0c-a535-195ddaf0514f
state_pred = DataFrame(state=String.(state_abbr), q25=[round(quantile(p, 0.25); digits=3) for p in eachcol(state_share)],
	median=[round(median(p); digits=3) for p in eachcol(state_share)], q75=[round(quantile(p, 0.75); digits=3) for p in eachcol(state_share)])

# ╔═╡ a49706bd-0e76-5dc5-9855-221500993b1d
md" ##### The estimate for the whole country, with a 50% interval."

# ╔═╡ dbe01e85-ac5d-55a9-9cdb-5add6b9db8d6
round.(quantile(state_share * population ./ sum(population), [0.25, 0.5, 0.75]); digits=3)

# ╔═╡ 0f850e3f-8458-5972-bec2-e38ff8a1679e
md" ###### The estimates of the model, with 50% intervals, against the weighted averages of the poll in each state. A larger circle is a larger sample. The estimates of small samples are pulled most strongly towards the regression line of their region."

# ╔═╡ 4ef6909d-659b-5296-a9c2-64224dba6af9
let
	f = Figure(; size=(600, 550))
	ax = Axis(f[1, 1]; xlabel="weighted average in the poll", ylabel="estimate of the model", limits=(-0.03, 1.03, -0.03, 1.03))
	j = raw_weighted.state
	rangebars!(ax, raw_weighted.share, state_pred.q25[j], state_pred.q75[j]; color=:gray)
	scatter!(ax, raw_weighted.share, state_pred.median[j]; color=(:darkred, 0.6), markersize=2 .+ 2 .* sqrt.(raw_weighted.n))
	ablines!(ax, 0, 1; color=:black, linestyle=:dash)
	f
end



# ╔═╡ c750fa40-725d-53a4-86aa-aaf1d9470015
md" ### Comparison with Stan."

# ╔═╡ 0daf7592-832e-5e87-bc98-54f70160ad8a
md"These cells only run when `compare_stan` is `true`. `z` is the difference between the two posterior means in Stan posterior standard deviations."

# ╔═╡ e1134323-8418-51f4-8c47-a3025ea1f8d9
stan_results = if compare_stan
	election_data = (N=nrow(polls), n_age=4, n_edu=4, n_state=51, n_region=5, y=polls.bush, female=polls.female, black=polls.black,
		age=polls.age, edu=polls.edu, state=polls.state, region, v_prev)
	[
		compare_with_stan("election88, m1", m1_stan, election_data, posterior_df(fit_m1); params=[:b_0, :b_black, :b_female, :sigma_state]),
		compare_with_stan("election88, m2", m2_stan, election_data, post; method=Sample(; delta=0.998),
			params=[:b_0, :b_female, :b_black, :b_female_black, :b_v_prev, :sigma_age, :sigma_edu, :sigma_age_edu, :sigma_state, :sigma_region,
				:a_age, :a_edu, :a_age_edu, :a_region, :a_state]),
	]
end;

# ╔═╡ d2a3bde6-ea98-554f-a03b-b4001faac5d6
compare_stan && vcat([r.comparison for r in stan_results]...)

# ╔═╡ 2da79aac-1e3b-584e-a6e3-76514f8dc8b2
md"The elapsed times in seconds. `dhmc_s` and `stan_chains_s` are for four chains one after another; the first DynamicHMC run of each model includes the compilation of its Julia code."

# ╔═╡ fbf251fd-332f-5783-a981-fae42e5e7699
compare_stan && DataFrame([r.timing for r in stan_results])

# ╔═╡ Cell order:
# ╟─7109ce8f-0607-5b83-a064-bca37104de1b
# ╟─e67d2dc0-9e43-5159-b1b7-c76d9cdce50e
# ╠═e73b73b8-4351-5e27-bfbc-ce0a39b8cb07
# ╟─67ddd001-e1bc-57d6-958d-0c7daa728e4d
# ╠═07becf27-d0d8-5251-b69e-0c8118ecd293
# ╠═097ff738-801f-5d52-9fe8-4b0f28c94333
# ╠═f3407c7d-2f9b-5bc9-8688-febd360b4d87
# ╟─daecc0da-92c4-5819-ad66-c10b25c3d2dd
# ╠═813441b6-93d3-5902-ad97-5d9af741d731
# ╠═a7b1d386-aac7-5a8b-97db-ada2addd2a4d
# ╟─5856ba18-cca8-5200-9669-2ee735b3c78e
# ╟─a6a457ad-dba2-503d-b864-9a1fb4ab6a8f
# ╟─083f51e8-cd3a-5d1f-847a-15f4547825b1
# ╠═54e50896-ca9b-54fc-abc6-5bb5873fe254
# ╠═7ce8d2c3-3f23-55a5-8df1-00f1baa73908
# ╠═5e980635-c82a-5113-9c4a-5999456d48a2
# ╟─a59d8dd8-abc4-5ea0-8374-b05b92845707
# ╠═8ddb6efd-d826-58a0-9689-65fa2f9f9a27
# ╟─40f236e8-cc52-5cdc-b290-dbd8cccccb62
# ╠═591fbd17-92e7-5bfc-a128-81a93c43f7e1
# ╠═8f9f47c7-5c97-5815-9cda-7abac8e41d1a
# ╟─083d8533-4d59-579c-b6bf-33191198b0cf
# ╠═daf4c90f-242b-5a0d-93a0-e5af7d1f0f5b
# ╠═b510a838-1d69-5c8b-ae70-28a4c9219b07
# ╠═1a8b75ca-6b89-5b4c-b0b1-b7b1d1d4daf0
# ╠═17731c98-d661-5bae-9476-d0ced4ba8347
# ╠═07ca9471-7b99-5e96-8db9-e8b15b3c3402
# ╠═40bc488f-9236-59ad-9d60-c2d93f1ccd03
# ╟─2efb90b0-3dbb-589f-9b96-13b0177ffd1d
# ╟─f7d38d03-e459-5ecb-ac40-9c674843d8e8
# ╠═c6b80ea0-f8fc-59e5-992f-9b6ce96d0cb3
# ╟─20192a6c-6812-5aee-8871-5e559de6a94d
# ╠═78bed7d0-b2af-540c-b9e6-a055160fc2c1
# ╠═e4f36539-9e62-53dc-baf0-cf51dff0b0e2
# ╠═8ed6c2c5-e9c6-5f85-a8c3-061295333c46
# ╠═8200b8d7-a1b0-5180-a956-dc198e79ffd6
# ╟─3d68f79b-73fc-58af-8faf-1ee000578af7
# ╠═b1b3a53c-c8b3-526c-aa2d-02a89b81a14b
# ╟─477b2a89-de04-5a5a-b00b-e951c6d1d1df
# ╠═eba3a875-95a7-57cd-afa1-ce98d49cfbd6
# ╟─5613a8b0-d232-5ddf-92ad-3b9ccd33c8b5
# ╠═359bffa9-b90f-584a-920f-087e842bfe87
# ╟─9ea90af2-0368-53ed-8db8-900ba9d3cf8e
# ╠═5f926766-ce78-580d-9696-b7f5e719d1d2
# ╟─04aa00d9-1dda-552f-981f-f1413eb2a812
# ╟─a3edbbef-97f7-5764-b87e-f5a6098b77ce
# ╠═f4088dbb-be6c-58c2-8c76-8e75bdd711de
# ╠═de82fcbc-67d0-5252-8067-75c95f66d340
# ╠═c0d7aca7-d35a-520e-aefc-000a804d8863
# ╠═5ab61103-6315-5a0c-a535-195ddaf0514f
# ╟─a49706bd-0e76-5dc5-9855-221500993b1d
# ╠═dbe01e85-ac5d-55a9-9cdb-5add6b9db8d6
# ╟─0f850e3f-8458-5972-bec2-e38ff8a1679e
# ╠═4ef6909d-659b-5296-a9c2-64224dba6af9
# ╟─c750fa40-725d-53a4-86aa-aaf1d9470015
# ╟─0daf7592-832e-5e87-bc98-54f70160ad8a
# ╠═e1134323-8418-51f4-8c47-a3025ea1f8d9
# ╠═d2a3bde6-ea98-554f-a03b-b4001faac5d6
# ╟─2da79aac-1e3b-584e-a6e3-76514f8dc8b2
# ╠═fbf251fd-332f-5783-a981-fae42e5e7699
