# ADR-005: Primary statistical procedure

## Problem
Examples share templates and generation structure, so they are not i.i.d.

## Alternatives
(a) Exact McNemar; (b) i.i.d. paired bootstrap; (c) cluster paired bootstrap; (d) mixed-effects
logistic regression.

## Mathematical considerations
Under intra-cluster correlation ρ, i.i.d. tests understate variance by the factor
1+(m-1)ρ.

## Supporting evidence
`test_cluster_bootstrap_wider_under_clustering`: clustered SE is more than 2x naive SE in
simulation. Power formula agrees with simulation (`test_required_n_and_simulated_power_agree_roughly`).

## Counterarguments
The cluster bootstrap with few clusters (48 templates in dev) is unstable, and percentile
intervals undercover when there are few clusters. (d) is more efficient but model-dependent.

## Selected approach
(c) is primary, with clusters = template id. (a) and per-family estimates are sensitivity
analyses. Holm across the confirmatory family.

## Validation experiment
Coverage simulations at the actual cluster count, to be done before freezing.

## Simulation result (2026-12-03)
With 300 simulations, B = 1,000 and clusters of 10 with between-cluster effect SD 0.08,
coverage of the nominal 95% CI was **0.94 with 48 clusters** and **0.93 with 150 clusters**.
The Monte Carlo SE is about 0.013, so this is consistent with slight undercoverage typical of
percentile intervals. Before freezing: rerun with B = 10,000 and 1,000 simulations, and
consider BCa or a studentized bootstrap.

## Known limitations
48 template clusters is a small number. Consider clustering by template × family, or
increasing template diversity in v0.2.

## Conditions for reconsideration
Simulated coverage below 0.92 at the planned cluster count.
