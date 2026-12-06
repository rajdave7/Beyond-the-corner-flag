# Model and match findings

Out-of-fold validation holds entire matches out; endpoint features describe realized outcomes and are not true pre-kick inputs.

- goal / context: AUC 0.517, average precision 0.043 (base rate 0.041), Brier 0.0391.

- goal / context_plus_delivery: AUC 0.542, average precision 0.045 (base rate 0.041), Brier 0.0391.

- goal / context_plus_zone: AUC 0.570, average precision 0.049 (base rate 0.041), Brier 0.0390.

- goal / full: AUC 0.576, average precision 0.050 (base rate 0.041), Brier 0.0390.

- shot / context: AUC 0.513, average precision 0.402 (base rate 0.391), Brier 0.2382.

- shot / context_plus_delivery: AUC 0.568, average precision 0.447 (base rate 0.391), Brier 0.2348.

- shot / context_plus_zone: AUC 0.627, average precision 0.500 (base rate 0.391), Brier 0.2245.

- shot / full: AUC 0.628, average precision 0.503 (base rate 0.391), Brier 0.2245.

- Corner count vs goals_for: Spearman rho 0.280 (match-bootstrap 95% interval 0.244 to 0.320; n=2620 team-matches). Not causal.

- Corner count vs noncorner_goals: Spearman rho 0.228 (match-bootstrap 95% interval 0.182 to 0.269; n=2560 team-matches). Not causal.

- Corner count vs goal_diff: Spearman rho 0.356 (match-bootstrap 95% interval 0.320 to 0.393; n=2620 team-matches). Not causal.

Use heldout_situation_recommendations.csv for support and test outcomes. Only claim transfer if the held-out sample supports it; a selected candidate is not an intervention.