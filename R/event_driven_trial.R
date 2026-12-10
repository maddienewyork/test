###############################################################################
#  EVENT-DRIVEN CLINICAL TRIAL PLANNER  (time-to-event, two arms)
#
#  Answers three questions for a range of placebo / drug assumptions:
#    1. WHEN will the readout happen?   (calendar time to the target events)
#    2. WHAT hazard ratio will we see?  (distribution of the observed HR)
#    3. WILL IT WIN?                    (probability of success, per scenario
#                                        and averaged over your uncertainty)
#
#  HOW TO USE
#    - Edit Section 1 (INPUTS) only.
#    - Source the whole file (RStudio: Ctrl/Cmd + Shift + S).
#    - Results print to the console, plots appear in the Plots pane
#      (use the arrows to page through them), and the tables are left in
#      your environment as `summary_tbl`, `sim_results` and `assurance`.
#
#  METHODS (short version)
#    - Event times: exponential in each arm, hazard = log(2) / median.
#      True HR for a scenario = placebo median / drug median.
#    - Dropout: exponential, same in both arms.
#    - Enrollment: Poisson process with a linear ramp-up to a peak rate,
#      with optional uncertainty in that rate (gamma multiplier).
#    - Analysis: log-rank test (Cox score test) and Cox HR at the data
#      cutoff, triggered by the target number of events.
#    - Optional efficacy interim with a Lan-DeMets O'Brien-Fleming bound.
#    - Events needed: Schoenfeld formula (adjusted for the interim).
#    - "Analytic" results use expected-value formulas; "sim" results use
#      Monte Carlo trial simulation. They should broadly agree.
#
#  Requires: base R + the 'survival' package (installed with R).
###############################################################################


## 0. SETUP ------------------------------------------------------------------
if (!requireNamespace("survival", quietly = TRUE)) install.packages("survival")
library(survival)


## 1. INPUTS  (edit this section) --------------------------------------------
inp <- list(

  # --- Design and testing ---
  alpha          = 0.05,   # two-sided significance level
  power_target   = 0.90,   # power at design_HR (used to size the events)
  design_HR      = 0.70,   # HR the trial is powered for
  n_events       = NA,     # target events at final analysis; NA = compute
  alloc_ratio    = 1,      # drug : placebo  (2 means 2:1)
  N_total        = 600,    # total patients to enroll

  # --- Optional efficacy interim (Lan-DeMets O'Brien-Fleming) ---
  interim_frac   = NA,     # e.g. 0.6 = interim at 60% of events; NA = none

  # --- Success definition ---
  max_success_HR = 1,      # observed HR must also be <= this to "win"
                           # (e.g. 0.80 for clinical relevance; 1 = p-value only)

  # --- Enrollment ---
  fpi_date       = as.Date("2027-01-01"),  # first patient in
  peak_rate      = 25,     # patients per month at full speed
  ramp_months    = 6,      # months of linear ramp-up to peak_rate (0 = none)
  rate_cv        = 0.15,   # uncertainty (CV) in peak_rate; 0 = none

  # --- Event and dropout model (exponential) ---
  pbo_median     = c(10, 12, 14),          # placebo median, months (range)
  drug_median    = c(12, 14, 16, 18, 20),  # drug median, months (range)
  dropout_annual = 0.05,   # annual dropout probability (both arms)
  max_duration   = 120,    # months from FPI; hard cap on the study

  # --- Prior for the overall probability of success (assurance) ---
  scenario_weights = NULL, # NULL = equal weight on every placebo x drug
                           # scenario; or a numeric vector, one per scenario,
                           # in the order of expand.grid(pbo, drug)
  prior_HR_mean  = 0.75,   # lognormal prior on the true HR: centre ...
  prior_logHR_sd = 0.15,   # ... and SD on the log scale
  p_drug_works   = 1,      # probability the drug has any effect (else HR = 1)

  # --- Simulation ---
  n_sim          = 500,    # simulated trials per scenario
  seed           = 2026,
  out_dir        = NULL    # e.g. "output" to save CSVs + PDF; NULL = no files
)


## 2. HELPER FUNCTIONS -------------------------------------------------------

hazard_from_median <- function(m) log(2) / m
dropout_hazard     <- function(p_annual) -log(1 - p_annual) / 12
months_to_date     <- function(m) inp$fpi_date + round(m * 30.4375)

# Expected cumulative enrollment by time t (ramp, then flat)
cum_enroll <- function(t, peak, ramp) {
  if (ramp <= 0) return(peak * t)
  ifelse(t < ramp, peak * t^2 / (2 * ramp), peak * (ramp / 2 + t - ramp))
}
# Inverse: time at which cumulative enrollment reaches L
inv_cum_enroll <- function(L, peak, ramp) {
  if (ramp <= 0) return(L / peak)
  ifelse(L < peak * ramp / 2, sqrt(2 * ramp * L / peak),
         ramp + (L - peak * ramp / 2) / peak)
}

# Group-sequential z bounds (one-sided alpha/2), O'Brien-Fleming type spending
gs_bounds <- function(alpha, t_frac) {
  a <- alpha / 2
  if (is.na(t_frac)) return(c(interim = NA, final = qnorm(1 - a)))
  a1 <- 2 - 2 * pnorm(qnorm(1 - a / 2) / sqrt(t_frac))  # alpha spent at interim
  c1 <- qnorm(1 - a1)
  f <- function(c2) {
    a1 + integrate(function(z1) dnorm(z1) *
      pnorm((c2 - sqrt(t_frac) * z1) / sqrt(1 - t_frac), lower.tail = FALSE),
      -Inf, c1)$value - a
  }
  c2 <- uniroot(f, qnorm(1 - a) + c(-1, 1))$root
  c(interim = c1, final = c2)
}

# Analytic power (P(success)) for a true HR with D events at the final.
# Success requires z >= bound AND observed HR <= max_success_HR.
gs_power <- function(HR, D, r, bounds, t_frac, max_HR = 1) {
  p <- r / (1 + r)
  info <- function(d) sqrt(d * p * (1 - p))
  sapply(HR, function(hr) {
    theta <- -log(hr) * info(D)                          # drift at final
    c2 <- max(bounds["final"], -log(max_HR) * info(D))
    if (is.na(t_frac)) return(pnorm(theta - c2))
    c1 <- max(bounds["interim"], -log(max_HR) * info(t_frac * D))
    p1 <- pnorm(c1 - theta * sqrt(t_frac), lower.tail = FALSE)
    p2 <- integrate(function(z1) dnorm(z1 - theta * sqrt(t_frac)) *
      pnorm((c2 - sqrt(t_frac) * z1) / sqrt(1 - t_frac) - theta * sqrt(1 - t_frac),
            lower.tail = FALSE), -Inf, c1)$value
    p1 + p2
  })
}

# Events needed for the target power (Schoenfeld, adjusted for any interim)
events_needed <- function(HR, alpha, power, r, t_frac) {
  b <- gs_bounds(alpha, t_frac)
  f <- function(D) gs_power(HR, D, r, b, t_frac) - power
  ceiling(uniroot(f, c(4, 1e6))$root)
}

# Smallest observed HR that wins (the "critical HR") at D events
critical_HR <- function(D, r, z, max_HR = 1) {
  p <- r / (1 + r)
  min(exp(-z / sqrt(D * p * (1 - p))), max_HR)
}

# Expected events by calendar time t (deterministic expected enrollment)
expected_events <- function(t, hP, hD, d, r, peak, ramp, Ta) {
  F <- function(s, h) h / (h + d) * (1 - exp(-(h + d) * s))
  lam <- function(u) peak * pmin(u / max(ramp, 1e-9), 1)
  sapply(t, function(tt) {
    up <- min(tt, Ta)
    if (up <= 0) return(0)
    integrate(function(u) lam(u) *
      (F(tt - u, hP) / (1 + r) + r * F(tt - u, hD) / (1 + r)), 0, up)$value
  })
}

# Expected calendar time (months from FPI) at which D events are reached
time_to_events <- function(D, hP, hD, d, r, peak, ramp, Ta, tmax) {
  g <- function(t) expected_events(t, hP, hD, d, r, peak, ramp, Ta) - D
  if (g(tmax) < 0) return(NA)
  uniroot(g, c(1e-6, tmax))$root
}

# Simulate one trial; returns readout timing, observed HR, z and success
sim_trial <- function(hP, hD, d, D_final, D_int, bounds) {
  r <- inp$alloc_ratio; N <- inp$N_total
  peak <- inp$peak_rate
  if (inp$rate_cv > 0) {
    k <- 1 / inp$rate_cv^2
    peak <- peak * rgamma(1, shape = k, rate = k)
  }
  enr  <- inv_cum_enroll(cumsum(rexp(N)), peak, inp$ramp_months)
  nD   <- round(N * r / (1 + r))
  arm  <- sample(c(rep(1, nD), rep(0, N - nD)))          # 1 = drug
  Tev  <- rexp(N, ifelse(arm == 1, hD, hP))
  Cdo  <- if (d > 0) rexp(N, d) else rep(Inf, N)
  cal_ev <- sort((enr + Tev)[Tev <= Cdo])                # calendar event times

  cut_time <- function(D) {
    if (length(cal_ev) >= D) min(cal_ev[D], inp$max_duration) else inp$max_duration
  }
  analyse <- function(tc) {
    inc <- enr < tc
    fu  <- pmin(Tev, Cdo, tc - enr)[inc]
    st  <- (Tev <= pmin(Cdo, tc - enr))[inc]
    a   <- arm[inc]
    if (sum(st) < 2 || length(unique(a)) < 2) return(c(hr = NA, z = NA, ev = sum(st), n = sum(inc)))
    fit <- coxph(Surv(fu, st) ~ a)
    b   <- unname(coef(fit))
    c(hr = exp(b), z = -sign(b) * sqrt(fit$score), ev = sum(st), n = sum(inc))
  }

  out <- c(t_int = NA, hr_int = NA, z_int = NA, stop_int = 0)
  if (!is.na(D_int)) {
    ti <- cut_time(D_int); ai <- analyse(ti)
    win_i <- isTRUE(ai["z"] >= bounds["interim"] && ai["hr"] <= inp$max_success_HR)
    out <- c(t_int = ti, hr_int = ai[["hr"]], z_int = ai[["z"]], stop_int = as.numeric(win_i))
  }
  tf <- cut_time(D_final); af <- analyse(tf)
  win_f <- isTRUE(af["z"] >= bounds["final"] && af["hr"] <= inp$max_success_HR)
  success <- out[["stop_int"]] == 1 || win_f
  c(out,
    t_final = tf, hr_final = af[["hr"]], z_final = af[["z"]],
    events_final = af[["ev"]], n_at_final = af[["n"]],
    events_reached = as.numeric(length(cal_ev) >= D_final && cal_ev[D_final] <= inp$max_duration),
    readout = if (out[["stop_int"]] == 1) out[["t_int"]] else tf,
    success = as.numeric(success))
}


## 3. DESIGN: EVENTS, BOUNDS, TIMELINE ---------------------------------------
set.seed(inp$seed)
r      <- inp$alloc_ratio
bounds <- gs_bounds(inp$alpha, inp$interim_frac)
D_final <- if (is.na(inp$n_events)) {
  events_needed(inp$design_HR, inp$alpha, inp$power_target, r, inp$interim_frac)
} else inp$n_events
D_int  <- if (is.na(inp$interim_frac)) NA else ceiling(inp$interim_frac * D_final)
Ta     <- inv_cum_enroll(inp$N_total, inp$peak_rate, inp$ramp_months)  # accrual time
d_haz  <- dropout_hazard(inp$dropout_annual)
crit_final <- critical_HR(D_final, r, bounds["final"], inp$max_success_HR)
crit_int   <- if (is.na(D_int)) NA else critical_HR(D_int, r, bounds["interim"], inp$max_success_HR)

if (D_final > inp$N_total) warning("Target events exceed N_total: the readout can never happen.")

cat("\n================ DESIGN ================\n")
cat(sprintf("Target events (final)       : %d  (powered %.0f%% for HR %.2f, alpha %.3f 2-sided)\n",
            D_final, 100 * inp$power_target, inp$design_HR, inp$alpha))
if (!is.na(D_int)) cat(sprintf("Interim events              : %d  (z bound %.3f, critical HR %.3f)\n",
                               D_int, bounds["interim"], crit_int))
cat(sprintf("Final z bound               : %.3f\n", bounds["final"]))
cat(sprintf("Critical HR at final        : %.3f  (observed HR must be below this to win)\n", crit_final))
cat(sprintf("Expected enrollment period  : %.1f months (LPI ~ %s)\n", Ta, format(months_to_date(Ta))))


## 4. SCENARIO GRID + ANALYTIC PREDICTIONS -----------------------------------
grid <- expand.grid(pbo_median = inp$pbo_median, drug_median = inp$drug_median)
grid$true_HR <- grid$pbo_median / grid$drug_median
grid$weight  <- if (is.null(inp$scenario_weights)) 1 / nrow(grid) else
  inp$scenario_weights / sum(inp$scenario_weights)

grid$t_final_analytic <- mapply(function(mp, md) time_to_events(
  D_final, hazard_from_median(mp), hazard_from_median(md), d_haz, r,
  inp$peak_rate, inp$ramp_months, Ta, inp$max_duration), grid$pbo_median, grid$drug_median)
grid$t_int_analytic <- if (is.na(D_int)) NA else mapply(function(mp, md) time_to_events(
  D_int, hazard_from_median(mp), hazard_from_median(md), d_haz, r,
  inp$peak_rate, inp$ramp_months, Ta, inp$max_duration), grid$pbo_median, grid$drug_median)
grid$PoS_analytic <- gs_power(grid$true_HR, D_final, r, bounds, inp$interim_frac, inp$max_success_HR)


## 5. SIMULATION -------------------------------------------------------------
cat(sprintf("\nSimulating %d trials x %d scenarios ...\n", inp$n_sim, nrow(grid)))
sim_list <- vector("list", nrow(grid))
pb <- txtProgressBar(min = 0, max = nrow(grid), style = 3)
for (i in seq_len(nrow(grid))) {
  hP <- hazard_from_median(grid$pbo_median[i])
  hD <- hazard_from_median(grid$drug_median[i])
  s  <- t(replicate(inp$n_sim, sim_trial(hP, hD, d_haz, D_final, D_int, bounds)))
  sim_list[[i]] <- data.frame(scenario = i, pbo_median = grid$pbo_median[i],
                              drug_median = grid$drug_median[i],
                              true_HR = grid$true_HR[i], s)
  setTxtProgressBar(pb, i)
}
close(pb)
sim_results <- do.call(rbind, sim_list)


## 6. SUMMARY ----------------------------------------------------------------
q <- function(x, p) unname(quantile(x, p, na.rm = TRUE))
summary_tbl <- do.call(rbind, lapply(split(sim_results, sim_results$scenario), function(s) {
  i <- s$scenario[1]
  data.frame(
    pbo_median      = grid$pbo_median[i],
    drug_median     = grid$drug_median[i],
    true_HR         = round(grid$true_HR[i], 3),
    readout_mo      = round(grid$t_final_analytic[i], 1),       # analytic, final
    readout_mo_sim  = round(q(s$t_final, 0.5), 1),               # simulated median
    readout_mo_p10  = round(q(s$t_final, 0.1), 1),
    readout_mo_p90  = round(q(s$t_final, 0.9), 1),
    readout_date    = format(months_to_date(q(s$t_final, 0.5))),
    interim_mo      = round(grid$t_int_analytic[i], 1),          # analytic, NA if no interim
    decision_mo_sim = round(q(s$readout, 0.5), 1),               # interim win or final
    obs_HR_median   = round(q(s$hr_final, 0.5), 3),
    obs_HR_p10      = round(q(s$hr_final, 0.1), 3),
    obs_HR_p90      = round(q(s$hr_final, 0.9), 3),
    P_stop_interim  = round(mean(s$stop_int), 3),
    PoS_analytic    = round(grid$PoS_analytic[i], 3),
    PoS_sim         = round(mean(s$success), 3),
    P_events_reached = round(mean(s$events_reached), 3)
  )
}))
rownames(summary_tbl) <- NULL
summary_tbl <- summary_tbl[order(summary_tbl$true_HR), ]

cat("\n================ RESULTS BY SCENARIO ================\n")
cat("readout_mo = months from FPI to the final analysis (analytic); _sim = simulated median\n")
cat("decision_mo_sim = median time the result is known (interim stop, else final)\n")
print(summary_tbl, row.names = FALSE)

# --- Overall probability of success ---
PoS_weighted <- sum(grid$weight * tapply(sim_results$success, sim_results$scenario, mean))

n_prior   <- 20000
works     <- runif(n_prior) < inp$p_drug_works
prior_HR  <- ifelse(works, exp(rnorm(n_prior, log(inp$prior_HR_mean), inp$prior_logHR_sd)), 1)
hr_grid   <- seq(0.3, 1.3, by = 0.005)
pow_grid  <- gs_power(hr_grid, D_final, r, bounds, inp$interim_frac, inp$max_success_HR)
pow_prior <- approx(hr_grid, pow_grid, xout = pmin(pmax(prior_HR, 0.3), 1.3))$y
assurance <- list(
  PoS_scenario_weighted = PoS_weighted,
  PoS_prior_assurance   = mean(pow_prior),
  P_true_HR_below_1     = mean(prior_HR < 1),
  P_win_is_real         = sum(pow_prior * (prior_HR < 1)) / sum(pow_prior)
)

# Readout timing pooled over scenarios (weighted)
w_rows   <- grid$weight[sim_results$scenario] / inp$n_sim
ord      <- order(sim_results$readout)
cum_w    <- cumsum(w_rows[ord])
pooled_q <- sapply(c(0.1, 0.5, 0.9), function(p) sim_results$readout[ord][which(cum_w >= p)[1]])

cat("\n================ OVERALL ================\n")
cat(sprintf("Readout timing (pooled, weighted) : median %.1f mo [%s], 80%% range %.1f - %.1f mo\n",
            pooled_q[2], format(months_to_date(pooled_q[2])), pooled_q[1], pooled_q[3]))
cat(sprintf("PoS, weighted over scenario grid  : %.1f%%\n", 100 * assurance$PoS_scenario_weighted))
cat(sprintf("PoS, assurance over HR prior      : %.1f%%  (prior HR %.2f, logSD %.2f, P(works) %.2f)\n",
            100 * assurance$PoS_prior_assurance, inp$prior_HR_mean, inp$prior_logHR_sd, inp$p_drug_works))
cat(sprintf("P(true HR < 1) under prior        : %.1f%%  (ceiling on PoS)\n", 100 * assurance$P_true_HR_below_1))
cat(sprintf("P(a win is a true positive)       : %.1f%%\n", 100 * assurance$P_win_is_real))


## 7. PLOTS ------------------------------------------------------------------
make_plots <- function() {
  ord_s  <- order(grid$true_HR)
  cols   <- hcl.colors(nrow(grid), "Viridis")[rank(grid$true_HR, ties.method = "first")]
  lab    <- sprintf("%g/%g", grid$pbo_median, grid$drug_median)

  # 1. Expected enrollment and events over time
  tt <- seq(0, min(inp$max_duration, max(grid$t_final_analytic, na.rm = TRUE) * 1.3), length.out = 200)
  plot(tt, pmin(cum_enroll(tt, inp$peak_rate, inp$ramp_months), inp$N_total), type = "l",
       lwd = 2, lty = 2, col = "grey40", ylim = c(0, inp$N_total),
       xlab = "Months from first patient in", ylab = "Patients / events",
       main = "Expected enrollment and events by scenario")
  for (i in seq_len(nrow(grid))) {
    lines(tt, expected_events(tt, hazard_from_median(grid$pbo_median[i]),
          hazard_from_median(grid$drug_median[i]), d_haz, r, inp$peak_rate,
          inp$ramp_months, Ta), col = cols[i], lwd = 1.5)
  }
  abline(h = D_final, col = "firebrick", lty = 3)
  if (!is.na(D_int)) abline(h = D_int, col = "darkorange", lty = 3)
  legend("topleft", bty = "n", cex = 0.8,
         legend = c("Enrollment", "Events (darker = lower true HR)", "Final events", "Interim events")[c(1:3, if (!is.na(D_int)) 4)],
         col = c("grey40", cols[ord_s[1]], "firebrick", "darkorange")[c(1:3, if (!is.na(D_int)) 4)],
         lty = c(2, 1, 3, 3)[c(1:3, if (!is.na(D_int)) 4)], lwd = 2)

  # 2. Readout timing by scenario
  sr <- sim_results[order(sim_results$true_HR), ]
  sr$lab <- factor(sprintf("HR %.2f\n(%g/%g)", sr$true_HR, sr$pbo_median, sr$drug_median),
                   levels = unique(sprintf("HR %.2f\n(%g/%g)", sr$true_HR, sr$pbo_median, sr$drug_median)))
  op <- par(mar = c(6, 4, 3, 1))
  boxplot(t_final ~ lab, data = sr, col = cols[ord_s], las = 2, cex.axis = 0.6, outline = FALSE,
          xlab = "", ylab = "Months from FPI", main = "Final analysis timing (simulated)")
  par(op)

  # 3. Observed HR at final by scenario
  op <- par(mar = c(6, 4, 3, 1))
  boxplot(hr_final ~ lab, data = sr, col = cols[ord_s], las = 2, cex.axis = 0.6, outline = FALSE,
          xlab = "", ylab = "Observed HR at final", main = "Observed HR distribution (simulated)")
  points(seq_len(nrow(grid)), grid$true_HR[ord_s], pch = 4, col = "black", lwd = 2)
  abline(h = crit_final, col = "firebrick", lty = 2)
  legend("topleft", bty = "n", cex = 0.8, pch = c(4, NA), lty = c(NA, 2),
         col = c("black", "firebrick"), legend = c("True HR", "Critical HR (win below)"))
  par(op)

  # 4. PoS vs true HR
  plot(hr_grid, pow_grid, type = "l", lwd = 2, xlim = c(0.3, 1.1), ylim = c(0, 1),
       xlab = "True hazard ratio", ylab = "Probability of success",
       main = sprintf("PoS vs true HR  (%d events)", D_final))
  points(grid$true_HR, summary_tbl$PoS_sim[match(round(grid$true_HR, 3), summary_tbl$true_HR)],
         pch = 19, col = cols)
  abline(v = inp$design_HR, lty = 3); abline(h = inp$power_target, lty = 3)
  par(new = TRUE)
  dens <- density(prior_HR[works], from = 0.3, to = 1.3)
  plot(dens$x, dens$y, type = "l", col = "steelblue", lty = 2, axes = FALSE,
       xlim = c(0.3, 1.1), xlab = "", ylab = "", ylim = c(0, max(dens$y) * 1.1))
  legend("topright", bty = "n", cex = 0.8, lty = c(1, NA, 2), pch = c(NA, 19, NA),
         col = c("black", "grey30", "steelblue"),
         legend = c("Analytic", "Simulated scenarios", "Prior on true HR"))

  # 5. PoS heatmap: placebo x drug median
  z <- matrix(NA, length(inp$pbo_median), length(inp$drug_median))
  for (i in seq_len(nrow(grid))) {
    z[match(grid$pbo_median[i], inp$pbo_median), match(grid$drug_median[i], inp$drug_median)] <-
      mean(sim_results$success[sim_results$scenario == i])
  }
  image(seq_along(inp$pbo_median), seq_along(inp$drug_median), z, zlim = c(0, 1),
        col = hcl.colors(50, "Blue-Red 3", rev = TRUE), axes = FALSE,
        xlab = "Placebo median (months)", ylab = "Drug median (months)",
        main = "Probability of success (simulated)")
  axis(1, seq_along(inp$pbo_median), inp$pbo_median)
  axis(2, seq_along(inp$drug_median), inp$drug_median)
  for (i in seq_len(nrow(grid))) {
    x <- match(grid$pbo_median[i], inp$pbo_median); y <- match(grid$drug_median[i], inp$drug_median)
    text(x, y, sprintf("%.0f%%\nHR %.2f", 100 * z[x, y], grid$true_HR[i]), cex = 0.75,
         col = if (abs(z[x, y] - 0.5) > 0.3) "white" else "black")
  }
  box()

  # 6. Pooled readout distribution (as calendar dates)
  hist(sim_results$readout, breaks = 40, col = "grey80", border = "white",
       xlab = "Months from FPI", main = "Readout timing (all scenarios pooled)")
  abline(v = pooled_q, col = "firebrick", lty = c(3, 1, 3), lwd = 2)
  mtext(sprintf("Median %s  (80%%: %s to %s)", format(months_to_date(pooled_q[2])),
                format(months_to_date(pooled_q[1])), format(months_to_date(pooled_q[3]))),
        side = 3, cex = 0.8)
}
make_plots()


## 8. SAVE (optional) --------------------------------------------------------
if (!is.null(inp$out_dir)) {
  dir.create(inp$out_dir, showWarnings = FALSE, recursive = TRUE)
  write.csv(summary_tbl, file.path(inp$out_dir, "scenario_summary.csv"), row.names = FALSE)
  write.csv(sim_results, file.path(inp$out_dir, "simulated_trials.csv"), row.names = FALSE)
  pdf(file.path(inp$out_dir, "plots.pdf"), width = 9, height = 6)
  make_plots()
  dev.off()
  cat(sprintf("\nSaved outputs to %s/\n", normalizePath(inp$out_dir)))
}
