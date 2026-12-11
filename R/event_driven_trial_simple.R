###############################################################################
#  SIMPLE EVENT-DRIVEN TRIAL CALCULATOR (no simulation)
#  1. When will the target events be reached?   2. What HR will we see?
#  3. What is the probability of success?
#  Edit the inputs, then Source. All numbers below are placeholders.
###############################################################################

## INPUTS ----
N             <- 700            # patients randomized (1:1)
accrual_mo    <- 36             # months from first to last patient in
fpi_date      <- as.Date("2022-08-01")
D             <- 200            # target events for the final analysis
alpha         <- 0.05           # two-sided
dropout_yr    <- 0.05           # annual dropout probability
pbo_rate_yr   <- c(0.06, 0.08, 0.10)   # placebo annual event rate (range)
true_HR       <- c(0.60, 0.70, 0.80, 0.90, 1.00)  # drug effect (range)
prior_HR      <- 0.75           # your best guess at the true HR ...
prior_sd      <- 0.15           # ... and uncertainty (SD of log HR)

## CALCULATIONS ----
mo_hazard <- function(p_yr) -log(1 - p_yr) / 12
d_haz <- mo_hazard(dropout_yr)

# Expected events by month t, uniform accrual, exponential events and dropout
exp_events <- function(t, h_pbo, hr) {
  frac <- function(s, h) h / (h + d_haz) * (1 - exp(-(h + d_haz) * s))
  f <- function(u) 0.5 * frac(t - u, h_pbo) + 0.5 * frac(t - u, h_pbo * hr)
  N / accrual_mo * integrate(f, 0, min(t, accrual_mo))$value
}
readout_mo <- function(h_pbo, hr) {
  g <- function(t) exp_events(t, h_pbo, hr) - D
  if (g(600) < 0) return(NA)            # never reached within 50 years
  uniroot(g, c(1, 600))$root
}

z      <- qnorm(1 - alpha / 2)
se     <- 2 / sqrt(D)                   # SE of log HR at D events, 1:1
crit_HR <- exp(-z * se)                 # observed HR must be below this
power  <- function(hr) pnorm(-log(hr) / se - z)

## 1 & 2 & 3 BY SCENARIO ----
res <- expand.grid(pbo_rate_yr = pbo_rate_yr, true_HR = true_HR)
res$readout_mo   <- mapply(function(p, hr) readout_mo(mo_hazard(p), hr),
                           res$pbo_rate_yr, res$true_HR)
res$readout_date <- fpi_date + round(res$readout_mo * 30.4375)
res$obs_HR_lo80  <- exp(log(res$true_HR) - 1.28 * se)
res$obs_HR_hi80  <- exp(log(res$true_HR) + 1.28 * se)
res$PoS          <- power(res$true_HR)
res[, c("readout_mo", "obs_HR_lo80", "obs_HR_hi80", "PoS")] <-
  round(res[, c("readout_mo", "obs_HR_lo80", "obs_HR_hi80", "PoS")], 2)

## OVERALL PoS (assurance) over your belief about the true HR ----
assurance <- pnorm((-log(prior_HR) / se - z) / sqrt(1 + prior_sd^2 / se^2))

cat(sprintf("Critical HR: %.3f (observed HR must be below this to win)\n", crit_HR))
print(res, row.names = FALSE)
cat(sprintf("\nOverall probability of success (assurance): %.0f%%\n", 100 * assurance))

## PLOTS (one per question; page through them in the Plots pane) ----
cols <- hcl.colors(length(pbo_rate_yr), "Dark 3")

# 1. TIMING: expected events over time, one line per placebo rate (at prior_HR)
tt <- seq(1, max(res$readout_mo, na.rm = TRUE) * 1.15, length.out = 150)
plot(NA, xlim = range(tt), ylim = c(0, D * 1.3), xlab = "Months from first patient in",
     ylab = "Expected events", main = sprintf("1. When is the readout?  (true HR %.2f)", prior_HR))
for (i in seq_along(pbo_rate_yr)) {
  ev <- sapply(tt, exp_events, h_pbo = mo_hazard(pbo_rate_yr[i]), hr = prior_HR)
  lines(tt, ev, col = cols[i], lwd = 2)
  t_hit <- readout_mo(mo_hazard(pbo_rate_yr[i]), prior_HR)
  points(t_hit, D, pch = 19, col = cols[i])
  text(t_hit, D, format(fpi_date + round(t_hit * 30.4375), "%b %Y"), pos = 3, cex = 0.8, col = cols[i])
}
abline(h = D, lty = 2, col = "grey40")
legend("topleft", bty = "n", lwd = 2, col = cols,
       legend = sprintf("Placebo %.0f%%/yr", 100 * pbo_rate_yr))

# 2. PREDICTED HR: likely range of the observed HR for each true HR
plot(true_HR, true_HR, ylim = range(c(res$obs_HR_lo80, res$obs_HR_hi80)), pch = 19,
     xlab = "True HR", ylab = "Observed HR at readout",
     main = "2. What HR will we see?  (dot = most likely, bar = 80% range)")
arrows(true_HR, exp(log(true_HR) - 1.28 * se), true_HR, exp(log(true_HR) + 1.28 * se),
       angle = 90, code = 3, length = 0.05, lwd = 2)
abline(h = crit_HR, col = "firebrick", lty = 2)
text(min(true_HR) + 0.02, crit_HR, sprintf("Win below %.2f", crit_HR), pos = 1, adj = 0, cex = 0.8, col = "firebrick")

# 3. PoS: success probability by true HR, with your belief about the HR
hr_grid <- seq(0.4, 1.1, by = 0.005)
plot(hr_grid, power(hr_grid), type = "l", lwd = 2, ylim = c(0, 1),
     xlab = "True HR", ylab = "Probability of success",
     main = sprintf("3. Will it win?  Overall PoS %.0f%%", 100 * assurance))
belief <- dnorm(log(hr_grid), log(prior_HR), prior_sd)
polygon(c(hr_grid, rev(hr_grid)), c(belief / max(belief) * 0.5, rep(0, length(hr_grid))),
        col = adjustcolor("steelblue", 0.25), border = NA)
legend("topright", bty = "n", lwd = c(2, 8), col = c("black", adjustcolor("steelblue", 0.4)),
       legend = c("PoS if this is the true HR", "Your belief about the true HR"))
