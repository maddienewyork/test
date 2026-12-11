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
