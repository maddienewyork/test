###############################################################################
#  SIMPLE POWER CALCULATOR: what effect is the trial powered for?
#  Edit the INPUTS, then Source (Ctrl/Cmd + Shift + S).
#  Two-arm superiority trial. Uses standard normal-approximation formulas.
###############################################################################

## INPUTS ----
endpoint   <- "time_to_event"  # "time_to_event", "binary" or "continuous"
N          <- 700        # total patients randomized
ratio      <- 1          # drug : placebo  (2 = 2:1)
alpha      <- 0.05       # two-sided
power      <- 0.90       # target power
dropout    <- 0.10       # share of patients with no usable result (binary/continuous)

# time_to_event only: give the number of events, or leave NA to estimate it
events        <- NA      # events at the final analysis (e.g. 200)
pct_with_event <- 0.30   # if events is NA: expected share of patients with an event

# binary only
control_rate     <- 0.20 # response / event rate on placebo
higher_is_better <- FALSE # TRUE if the drug should raise the rate (e.g. response)

# continuous only
sd_outcome <- 10         # standard deviation of the outcome

## CALCULATION ----
p  <- ratio / (1 + ratio)                  # share randomized to drug
zA <- qnorm(1 - alpha / 2)
zB <- qnorm(power)

if (endpoint == "time_to_event") {
  D <- if (is.na(events)) round(N * pct_with_event) else events
  info <- sqrt(D * p * (1 - p))
  effect   <- exp(-(zA + zB) / info)       # HR the trial is powered for
  critical <- exp(-zA / info)              # largest observed HR that wins
  pow_at   <- function(hr) pnorm(-log(hr) * info - zA)
  grid     <- seq(0.4, 1, by = 0.005)
  cat(sprintf("Events: %d\nPowered (%.0f%%) for HR = %.3f\nCritical HR (observed HR must be below): %.3f\n",
              D, 100 * power, effect, critical))
  xlab <- "True hazard ratio"

} else {
  n_eval <- N * (1 - dropout)
  n1 <- n_eval * p; n0 <- n_eval * (1 - p)  # drug, placebo

  if (endpoint == "continuous") {
    se     <- sd_outcome * sqrt(1 / n1 + 1 / n0)
    effect <- (zA + zB) * se               # difference in means
    critical <- zA * se
    pow_at <- function(d) pnorm(abs(d) / se - zA)
    grid   <- seq(0, effect * 1.8, length.out = 200)
    cat(sprintf("Evaluable patients: %.0f\nPowered (%.0f%%) for a mean difference = %.2f (%.2f SD)\nCritical difference (observed must exceed): %.2f\n",
                n_eval, 100 * power, effect, effect / sd_outcome, critical))
    xlab <- "True difference in means"

  } else if (endpoint == "binary") {
    p0 <- control_rate
    pow_at <- function(p1) sapply(p1, function(q) {
      pbar <- p * q + (1 - p) * p0
      se0  <- sqrt(pbar * (1 - pbar) * (1 / n1 + 1 / n0))
      se1  <- sqrt(q * (1 - q) / n1 + p0 * (1 - p0) / n0)
      pnorm((abs(q - p0) - zA * se0) / se1)
    })
    lim    <- if (higher_is_better) c(p0, 0.9999) else c(1e-4, p0)
    effect <- uniroot(function(q) pow_at(q) - power,
                      if (higher_is_better) c(p0 + 1e-6, 0.9999) else c(1e-4, p0 - 1e-6))$root
    grid   <- seq(lim[1], lim[2], length.out = 200)
    cat(sprintf("Evaluable patients: %.0f\nPowered (%.0f%%) for drug rate = %.1f%% vs placebo %.1f%%\n  difference %.1f points, relative risk %.2f, odds ratio %.2f\n",
                n_eval, 100 * power, 100 * effect, 100 * p0, 100 * (effect - p0), effect / p0,
                (effect / (1 - effect)) / (p0 / (1 - p0))))
    xlab <- "True drug-arm rate"
  } else stop("endpoint must be 'time_to_event', 'binary' or 'continuous'")
}

## PLOT: power across true effects ----
plot(grid, pow_at(grid), type = "l", lwd = 2, ylim = c(0, 1),
     xlab = xlab, ylab = "Power", main = "Power by true effect")
abline(h = power, lty = 3); abline(v = effect, col = "firebrick", lty = 2)
points(effect, power, pch = 19, col = "firebrick")
