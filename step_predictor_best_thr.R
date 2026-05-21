# Custom recipe step: select predictors whose univariate score passes a
# tunable threshold. Mirrors important::step_predictor_best but exposes
# `score_threshold` (tunable) and `min_terms` (a floor that guarantees at
# least N predictors survive even when the threshold is too strict).

library(recipes)
library(rlang)
library(dplyr)
library(tibble)
library(important)
library(filtro)
library(dials)

step_predictor_best_thr <- function(recipe, ..., score, role = NA,
                                    trained = FALSE,
                                    score_threshold = 0.55,
                                    min_terms = 2L,
                                    results = NULL, removals = NULL,
                                    skip = FALSE,
                                    id = rand_id("predictor_best_thr")) {
  add_step(recipe, step_predictor_best_thr_new(
    terms = enquos(...),
    score = score,
    role = role,
    trained = trained,
    score_threshold = score_threshold,
    min_terms = as.integer(min_terms),
    results = results,
    removals = removals,
    skip = skip,
    id = id
  ))
}

step_predictor_best_thr_new <- function(terms, score, role, trained,
                                        score_threshold, min_terms,
                                        results, removals, skip, id) {
  step(
    subclass = "predictor_best_thr",
    terms = terms,
    score = score,
    role = role,
    trained = trained,
    score_threshold = score_threshold,
    min_terms = min_terms,
    results = results,
    removals = removals,
    skip = skip,
    id = id
  )
}

prep.step_predictor_best_thr <- function(x, training, info = NULL, ...) {
  col_names <- recipes_eval_select(x$terms, training, info)
  outcome <- info$variable[info$role == "outcome"]
  n_total <- length(col_names)
  min_keep <- min(max(1L, as.integer(x$min_terms)), n_total)

  fm <- stats::as.formula(paste(outcome, "~ ."))
  score_res <- important:::compute_score(
    paste0("score_", x$score),
    args = list(),
    form = fm,
    data = training[, c(outcome, col_names)],
    weights = NULL
  )
  score_df <- filtro::fill_safe_value(score_res, return_results = TRUE, transform = TRUE)

  maximize <- score_res@direction == "maximize"

  keepers <- if (maximize) {
    dplyr::filter(score_df, score >= x$score_threshold)
  } else {
    dplyr::filter(score_df, score <= x$score_threshold)
  }

  if (nrow(keepers) < min_keep) {
    keepers <- if (maximize) {
      dplyr::slice_max(score_df, score, n = min_keep, with_ties = FALSE)
    } else {
      dplyr::slice_min(score_df, score, n = min_keep, with_ties = FALSE)
    }
  }

  removals <- setdiff(score_df$predictor, dplyr::pull(keepers, predictor))

  step_predictor_best_thr_new(
    terms = x$terms,
    score = x$score,
    role = x$role,
    trained = TRUE,
    score_threshold = x$score_threshold,
    min_terms = x$min_terms,
    results = score_res@results,
    removals = removals,
    skip = x$skip,
    id = x$id
  )
}

bake.step_predictor_best_thr <- function(object, new_data, ...) {
  new_data[, !(colnames(new_data) %in% object$removals), drop = FALSE]
}

print.step_predictor_best_thr <- function(x, width = max(20, options()$width - 30), ...) {
  title <- paste0("Predictor score threshold filter (>= ", x$score_threshold,
                  ", min_terms = ", x$min_terms, ") on ")
  recipes::print_step(x$removals, x$terms, x$trained, title, width)
  invisible(x)
}

tidy.step_predictor_best_thr <- function(x, ...) {
  if (is_trained(x)) {
    res <- tibble::as_tibble(x$results)
    res$removed <- res$predictor %in% x$removals
  } else {
    res <- tibble::tibble(
      outcome = character(0),
      predictor = character(0),
      score = double(0),
      removed = logical(0)
    )
  }
  res$id <- x$id
  res
}

tunable.step_predictor_best_thr <- function(x, ...) {
  tibble::tibble(
    name = "score_threshold",
    call_info = list(list(fun = "score_threshold")),
    source = "recipe",
    component = "step_predictor_best_thr",
    component_id = x$id
  )
}

# dials parameter — adjust range to match your scoring function.
# roc_auc lives in [0.5, 1]; cor_pearson in [-1, 1] (post-transform).
score_threshold <- function(range = c(0.5, 0.9), trans = NULL) {
  dials::new_quant_param(
    type = "double",
    range = range,
    inclusive = c(TRUE, TRUE),
    trans = trans,
    label = c(score_threshold = "Score threshold"),
    finalize = NULL
  )
}
