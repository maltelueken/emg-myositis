
library(haven)
library(tidyr)
library(dplyr)
library(ggplot2)
library(lme4)
library(tidymodels)
library(probably)
library(desirability2)

df <- read_spss("data/raw/IIM EMG edit3.sav")

names(df)

general_cols <- c("Participant_Id", "Subtype_Myositis_Mimics", "Sex", "Age")

pred_cols <- c(
  "Fib_PSW",
  "spont_fasc",
  "contr_dur",
  "contr_poly",
  "onder1mv",
  "maxcontr_comm"
)

df_prep_wide <- df |>
  select(contains(c(general_cols, pred_cols)) & !contains("overall")) |> # Select only relevant columns
  mutate(across(contains(pred_cols), as.numeric)) |>
  rename_with(tolower, everything()) |>
  rename_with(.fn = function(.x) sub("^ampl_([A-Za-z0-9]+)_dich_(.+)$", "ampl_\\2_\\1", .x), .cols = contains("dich_onder1mv")) |>
  rename(mimics_myositis = subtype_myositis_mimics) |>
  mutate(across(all_of(c("participant_id", "mimics_myositis", "sex")), haven::as_factor))

df_fit <- df_prep_wide |>
  select(-participant_id)

set.seed(123)

data_split <- initial_split(
  df_fit,
  prop = 3/4,
  strata = mimics_myositis
)

df_train <- training(data_split)
df_test <- testing(data_split)

df_train |>
  count(mimics_myositis)

df_train |>
  group_by(sex) |>
  count(mimics_myositis)

df_test |>
  count(mimics_myositis)

df_test |>
  group_by(sex) |>
  count(mimics_myositis)

set.seed(123)

cv_val <- vfold_cv(df_train, v = 5, strata = mimics_myositis)

recipe_median_impute <- recipe(mimics_myositis ~ ., data = df_fit) |>
  step_nzv(all_predictors()) |>
  step_filter_missing(all_predictors()) |>
  step_impute_median(all_numeric_predictors()) |>
  step_normalize(all_numeric_predictors()) |>
  step_dummy(all_nominal_predictors())

recipe_knn_impute <- recipe(mimics_myositis ~ ., data = df_fit) |>
  step_nzv(all_predictors()) |>
  step_filter_missing(all_predictors()) |>
  step_impute_knn(all_predictors()) |>
  step_normalize(all_numeric_predictors()) |>
  step_dummy(all_nominal_predictors())

recipe_bag_impute <- recipe(mimics_myositis ~ ., data = df_fit) |>
  step_nzv(all_predictors()) |>
  step_filter_missing(all_predictors()) |>
  step_impute_bag(all_predictors()) |>
  step_normalize(all_numeric_predictors()) |>
  step_dummy(all_nominal_predictors())

spec_lr <- logistic_reg(
  penalty = tune(),
  mixture = 1
) |>
  set_engine("glmnet")

spec_bt <- boost_tree(
  mode = "classification",
  trees = 500L,
  tree_depth = 6,
  mtry = tune(),
  learn_rate = tune()
) |>
  set_engine("xgboost")

penalty_grid = tibble(penalty = 10^seq(-4, 0, length.out = 50))

wflow_set <- workflow_set(
    preproc = list(median = recipe_median_impute, knn = recipe_knn_impute, bag = recipe_bag_impute),
    models = list(lr = spec_lr, bt = spec_bt)
  ) |>
  option_add(
    grid = penalty_grid,
    id = "median_lr"
  ) |>
  option_add(
    grid = penalty_grid,
    id = "knn_lr"
  ) |>
  option_add(
    grid = penalty_grid,
    id = "bag_lr"
  ) |>
  option_add(control = control_grid(save_pred = TRUE))

m_set <- metric_set(
  accuracy,
  roc_auc,
  brier_class,
  equal_opportunity(sex),
  equalized_odds(sex),
  demographic_parity(sex)
)

set.seed(123)

wflow_set_fit <- workflow_map(
  wflow_set, 
  verbose = TRUE,
  seed = 123, 
  metrics = m_set,
  resamples = cv_val,
  
)

wflow_set_fit |>
  collect_metrics() |>
  ggplot(aes(x = model, y = mean)) +
  facet_wrap(~ .metric + preproc) +
  geom_violin() +
  geom_point() +
  geom_line() + 
  geom_hline(yintercept = 0) +
  scale_y_continuous(name = "Mean score", limits = c(0, 1), breaks = seq(0, 1, 0.2))
  
rank_results(wflow_set_fit, rank_metric = "roc_auc") %>%
  filter(.metric == "roc_auc")

autoplot(wflow_set_fit, id = "median_lr")

autoplot(wflow_set_fit, id = "median_bt") +
  geom_line()

best_workflow <- wflow_set_fit |>
  extract_workflow_set_result("median_lr")

best_params <- best_workflow |>
  # select_best(metric = "roc_auc")
  select_by_pct_loss(metric = "roc_auc", limit = 10, desc(penalty))

best_params

lr_auc <- best_workflow |> 
  collect_predictions(parameters = best_params) |>
  roc_curve(mimics_myositis, .pred_Mimics) |>
  mutate(model = "Logistic Regression")

best_workflow |>
  collect_metrics() |>
  filter(.config == best_params$.config)

autoplot(lr_auc)

final_model_config <-
  extract_workflow(wflow_set_fit, "median_lr") %>%
  finalize_workflow(best_params)

final_model_fit_train <- final_model_config |>
  fit(df_train)

final_model_coefs <- final_model_fit_train |>
  tidy()

final_model_coefs_filtered <- final_model_coefs |>
  filter(estimate != 0) |>
  separate("term", into = c("pred", "muscle"), sep = "_(?=[^_]*$)")

final_model_coefs_filtered |>
  arrange(desc(abs(estimate)))

final_model_coefs_filtered |>
  group_by(muscle) |>
  count()

best_workflow_predictions <- best_workflow |>
  collect_predictions(parameters = best_params)

best_workflow_predictions |>
  cal_plot_windowed(truth = mimics_myositis, estimate = .pred_Myositis, event_level = "second", step_size = 0.025)

best_workflow_predictions |>
  ggplot(aes(.pred_Myositis)) +
  geom_histogram(col = "white", bins = 40) +
  facet_wrap(~ mimics_myositis, ncol = 1) +
  geom_rug(col = "blue", alpha = 1 / 2) + 
  labs(x = "Probability Estimate of myositis")

best_workflow_resamples <- final_model_config |>
  fit_resamples(cv_val, control = control_resamples(save_pred = TRUE))

logit_val_best <- cal_validate_logistic(
  best_workflow_resamples,
  metrics = metric_set(roc_auc, brier_class),
  save_pred = TRUE,
  smooth = FALSE
)

logit_val_best |>
  collect_metrics()

collect_predictions(logit_val_best) %>%
  filter(.type == "calibrated") %>%
  cal_plot_windowed(truth = mimics_myositis, estimate = .pred_Myositis, event_level = "second", step_size = 0.05) +
  ggtitle("Logistic calibration via GAM")

collect_predictions(logit_val_best) |>
  ggplot(aes(.pred_Myositis)) +
  geom_histogram(col = "white", bins = 40) +
  facet_wrap(~ mimics_myositis, ncol = 1) +
  geom_rug(col = "blue", alpha = 1 / 2) + 
  labs(x = "Probability Estimate of myositis")

final_model_fit <- final_model_config |>
  # step_rm(all_of((final_model_coefs |> filter(estimate < 0.01))$term)) |>
  last_fit(data_split, metrics = m_set)

final_model_fit |>
  collect_metrics()
