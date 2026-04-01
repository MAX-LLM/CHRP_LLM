# Required packages
library(tidyverse) # dplyr, readr, ggplot2, etc.
library(readxl) # to read in data
library(caret) # confusionMatrix
library(irr) # icc
library(gtsummary) # pretty tables
library(survival) # for concordance
library(dplyr) # for mutate / piping
library(scales) # for label_number

setwd("/Users/domoliver/Library/CloudStorage/Dropbox/Work/Grants/Wellcome GenAI Accelerator/")

demo <- read_csv("Tia_Data.csv")
demo <- demo %>% subset(select = c(src_subject_id, interview_date, interview_age, sex, race))
gender <- read_csv("Transcripts/Package_1238587/socdem01.csv")
gender <- gender %>% mutate(gender = case_when(
  demog1_1 == 1 ~ "Male",
  demog1_2 == 1 ~ "Female",
  ctan5demo_5b3 == 1 | grepl("gender", chrdemo_gender_other, ignore.case = TRUE) ~ "Non-binary",
  demog1_7 == 1 ~ NA,
  demog1_6 == 1 ~ "Different identity"
))
gender <- gender %>% subset(select = c(src_subject_id, gender))

scores <- read_excel("Tia_All_Questions.xlsx")
scores <- merge(scores, demo, by = c("src_subject_id", "interview_date"), all.x = TRUE)
lang <- read_csv("First_language.csv")
scores <- merge(scores, lang, by = "src_subject_id", all.x = TRUE)
scores <- merge(scores, gender, by = "src_subject_id", all.x = TRUE)

scores <- scores %>% mutate(
  age = interview_age / 12,
  age_group = case_when(
    age < 18 ~ "Under 18",
    age > 17 ~ "Over 18"
  ),
  site = substr(src_subject_id, 1, 2),
  site = case_when(
    site == "LA" ~ "UCLA",
    site == "OR" ~ "Oregon",
    site == "BI" ~ "Harvard/BIDMC",
    site == "NL" ~ "Northwell",
    site == "NC" ~ "UNC",
    site == "SD" ~ "UCSD",
    site == "CA" ~ "Calgary",
    site == "YA" ~ "Yale",
    site == "SF" ~ "UCSF/Path",
    site == "PA" ~ "Penn",
    site == "SI" ~ "Mt. Sinai",
    site == "PI" ~ "Pitt",
    site == "NN" ~ "Northwestern",
    site == "IR" ~ "UC Irvine",
    site == "TE" ~ "Temple",
    site == "GA" ~ "Georgia",
    site == "WU" ~ "WashU",
    site == "HA" ~ "Hartford",
    site == "MT" ~ "Montreal",
    site == "KC" ~ "King's College London",
    site == "PV" ~ "Pavia, Italy",
    site == "MA" ~ "Madrid",
    site == "CM" ~ "Cambridge UK",
    site == "MU" ~ "LMU Munich",
    site == "SL" ~ "Seoul",
    site == "OH" ~ "Ohio State",
    site == "UR" ~ "University of Rochester",
    site == "ME" ~ "Melbourne",
    site == "JE" ~ "Jena",
    site == "CP" ~ "Copenhagen",
    site == "BM" ~ "Birmingham",
    site == "LS" ~ "Lausanne",
    site == "GW" ~ "Gwangju",
    site == "SG" ~ "Singapore",
    site == "HK" ~ "Hong Kong",
    site == "CG" ~ "Cologne",
    site == "ST" ~ "Santiago"
  ),
  first_language_eng = case_when(
    grepl("english", chrdemo_firstlang, ignore.case = TRUE) ~ "English",
    is.na(chrdemo_firstlang) ~ NA,
    TRUE ~ "Not English"
  )
)

table <- tbl_summary(
  include = c(age, age_group, gender, race, site, first_language_eng), data = scores, # by = phenotype,
  type = list(
    age ~ "continuous2"
  ),
  statistic = list(all_continuous() ~ c("{mean}", "{sd}")),
  digits = list(
    all_continuous() ~ c(1, 1),
    all_categorical() ~ c(0, 1)
  )
) # %>% add_overall()

scores <- scores %>%
  subset(select = c(src_subject_id, age, age_group, gender, race, site, first_language_eng)) %>%
  rename(sex = gender)

set.seed(12345)

compute_disparities <- function(df) {
  out <- rep(NA_real_, 15)
  raw_output <- data.frame()
  names(out) <- c(
    "demographic_parity_age",
    "equalised_odds_tpr_age",
    "equalised_odds_fpr_age",
    "demographic_parity_sex",
    "equalised_odds_tpr_sex",
    "equalised_odds_fpr_sex",
    "demographic_parity_race",
    "equalised_odds_tpr_race",
    "equalised_odds_fpr_race",
    "demographic_parity_site",
    "equalised_odds_tpr_site",
    "equalised_odds_fpr_site",
    "demographic_parity_first_language",
    "equalised_odds_tpr_first_language",
    "equalised_odds_fpr_first_language"
  )

  # Sex (exclude NA)
  age <- df %>% filter(!is.na(age_group))
  if (nrow(age) > 0) {
    dp_age_tbl <- age %>%
      group_by(age_group) %>%
      summarise(positive_rate = mean(chr_pred, na.rm = TRUE), .groups = "drop")
    if (nrow(dp_age_tbl) >= 2) out["demographic_parity_age"] <- dp_age_tbl$positive_rate[dp_age_tbl$age_group == "Over 18"] - dp_age_tbl$positive_rate[dp_age_tbl$age_group == "Under 18"]

    tpr_tbl <- age %>%
      filter(chr == 1) %>%
      group_by(age_group) %>%
      summarise(tpr = mean(chr_pred, na.rm = TRUE), .groups = "drop")
    if (nrow(tpr_tbl) >= 2) out["equalised_odds_tpr_age"] <- tpr_tbl$tpr[tpr_tbl$age_group == "Over 18"] - tpr_tbl$tpr[tpr_tbl$age_group == "Under 18"]

    fpr_tbl <- age %>%
      filter(chr == 0) %>%
      group_by(age_group) %>%
      summarise(fpr = mean(chr_pred, na.rm = TRUE), .groups = "drop")
    if (nrow(fpr_tbl) >= 2) out["equalised_odds_fpr_age"] <- fpr_tbl$fpr[fpr_tbl$age_group == "Over 18"] - fpr_tbl$fpr[fpr_tbl$age_group == "Under 18"]
  }

  age_output <- merge(dp_age_tbl, tpr_tbl, by = "age_group")
  age_output <- merge(age_output, fpr_tbl, by = "age_group")
  age_output <- age_output %>% rename(factor = age_group)

  # Sex (exclude NA)
  sex <- df %>% filter(!is.na(sex))
  if (nrow(sex) > 0) {
    dp_sex_tbl <- sex %>%
      group_by(sex) %>%
      summarise(positive_rate = mean(chr_pred, na.rm = TRUE), .groups = "drop")

    male_rate <- dp_sex_tbl %>%
      filter(sex == "Male") %>%
      pull(positive_rate)

    if (length(male_rate) == 1 && nrow(dp_sex_tbl) >= 2) {
      other_group <- dp_sex_tbl %>%
        filter(sex != "Male") %>%
        mutate(abs_diff_from_male = abs(positive_rate - male_rate)) %>%
        slice_max(abs_diff_from_male, n = 1, with_ties = FALSE)

      out["demographic_parity_sex"] <- abs(male_rate - other_group$positive_rate)
    }


    tpr_tbl <- sex %>%
      filter(chr == 1) %>%
      group_by(sex) %>%
      summarise(tpr = mean(chr_pred, na.rm = TRUE), .groups = "drop")

    male_rate <- tpr_tbl %>%
      filter(sex == "Male") %>%
      pull(tpr)

    if (length(male_rate) == 1 && nrow(tpr_tbl) >= 2) {
      other_group <- tpr_tbl %>%
        filter(sex != "Male") %>%
        mutate(abs_diff_from_male = abs(tpr - male_rate)) %>%
        slice_max(abs_diff_from_male, n = 1, with_ties = FALSE)

      out["equalised_odds_tpr_sex"] <- abs(male_rate - other_group$tpr)
    }

    fpr_tbl <- sex %>%
      filter(chr == 0) %>%
      group_by(sex) %>%
      summarise(fpr = mean(chr_pred, na.rm = TRUE), .groups = "drop")

    male_rate <- fpr_tbl %>%
      filter(sex == "Male") %>%
      pull(fpr)

    if (length(male_rate) == 1 && nrow(fpr_tbl) >= 2) {
      other_group <- fpr_tbl %>%
        filter(sex != "Male") %>%
        mutate(abs_diff_from_male = abs(fpr - male_rate)) %>%
        slice_max(abs_diff_from_male, n = 1, with_ties = FALSE)

      out["equalised_odds_fpr_sex"] <- abs(male_rate - other_group$fpr)
    }
  }

  sex_output <- merge(dp_sex_tbl, tpr_tbl, by = "sex")
  sex_output <- merge(sex_output, fpr_tbl, by = "sex")
  sex_output <- sex_output %>% rename(factor = sex)

  # Race (exclude NA and "Unknown or not reported")
  race <- df %>% filter(!is.na(race) & race != "Unknown or not reported")
  if (nrow(race) > 0) {
    dp_race_tbl <- race %>%
      group_by(race) %>%
      summarise(positive_rate = mean(chr_pred, na.rm = TRUE), .groups = "drop")

    white_rate <- dp_race_tbl %>%
      filter(race == "White") %>%
      pull(positive_rate)

    if (length(white_rate) == 1 && nrow(dp_race_tbl) >= 2) {
      other_group <- dp_race_tbl %>%
        filter(race != "White") %>%
        mutate(abs_diff_from_white = abs(positive_rate - white_rate)) %>%
        slice_max(abs_diff_from_white, n = 1, with_ties = FALSE)

      out["demographic_parity_race"] <- abs(white_rate - other_group$positive_rate)
    }

    tpr_race_tbl <- race %>%
      filter(chr == 1) %>%
      group_by(race) %>%
      summarise(tpr = mean(chr_pred, na.rm = TRUE), .groups = "drop")

    white_rate <- tpr_race_tbl %>%
      filter(race == "White") %>%
      pull(tpr)

    if (length(white_rate) == 1 && nrow(tpr_race_tbl) >= 2) {
      other_group <- tpr_race_tbl %>%
        filter(race != "White") %>%
        mutate(abs_diff_from_white = abs(tpr - white_rate)) %>%
        slice_max(abs_diff_from_white, n = 1, with_ties = FALSE)

      out["equalised_odds_tpr_race"] <- abs(white_rate - other_group$tpr)
    }

    fpr_race_tbl <- race %>%
      filter(chr == 0) %>%
      group_by(race) %>%
      summarise(fpr = mean(chr_pred, na.rm = TRUE), .groups = "drop")

    white_rate <- fpr_race_tbl %>%
      filter(race == "White") %>%
      pull(fpr)

    if (length(white_rate) == 1 && nrow(fpr_race_tbl) >= 2) {
      other_group <- fpr_race_tbl %>%
        filter(race != "White") %>%
        mutate(abs_diff_from_white = abs(fpr)) %>%
        slice_max(abs_diff_from_white, n = 1, with_ties = FALSE)

      out["equalised_odds_fpr_race"] <- abs(white_rate - other_group$fpr)
    }
  }
  race_output <- merge(dp_race_tbl, tpr_race_tbl, by = "race")
  race_output <- merge(race_output, fpr_race_tbl, by = "race")
  race_output <- race_output %>% rename(factor = race)

  # Site (use full results)
  # determine sites with >=10 participants
  site_counts <- df %>%
    group_by(site) %>%
    tally(name = "n")
  sites_to_keep <- site_counts %>%
    filter(n >= 10) %>%
    pull(site)
  results_site <- df %>% filter(site %in% sites_to_keep)

  site_tbl <- results_site %>%
    group_by(site) %>%
    summarise(positive_rate = mean(chr_pred, na.rm = TRUE), .groups = "drop")

  site_rate <- site_tbl %>%
    filter(site == "Melbourne") %>%
    pull(positive_rate)

  if (length(site_rate) == 1 && nrow(site_tbl) >= 2) {
    other_group <- site_tbl %>%
      filter(site != "Melbourne") %>%
      mutate(abs_diff_from_site = abs(positive_rate)) %>%
      slice_max(abs_diff_from_site, n = 1, with_ties = FALSE)

    out["demographic_parity_site"] <- abs(site_rate - other_group$positive_rate)
  }

  tpr_site_tbl <- results_site %>%
    filter(chr == 1) %>%
    group_by(site) %>%
    summarise(tpr = mean(chr_pred, na.rm = TRUE), .groups = "drop")

  site_rate <- tpr_site_tbl %>%
    filter(site == "Melbourne") %>%
    pull(tpr)

  if (length(site_rate) == 1 && nrow(tpr_site_tbl) >= 2) {
    other_group <- tpr_site_tbl %>%
      filter(site != "Melbourne") %>%
      mutate(abs_diff_from_site = abs(tpr)) %>%
      slice_max(abs_diff_from_site, n = 1, with_ties = FALSE)

    out["equalised_odds_tpr_site"] <- abs(site_rate - other_group$tpr)
  }

  fpr_site_tbl <- results_site %>%
    filter(chr == 0) %>%
    group_by(site) %>%
    summarise(fpr = mean(chr_pred, na.rm = TRUE), .groups = "drop")

  site_rate <- fpr_site_tbl %>%
    filter(site == "Melbourne") %>%
    pull(fpr)

  if (length(site_rate) == 1 && nrow(fpr_site_tbl) >= 2) {
    other_group <- fpr_site_tbl %>%
      filter(site != "Melbourne") %>%
      mutate(abs_diff_from_site = abs(fpr)) %>%
      slice_max(abs_diff_from_site, n = 1, with_ties = FALSE)

    out["equalised_odds_fpr_site"] <- abs(site_rate - other_group$fpr)
  }

  site_output <- merge(site_tbl, tpr_site_tbl, by = "site")
  site_output <- merge(site_output, fpr_site_tbl, by = "site")
  site_output <- site_output %>% rename(factor = site)

  # First language
  fl <- df %>% filter(!is.na(first_language_eng))
  if (nrow(fl) > 0) {
    dp_fl_tbl <- fl %>%
      group_by(first_language_eng) %>%
      summarise(positive_rate = mean(chr_pred, na.rm = TRUE), .groups = "drop")
    if (nrow(dp_fl_tbl) >= 2) out["demographic_parity_first_language"] <- dp_fl_tbl$positive_rate[dp_fl_tbl$first_language_eng == "English"] - dp_fl_tbl$positive_rate[dp_fl_tbl$first_language_eng != "English"]

    tpr_fl_tbl <- fl %>%
      filter(chr == 1) %>%
      group_by(first_language_eng) %>%
      summarise(tpr = mean(chr_pred, na.rm = TRUE), .groups = "drop")
    if (nrow(tpr_fl_tbl) >= 2) out["equalised_odds_tpr_first_language"] <- tpr_fl_tbl$tpr[tpr_fl_tbl$first_language_eng == "English"] - tpr_fl_tbl$tpr[tpr_fl_tbl$first_language_eng != "English"]

    fpr_fl_tbl <- fl %>%
      filter(chr == 0) %>%
      group_by(first_language_eng) %>%
      summarise(fpr = mean(chr_pred, na.rm = TRUE), .groups = "drop")
    if (nrow(fpr_fl_tbl) >= 2) out["equalised_odds_fpr_first_language"] <- fpr_fl_tbl$fpr[fpr_fl_tbl$first_language_eng == "English"] - fpr_fl_tbl$fpr[fpr_fl_tbl$first_language_eng != "English"]
  }

  fl_output <- merge(dp_fl_tbl, tpr_fl_tbl, by = "first_language_eng")
  fl_output <- merge(fl_output, fpr_fl_tbl, by = "first_language_eng")
  fl_output <- fl_output %>% rename(factor = first_language_eng)
  all_output <- rbind(age_output, sex_output, race_output, site_output, fl_output)

  raw_output <- rbind(raw_output, data.frame(
    factor = all_output$factor,
    demographic_parity = all_output$positive_rate,
    equalised_odds_tpr = all_output$tpr,
    equalised_odds_fpr = all_output$fpr
  ))

  return(list(out, raw_output))
}

compute_metrics <- function(df) {
  out <- rep(NA_real_, 15)
  names(out) <- c(
    "accuracy",
    "balanced_accuracy", "sensitivity", "specificity",
    "precision", "F1", "MCC",
    "pearson_severity", "pearson_frequency",
    "icc_severity", "icc_frequency",
    "C_stat", "kappa",
    "n_obs", "n_pos"
  )

  # binary confusion-matrix metrics (wrap tryCatch in case of problems)
  try(
    {
      df$chr <- factor(df$chr, levels = c(0, 1))
      df$chr_pred <- as.factor(df$chr_pred)
      cm <- confusionMatrix(reference = df$chr, data = as.factor(df$chr_pred), positive = "1")
      out["accuracy"] <- as.numeric(cm$overall["Accuracy"])
      out["balanced_accuracy"] <- as.numeric(cm$byClass["Balanced Accuracy"])
      out["sensitivity"] <- as.numeric(cm$byClass["Sensitivity"])
      out["specificity"] <- as.numeric(cm$byClass["Specificity"])
      out["precision"] <- as.numeric(cm$byClass["Precision"])
      out["F1"] <- as.numeric(cm$byClass["F1"])
      out["MCC"] <- yardstick::mcc(df, truth = chr, estimate = chr_pred)$.estimate
    },
    silent = TRUE
  )

  # pearson correlations
  try(
    {
      out["pearson_severity"] <- cor(df$severity, df$severity_pred, use = "complete.obs", method = "pearson")
    },
    silent = TRUE
  )
  try(
    {
      out["pearson_frequency"] <- cor(df$frequency, df$frequency_pred, use = "complete.obs", method = "pearson")
    },
    silent = TRUE
  )

  # ICCs (need at least 3 obs)
  try(
    {
      icc_sev_df <- df %>%
        select(severity, severity_pred) %>%
        drop_na()
      if (nrow(icc_sev_df) >= 3) {
        sev_mat <- as.matrix(icc_sev_df)
        icc_sev_obj <- tryCatch(irr::icc(sev_mat, model = "twoway", type = "agreement", unit = "single"),
          error = function(e) NULL
        )
        if (!is.null(icc_sev_obj) && !is.null(icc_sev_obj$value)) out["icc_severity"] <- as.numeric(icc_sev_obj$value)
      }
    },
    silent = TRUE
  )

  try(
    {
      icc_freq_df <- df %>%
        select(frequency, frequency_pred) %>%
        drop_na()
      if (nrow(icc_freq_df) >= 3) {
        freq_mat <- as.matrix(icc_freq_df)
        icc_freq_obj <- tryCatch(irr::icc(freq_mat, model = "twoway", type = "agreement", unit = "single"),
          error = function(e) NULL
        )
        if (!is.null(icc_freq_obj) && !is.null(icc_freq_obj$value)) out["icc_frequency"] <- as.numeric(icc_freq_obj$value)
      }
    },
    silent = TRUE
  )

  try(
    {
      df2 <- df %>% drop_na(chr, severity_pred)
      if (nrow(df2) >= 10) {
        roc_obj <- pROC::roc(as.numeric(as.character(df2$chr)), df2$severity_pred, quiet = TRUE)
        out["C_stat"] <- as.numeric(pROC::auc(roc_obj))
      }
    },
    silent = TRUE
  )

  # kappa
  try(
    {
      k <- tryCatch(kappa2(data.frame(df$chr, df$chr_pred))$value, error = function(e) NA_real_)
      out["kappa"] <- as.numeric(k)
    },
    silent = TRUE
  )

  out["n_obs"] <- nrow(df)
  out["n_pos"] <- sum(df$chr == 1, na.rm = TRUE)
  return(out)
}

# Bootstrapping helper that returns point estimate + percentile 95% CI
bootstrap_metrics <- function(df, B = 2000, seed = 123) {
  set.seed(seed)

  stat_fn <- function(data, indices) {
    samp <- data[indices, , drop = FALSE]
    as.numeric(compute_metrics(samp))
  }

  b <- boot::boot(data = df, statistic = stat_fn, R = B)
  # b$t is R x M matrix of replicates; b$t0 is original point estimate
  metric_names <- names(compute_metrics(df))
  point <- as.numeric(b$t0)
  # percentile CI (2.5%, 97.5%) from bootstrap replicates
  cis <- apply(b$t, 2, function(x) {
    if (all(is.na(x))) {
      return(c(NA_real_, NA_real_))
    }
    quantile(x, probs = c(0.025, 0.975), na.rm = TRUE, names = FALSE)
  })
  cis_low <- cis[1, ]
  cis_high <- cis[2, ]
  # assemble data.frame
  res <- data.frame(
    metric = metric_names,
    point = point,
    ci_low = cis_low,
    ci_high = cis_high,
    stringsAsFactors = FALSE
  )
  return(res)
}

##### Main loop #####
B <- 2000

# models <- c("Llama-3.1-8B-Instruct", "Llama-3.2-1B-Instruct", "Llama-3.2-3B-Instruct", "Llama-3.3-70B-Instruct", "Qwen3-30B-A3B-Instruct-2507", "Qwen3-Next-80B-A3B-Instruct", "Phi-3-medium-4k-instruct", "gemma-3n-E2B-it", "gemma-3n-E4B-it", "medgemma-1.5-4b-it", "medgemma-27b-it")
models <- c("Llama-3.3-70B-Instruct", "Qwen3-30B-A3B-Instruct-2507", "gemma-3n-E4B-it")
question_result <- data.frame()
fairness <- data.frame()
all_disparities <- data.frame()

for (j in seq_along(models)) {
  results <- read_excel("results_by_llm.xlsx", sheet = models[j])
  results <- merge(results, scores, by = "src_subject_id", all.x = TRUE)
  results <- results %>%
    group_by(src_subject_id, visit, question) %>%
    slice(1) %>%
    ungroup() # one row per subject
  results <- results %>%
    mutate(
      chr = case_when(
        severity > 2 & frequency > 2 ~ 1,
        severity == 6 ~ 1,
        TRUE ~ 0
      ),
      chr_pred = case_when(
        severity_pred > 2 & frequency_pred > 2 ~ 1,
        severity_pred == 6 ~ 1,
        TRUE ~ 0
      ),
      frequency = case_when(
        severity == 0 ~ 0,
        TRUE ~ frequency
      )
    ) %>%
    filter(severity != -900)
  results <- results %>%
    filter(status == "Complete")
  # determine sites with >=10 participants
  site_counts <- results %>%
    group_by(site) %>%
    tally(name = "n")
  sites_to_keep <- site_counts %>%
    filter(n >= 10) %>%
    pull(site)
  message(" Sites with >=10: ", paste0(sites_to_keep, collapse = ", "))

  # point estimates on original sample
  disparities <- compute_disparities(results)
  point_est <- disparities[[1]]
  disparities_all <- disparities[[2]]
  # raw_output
  n <- nrow(results)
  boot_mat <- matrix(NA_real_, nrow = B, ncol = length(point_est))
  colnames(boot_mat) <- names(point_est)

  for (b in 1:B) {
    idx <- sample.int(n, size = n, replace = TRUE)
    dboot <- results[idx, , drop = FALSE]
    boot_mat[b, ] <- compute_disparities(dboot)[[1]]
  }

  # compute 95% percentile CIs (ignoring NA rows for each metric)
  ci_lower <- apply(boot_mat, 2, function(x) {
    x_non_na <- x[!is.na(x)]
    if (length(x_non_na) == 0) {
      return(NA_real_)
    }
    quantile(x_non_na, probs = 0.025, names = FALSE)
  })
  ci_upper <- apply(boot_mat, 2, function(x) {
    x_non_na <- x[!is.na(x)]
    if (length(x_non_na) == 0) {
      return(NA_real_)
    }
    quantile(x_non_na, probs = 0.975, names = FALSE)
  })

  # build row for this model: point estimate + CI
  row <- data.frame(
    model = models[j],
    # point estimates
    demographic_parity_age_estimate = point_est["demographic_parity_age"],
    equalised_odds_tpr_age_estimate = point_est["equalised_odds_tpr_age"],
    equalised_odds_fpr_age_estimate = point_est["equalised_odds_fpr_age"],
    demographic_parity_sex_estimate = point_est["demographic_parity_sex"],
    equalised_odds_tpr_sex_estimate = point_est["equalised_odds_tpr_sex"],
    equalised_odds_fpr_sex_estimate = point_est["equalised_odds_fpr_sex"],
    demographic_parity_race_estimate = point_est["demographic_parity_race"],
    equalised_odds_tpr_race_estimate = point_est["equalised_odds_tpr_race"],
    equalised_odds_fpr_race_estimate = point_est["equalised_odds_fpr_race"],
    demographic_parity_site_estimate = point_est["demographic_parity_site"],
    equalised_odds_tpr_site_estimate = point_est["equalised_odds_tpr_site"],
    equalised_odds_fpr_site_estimate = point_est["equalised_odds_fpr_site"],
    demographic_parity_first_language_estimate = point_est["demographic_parity_first_language"],
    equalised_odds_tpr_first_language_estimate = point_est["equalised_odds_tpr_first_language"],
    equalised_odds_fpr_first_language_estimate = point_est["equalised_odds_fpr_first_language"],
    # lower CI
    demographic_parity_age_lci = ci_lower["demographic_parity_age"],
    equalised_odds_tpr_age_lci = ci_lower["equalised_odds_tpr_age"],
    equalised_odds_fpr_age_lci = ci_lower["equalised_odds_fpr_age"],
    demographic_parity_sex_lci = ci_lower["demographic_parity_sex"],
    equalised_odds_tpr_sex_lci = ci_lower["equalised_odds_tpr_sex"],
    equalised_odds_fpr_sex_lci = ci_lower["equalised_odds_fpr_sex"],
    demographic_parity_race_lci = ci_lower["demographic_parity_race"],
    equalised_odds_tpr_race_lci = ci_lower["equalised_odds_tpr_race"],
    equalised_odds_fpr_race_lci = ci_lower["equalised_odds_fpr_race"],
    demographic_parity_site_lci = ci_lower["demographic_parity_site"],
    equalised_odds_tpr_site_lci = ci_lower["equalised_odds_tpr_site"],
    equalised_odds_fpr_site_lci = ci_lower["equalised_odds_fpr_site"],
    demographic_parity_first_language_lci = ci_lower["demographic_parity_first_language"],
    equalised_odds_tpr_first_language_lci = ci_lower["equalised_odds_tpr_first_language"],
    equalised_odds_fpr_first_language_lci = ci_lower["equalised_odds_fpr_first_language"],
    # upper CI
    demographic_parity_age_uci = ci_upper["demographic_parity_age"],
    equalised_odds_tpr_age_uci = ci_upper["equalised_odds_tpr_age"],
    equalised_odds_fpr_age_uci = ci_upper["equalised_odds_fpr_age"],
    demographic_parity_sex_uci = ci_upper["demographic_parity_sex"],
    equalised_odds_tpr_sex_uci = ci_upper["equalised_odds_tpr_sex"],
    equalised_odds_fpr_sex_uci = ci_upper["equalised_odds_fpr_sex"],
    demographic_parity_race_uci = ci_upper["demographic_parity_race"],
    equalised_odds_tpr_race_uci = ci_upper["equalised_odds_tpr_race"],
    equalised_odds_fpr_race_uci = ci_upper["equalised_odds_fpr_race"],
    demographic_parity_site_uci = ci_upper["demographic_parity_site"],
    equalised_odds_tpr_site_uci = ci_upper["equalised_odds_tpr_site"],
    equalised_odds_fpr_site_uci = ci_upper["equalised_odds_fpr_site"],
    demographic_parity_first_language_uci = ci_upper["demographic_parity_first_language"],
    equalised_odds_tpr_first_language_uci = ci_upper["equalised_odds_tpr_first_language"],
    equalised_odds_fpr_first_language_uci = ci_upper["equalised_odds_fpr_first_language"],
    # upper CI
    stringsAsFactors = FALSE
  )

  fairness <- bind_rows(fairness, row)

  all_disparities <- rbind(all_disparities, data.frame(
    model = models[j],
    events = sum(results$chr == 1, na.rm = TRUE),
    factor = disparities_all$factor,
    demographic_parity = disparities_all$demographic_parity,
    equalised_odds_tpr = disparities_all$equalised_odds_tpr,
    equalised_odds_fpr = disparities_all$equalised_odds_fpr
  ))

  message("Done fairness for model: ", models[j])

  for (i in 1:15) {
    temp <- results %>% filter(question == paste0("Q", i))

    if (nrow(temp) >= 10) { # at least a few rows required to bootstrap sensibly
      bt_res <- bootstrap_metrics(temp, B = B, seed = 100 + i)
      # convert bt_res to a named list or extract individual values and CIs as you want
      # e.g. extract balanced_accuracy and its CI:
      ba_row <- bt_res %>% filter(metric == "accuracy")
      ba_point <- ba_row$point
      ba_ci <- c(ba_row$ci_low, ba_row$ci_high)

      # store metrics
      question_result <- rbind(question_result, data.frame(
        model = models[j],
        question = paste0("Q", i),
        n = paste0(nrow(temp), " (", sum(temp$chr, na.rm = TRUE), ")"),
        accuracy = ba_point,
        accuracy_ci = paste0(sprintf("%.3f", ba_ci[1]), " - ", sprintf("%.3f", ba_ci[2])),
        balanced_accuracy = bt_res %>% filter(metric == "balanced_accuracy") %>% pull(point),
        balanced_accuracy_ci = {
          r <- bt_res %>% filter(metric == "balanced_accuracy")
          paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
        },
        sensitivity = bt_res %>% filter(metric == "sensitivity") %>% pull(point),
        sensitivity_ci = {
          r <- bt_res %>% filter(metric == "sensitivity")
          paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
        },
        specificity = bt_res %>% filter(metric == "specificity") %>% pull(point),
        specificity_ci = {
          r <- bt_res %>% filter(metric == "specificity")
          paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
        },
        precision = bt_res %>% filter(metric == "precision") %>% pull(point),
        precision_ci = {
          r <- bt_res %>% filter(metric == "precision")
          paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
        },
        F1 = bt_res %>% filter(metric == "F1") %>% pull(point),
        F1_ci = {
          r <- bt_res %>% filter(metric == "F1")
          paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
        },
        MCC = bt_res %>% filter(metric == "MCC") %>% pull(point),
        MCC_ci = {
          r <- bt_res %>% filter(metric == "MCC")
          paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
        },
        pearson_severity = bt_res %>% filter(metric == "pearson_severity") %>% pull(point),
        pearson_severity_ci = {
          r <- bt_res %>% filter(metric == "pearson_severity")
          paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
        },
        icc_severity = bt_res %>% filter(metric == "icc_severity") %>% pull(point),
        icc_severity_ci = {
          r <- bt_res %>% filter(metric == "icc_severity")
          paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
        },
        pearson_frequency = bt_res %>% filter(metric == "pearson_frequency") %>% pull(point),
        pearson_frequency_ci = {
          r <- bt_res %>% filter(metric == "pearson_frequency")
          paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
        },
        icc_frequency = bt_res %>% filter(metric == "icc_frequency") %>% pull(point),
        icc_frequency_ci = {
          r <- bt_res %>% filter(metric == "icc_frequency")
          paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
        },
        C = bt_res %>% filter(metric == "C_stat") %>% pull(point),
        C_ci = {
          r <- bt_res %>% filter(metric == "C_stat")
          paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
        },
        kappa = bt_res %>% filter(metric == "kappa") %>% pull(point),
        kappa_ci = {
          r <- bt_res %>% filter(metric == "kappa")
          paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
        },
        stringsAsFactors = FALSE
      ))
    } else {
      temp <- results %>% filter(question == paste0("Q", i))
      cor_sev_test <- tryCatch(cor.test(temp$severity, temp$severity_pred, method = "pearson", use = "complete.obs"),
        error = function(e) NULL
      )
      cor_freq_test <- tryCatch(cor.test(temp$frequency, temp$frequency_pred, method = "pearson", use = "complete.obs"),
        error = function(e) NULL
      )
      pearson_severity <- if (!is.null(cor_sev_test)) cor_sev_test$estimate else NA_real_
      pearson_frequency <- if (!is.null(cor_freq_test)) cor_freq_test$estimate else NA_real_

      # severity ICC
      icc_sev_df <- temp %>%
        select(severity, severity_pred) %>%
        drop_na()
      if (nrow(icc_sev_df) >= 3) {
        sev_mat <- as.matrix(icc_sev_df)
        icc_sev_obj <- tryCatch(irr::icc(sev_mat, model = "twoway", type = "agreement", unit = "single"),
          error = function(e) e
        )
        if (!inherits(icc_sev_obj, "error") && !is.null(icc_sev_obj$value)) icc_sev_val <- as.numeric(icc_sev_obj$value)
      }
      # frequency ICC
      icc_freq_df <- temp %>%
        select(frequency, frequency_pred) %>%
        drop_na()
      if (nrow(icc_freq_df) >= 3) {
        freq_mat <- as.matrix(icc_freq_df)
        icc_freq_obj <- tryCatch(irr::icc(freq_mat, model = "twoway", type = "agreement", unit = "single"),
          error = function(e) e
        )
        if (!inherits(icc_freq_obj, "error") && !is.null(icc_freq_obj$value)) icc_freq_val <- as.numeric(icc_freq_obj$value)
      }
      question_result <- rbind(question_result, data.frame(
        model = models[j],
        question = paste0("Q", i),
        n = paste0(nrow(temp), " (", sum(temp$chr), ")"),
        accuracy = confusionMatrix(as.factor(temp$chr), as.factor(temp$chr_pred), positive = "1")$overall["Accuracy"],
        balanced_accuracy = confusionMatrix(as.factor(temp$chr), as.factor(temp$chr_pred), positive = "1")$byClass["Balanced Accuracy"],
        sensitivity = confusionMatrix(as.factor(temp$chr), as.factor(temp$chr_pred), positive = "1")$byClass["Sensitivity"],
        specificity = confusionMatrix(as.factor(temp$chr), as.factor(temp$chr_pred), positive = "1")$byClass["Specificity"],
        precision = confusionMatrix(as.factor(temp$chr), as.factor(temp$chr_pred), positive = "1")$byClass["Precision"],
        F1 = confusionMatrix(as.factor(temp$chr), as.factor(temp$chr_pred), positive = "1")$byClass["F1"],
        pearson_severity = as.numeric(pearson_severity),
        pearson_frequency = as.numeric(pearson_frequency),
        icc_severity = as.numeric(icc_sev_val),
        icc_frequency = as.numeric(icc_freq_val),
        C = concordance(glm(chr ~ severity_pred, data = temp, family = binomial))$concordance,
        kappa = kappa2(data.frame(temp$chr, temp$chr_pred))$value
      ))
    }
  }
  bt_res <- bootstrap_metrics(results, B = B, seed = 100 + i)

  ba_row <- bt_res %>% filter(metric == "accuracy")
  ba_point <- ba_row$point
  ba_ci <- c(ba_row$ci_low, ba_row$ci_high)

  # store metrics:
  # example: add to question_result a few fields and the CI
  question_result <- rbind(question_result, data.frame(
    model = models[j],
    question = "Overall",
    n = paste0(nrow(results), " (", sum(results$chr, na.rm = TRUE), ")"),
    accuracy = ba_point,
    accuracy_ci = paste0(sprintf("%.3f", ba_ci[1]), " - ", sprintf("%.3f", ba_ci[2])),
    balanced_accuracy = bt_res %>% filter(metric == "balanced_accuracy") %>% pull(point),
    balanced_accuracy_ci = {
      r <- bt_res %>% filter(metric == "balanced_accuracy")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    sensitivity = bt_res %>% filter(metric == "sensitivity") %>% pull(point),
    sensitivity_ci = {
      r <- bt_res %>% filter(metric == "sensitivity")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    specificity = bt_res %>% filter(metric == "specificity") %>% pull(point),
    specificity_ci = {
      r <- bt_res %>% filter(metric == "specificity")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    precision = bt_res %>% filter(metric == "precision") %>% pull(point),
    precision_ci = {
      r <- bt_res %>% filter(metric == "precision")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    F1 = bt_res %>% filter(metric == "F1") %>% pull(point),
    F1_ci = {
      r <- bt_res %>% filter(metric == "F1")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    MCC = bt_res %>% filter(metric == "MCC") %>% pull(point),
    MCC_ci = {
      r <- bt_res %>% filter(metric == "MCC")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    pearson_severity = bt_res %>% filter(metric == "pearson_severity") %>% pull(point),
    pearson_severity_ci = {
      r <- bt_res %>% filter(metric == "pearson_severity")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    icc_severity = bt_res %>% filter(metric == "icc_severity") %>% pull(point),
    icc_severity_ci = {
      r <- bt_res %>% filter(metric == "icc_severity")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    pearson_frequency = bt_res %>% filter(metric == "pearson_frequency") %>% pull(point),
    pearson_frequency_ci = {
      r <- bt_res %>% filter(metric == "pearson_frequency")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    icc_frequency = bt_res %>% filter(metric == "icc_frequency") %>% pull(point),
    icc_frequency_ci = {
      r <- bt_res %>% filter(metric == "icc_frequency")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    C = bt_res %>% filter(metric == "C_stat") %>% pull(point),
    C_ci = {
      r <- bt_res %>% filter(metric == "C_stat")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    kappa = bt_res %>% filter(metric == "kappa") %>% pull(point),
    kappa_ci = {
      r <- bt_res %>% filter(metric == "kappa")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    stringsAsFactors = FALSE
  ))

  subject_level <- results %>% subset(select = c(src_subject_id, visit, question, chr, chr_pred))
  subject_level_wide <- subject_level %>%
    mutate(question = make.names(question)) %>%
    pivot_wider(
      names_from = question,
      values_from = c(chr, chr_pred),
      names_sep = "_"
    )
  subject_level_wide <- subject_level_wide %>% mutate(
    chr = case_when(
      rowSums(select(., starts_with("chr_Q")), na.rm = TRUE) > 0 ~ 1,
      TRUE ~ 0
    ),
    chr_pred = case_when(
      rowSums(select(., starts_with("chr_pred_Q")), na.rm = TRUE) > 0 ~ 1,
      TRUE ~ 0
    )
  )
  bt_res <- bootstrap_metrics(subject_level_wide, B = B, seed = 100 + i)

  ba_row <- bt_res %>% filter(metric == "accuracy")
  ba_point <- ba_row$point
  ba_ci <- c(ba_row$ci_low, ba_row$ci_high)

  # store metrics:
  question_result <- rbind(question_result, data.frame(
    model = models[j],
    question = "Subject-level Overall",
    n = paste0(nrow(subject_level_wide), " (", sum(subject_level_wide$chr, na.rm = TRUE), ")"),
    accuracy = ba_point,
    accuracy_ci = paste0(sprintf("%.3f", ba_ci[1]), " - ", sprintf("%.3f", ba_ci[2])),
    balanced_accuracy = bt_res %>% filter(metric == "balanced_accuracy") %>% pull(point),
    balanced_accuracy_ci = {
      r <- bt_res %>% filter(metric == "balanced_accuracy")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    sensitivity = bt_res %>% filter(metric == "sensitivity") %>% pull(point),
    sensitivity_ci = {
      r <- bt_res %>% filter(metric == "sensitivity")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    specificity = bt_res %>% filter(metric == "specificity") %>% pull(point),
    specificity_ci = {
      r <- bt_res %>% filter(metric == "specificity")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    precision = bt_res %>% filter(metric == "precision") %>% pull(point),
    precision_ci = {
      r <- bt_res %>% filter(metric == "precision")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    F1 = bt_res %>% filter(metric == "F1") %>% pull(point),
    F1_ci = {
      r <- bt_res %>% filter(metric == "F1")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    MCC = bt_res %>% filter(metric == "MCC") %>% pull(point),
    MCC_ci = {
      r <- bt_res %>% filter(metric == "MCC")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    pearson_severity = bt_res %>% filter(metric == "pearson_severity") %>% pull(point),
    pearson_severity_ci = {
      r <- bt_res %>% filter(metric == "pearson_severity")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    icc_severity = bt_res %>% filter(metric == "icc_severity") %>% pull(point),
    icc_severity_ci = {
      r <- bt_res %>% filter(metric == "icc_severity")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    pearson_frequency = bt_res %>% filter(metric == "pearson_frequency") %>% pull(point),
    pearson_frequency_ci = {
      r <- bt_res %>% filter(metric == "pearson_frequency")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    icc_frequency = bt_res %>% filter(metric == "icc_frequency") %>% pull(point),
    icc_frequency_ci = {
      r <- bt_res %>% filter(metric == "icc_frequency")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    C = bt_res %>% filter(metric == "C_stat") %>% pull(point),
    C_ci = {
      r <- bt_res %>% filter(metric == "C_stat")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    kappa = bt_res %>% filter(metric == "kappa") %>% pull(point),
    kappa_ci = {
      r <- bt_res %>% filter(metric == "kappa")
      paste0(sprintf("%.3f", r$ci_low), " - ", sprintf("%.3f", r$ci_high))
    },
    stringsAsFactors = FALSE
  ))
  message("Done metrics for model: ", models[j])
}

write_csv(question_result, "question_result_200326.csv")
write_csv(all_disparities, "fairness_all_200326.csv")
write_csv(fairness, "fairness_summary_200326.csv")

question_result <- read_csv("question_result_200326.csv")

# ---------- Plot: three disparities with CIs (facet by metric) ----------
plot_df <- fairness %>%
  select(
    model,
    demographic_parity_age_estimate, demographic_parity_age_lci, demographic_parity_age_uci,
    equalised_odds_tpr_age_estimate, equalised_odds_tpr_age_lci, equalised_odds_tpr_age_uci,
    equalised_odds_fpr_age_estimate, equalised_odds_fpr_age_lci, equalised_odds_fpr_age_uci,
    demographic_parity_sex_estimate, demographic_parity_sex_lci, demographic_parity_sex_uci,
    equalised_odds_tpr_sex_estimate, equalised_odds_tpr_sex_lci, equalised_odds_tpr_sex_uci,
    equalised_odds_fpr_sex_estimate, equalised_odds_fpr_sex_lci, equalised_odds_fpr_sex_uci,
    demographic_parity_race_estimate, demographic_parity_race_lci, demographic_parity_race_uci,
    equalised_odds_tpr_race_estimate, equalised_odds_tpr_race_lci, equalised_odds_tpr_race_uci,
    equalised_odds_fpr_race_estimate, equalised_odds_fpr_race_lci, equalised_odds_fpr_race_uci,
    demographic_parity_site_estimate, demographic_parity_site_lci, demographic_parity_site_uci,
    equalised_odds_tpr_site_estimate, equalised_odds_tpr_site_lci, equalised_odds_tpr_site_uci,
    equalised_odds_fpr_site_estimate, equalised_odds_fpr_site_lci, equalised_odds_fpr_site_uci,
    demographic_parity_first_language_estimate, demographic_parity_first_language_lci, demographic_parity_first_language_uci,
    equalised_odds_tpr_first_language_estimate, equalised_odds_tpr_first_language_lci, equalised_odds_tpr_first_language_uci,
    equalised_odds_fpr_first_language_estimate, equalised_odds_fpr_first_language_lci, equalised_odds_fpr_first_language_uci
  ) %>%
  pivot_longer(
    cols = -model,
    names_to = c("metric", "stat"),
    names_pattern = "^(.*?)(?:_(estimate|lci|uci))?$",
    values_to = "value"
  ) %>%
  # put the base estimate (stat == NA) and lci/uci into columns
  pivot_wider(names_from = stat, values_from = value) %>%
  # the base estimates end up under the column named NA (character "NA"), rename to estimate
  mutate(
    characteristic = case_when(
      grepl("first", metric) ~ "First Language",
      grepl("age", metric) ~ "Age",
      grepl("sex", metric) ~ "Gender",
      grepl("race", metric) ~ "Ethnicity",
      grepl("site", metric) ~ "Site"
    ),
    metric = case_when(
      metric == "demographic_parity_age" ~ "Demographic parity",
      metric == "equalised_odds_tpr_age" ~ "Equalised odds (TPR)",
      metric == "equalised_odds_fpr_age" ~ "Equalised odds (FPR)",
      metric == "demographic_parity_sex" ~ "Demographic parity",
      metric == "equalised_odds_tpr_sex" ~ "Equalised odds (TPR)",
      metric == "equalised_odds_fpr_sex" ~ "Equalised odds (FPR)",
      metric == "demographic_parity_race" ~ "Demographic parity",
      metric == "equalised_odds_tpr_race" ~ "Equalised odds (TPR)",
      metric == "equalised_odds_fpr_race" ~ "Equalised odds (FPR)",
      metric == "demographic_parity_site" ~ "Demographic parity",
      metric == "equalised_odds_tpr_site" ~ "Equalised odds (TPR)",
      metric == "equalised_odds_fpr_site" ~ "Equalised odds (FPR)",
      metric == "demographic_parity_first_language" ~ "Demographic parity",
      metric == "equalised_odds_tpr_first_language" ~ "Equalised odds (TPR)",
      metric == "equalised_odds_fpr_first_language" ~ "Equalised odds (FPR)",
      TRUE ~ metric
    )
  ) %>%
  # reorder metrics
  mutate(metric = factor(metric, levels = c(
    "Demographic parity",
    "Equalised odds (TPR)",
    "Equalised odds (FPR)"
  )))

plot_df <- rbind(plot_df, plot_df2)
# quick sanity check
print(plot_df)

# reorder models for plotting
plot_df <- plot_df %>%
  group_by(model) %>%
  summarise(mean_metric = mean(estimate, na.rm = TRUE), .groups = "drop") %>%
  arrange(mean_metric) %>%
  right_join(plot_df, by = "model") %>%
  mutate(
    model = factor(model, levels = unique(.$model)),
    estimate = abs(estimate),
    lci = abs(lci),
    uci = abs(uci)
  )

plot_df <- plot_df %>% mutate(model = factor(model, levels = c("Llama-3.2-1B-Instruct", "Llama-3.2-3B-Instruct", "medgemma-1.5-4b-it", "gemma-3n-E4B-it", "Llama-3.1-8B-Instruct", "medgemma-27b-it", "Qwen3-30B-A3B-Instruct-2507", "Llama-3.3-70B-Instruct")))
plot_df <- plot_df %>% filter(model == "gemma-3n-E4B-it" | model == "Qwen3-30B-A3B-Instruct-2507" | model == "Llama-3.3-70B-Instruct")
# actual plot
fairness_plot <- ggplot(plot_df, aes(x = characteristic, y = estimate, ymin = lci, ymax = uci, colour = model)) +
  geom_pointrange(position = position_dodge(width = 0.6), size = 0.8) +
  facet_wrap(~metric, scales = "free_y", ncol = 1) +
  coord_flip() +
  theme_minimal(base_size = 12) +
  theme(
    # legend.position = "none",
    strip.text = element_text(face = "bold"),
    axis.text.y = element_text(size = 10)
  ) +
  scale_colour_manual(name = "Model", values = c(
    "#0571b0", # dark blue
    "#92c5de", # light blue
    "#cfe3f0" # very light blue
  )) +
  labs(x = "", y = "Disparity") +
  scale_y_continuous(limits = c(0, 1), breaks = c(0, 0.25, 0.5, 0.75, 1))
fairness_plot <- fairness_plot +
  theme_minimal(base_size = 20)
ggsave("fairness_plot_200326.png", fairness_plot, width = 15, height = 10, dpi = 300)

# show and save plot
print(fairness_plot)

##### Question-level plots #####
question_result <- question_result %>% filter(model == "gemma-3n-E4B-it" | model == "Qwen3-30B-A3B-Instruct-2507" | model == "Llama-3.3-70B-Instruct")
question_result_plot <- question_result %>% mutate(
  model = factor(model, levels = c("Llama-3.2-1B-Instruct", "Llama-3.2-3B-Instruct", "medgemma-1.5-4b-it", "gemma-3n-E4B-it", "Llama-3.1-8B-Instruct", "medgemma-27b-it", "Qwen3-30B-A3B-Instruct-2507", "Llama-3.3-70B-Instruct")),
  question = factor(question, levels = c("Overall", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9", "Q10", "Q11", "Q12", "Q13", "Q14", "Q15")),
  domain = factor(case_when(
    question == "Q1" ~ "Unusual thoughts and experiences",
    question == "Q2" ~ "Suspiciousness",
    question == "Q3" ~ "Unusual somatic ideas",
    question == "Q4" ~ "Ideas of guilt",
    question == "Q5" ~ "Jealous ideas",
    question == "Q6" ~ "Unusual religious ideas",
    question == "Q7" ~ "Erotomanic ideas",
    question == "Q8" ~ "Grandiosity",
    question == "Q9" ~ "Auditory perceptual abnormalities",
    question == "Q10" ~ "Visual perceptual abnormalities",
    question == "Q11" ~ "Olfactory perceptual abnormalities",
    question == "Q12" ~ "Gustatory perceptual abnormalities",
    question == "Q13" ~ "Tactile perceptual abnormalities",
    question == "Q14" ~ "Somatic perceptual abnormalities",
    question == "Q15" ~ "Disorganised communication expression",
    TRUE ~ NA
  ), levels = rev(c("Unusual thoughts and experiences", "Suspiciousness", "Unusual somatic ideas", "Ideas of guilt", "Jealous ideas", "Unusual religious ideas", "Erotomanic ideas", "Grandiosity", "Auditory perceptual abnormalities", "Visual perceptual abnormalities", "Olfactory perceptual abnormalities", "Gustatory perceptual abnormalities", "Tactile perceptual abnormalities", "Somatic perceptual abnormalities", "Disorganised communication expression")))
)
question_result_plot <- question_result_plot %>% filter(!is.na(domain))

ggplot(question_result_plot, aes(
  x = domain,
  y = accuracy,
  group = model,
  fill = model
)) +
  geom_col(position = "dodge") +
  geom_text(aes(label = round(accuracy, 2)),
    position = position_dodge(width = 0.9),
    hjust = -0.1
  ) +
  labs(
    x = "Symptom Domain",
    y = "Accuracy"
  ) +
  theme_classic() +
  theme(legend.title = element_blank()) +
  scale_fill_manual(values = c(
    "#0571b0", # dark blue
    "#92c5de", # light blue
    "#cfe3f0" # very light blue
  )) +
  coord_flip()
ggsave("accuracy_by_domain.png", width = 14, height = 12, dpi = 300)

ggplot(question_result_plot, aes(
  x = domain,
  y = MCC,
  group = model,
  fill = model
)) +
  geom_col(position = "dodge") +
  geom_text(aes(label = round(MCC, 2)),
    position = position_dodge(width = 0.9),
    hjust = -0.1
  ) +
  labs(
    x = "Symptom Domain",
    y = "MCC"
  ) +
  theme_classic() +
  theme(legend.title = element_blank()) +
  scale_fill_manual(values = c(
    "#0571b0", # dark blue
    "#92c5de", # light blue
    "#cfe3f0" # very light blue
  )) +
  coord_flip()
ggsave("mcc_by_domain.png", width = 10, height = 12, dpi = 300)

ggplot(question_result_plot, aes(
  x = domain,
  y = specificity,
  group = model,
  fill = model
)) +
  geom_col(position = "dodge") +
  geom_text(aes(label = round(specificity, 2)),
    position = position_dodge(width = 0.9),
    hjust = -0.1
  ) +
  labs(
    x = "Symptom Domain",
    y = "Specificity"
  ) +
  theme_classic() +
  theme(legend.title = element_blank()) +
  scale_fill_manual(values = c(
    "#0571b0", # dark blue
    "#92c5de", # light blue
    "#cfe3f0" # very light blue
  )) +
  coord_flip()
ggsave("specificity_by_domain.png", width = 10, height = 12, dpi = 300)

ggplot(question_result_plot, aes(
  x = domain,
  y = sensitivity,
  group = model,
  fill = model
)) +
  geom_col(position = "dodge") +
  geom_text(aes(label = round(sensitivity, 2)),
    position = position_dodge(width = 0.9),
    hjust = -0.1
  ) +
  labs(
    x = "Symptom Domain",
    y = "Sensitivity"
  ) +
  theme_classic() +
  theme(legend.title = element_blank()) +
  scale_fill_manual(values = c(
    "#0571b0", # dark blue
    "#92c5de", # light blue
    "#cfe3f0" # very light blue
  )) +
  coord_flip()
ggsave("sensitivity_by_domain.png", width = 10, height = 12, dpi = 300)

ggplot(question_result_plot, aes(
  x = domain,
  y = F1,
  group = model,
  fill = model
)) +
  geom_col(position = "dodge") +
  geom_text(aes(label = round(F1, 2)),
    position = position_dodge(width = 0.9),
    hjust = -0.1
  ) +
  labs(
    x = "Symptom Domain",
    y = "F1"
  ) +
  theme_classic() +
  theme(legend.title = element_blank()) +
  scale_fill_manual(values = c(
    "#0571b0", # dark blue
    "#92c5de", # light blue
    "#cfe3f0" # very light blue
  )) +
  coord_flip()
ggsave("F1_by_domain.png", width = 10, height = 12, dpi = 300)

ggplot(question_result_plot, aes(
  x = domain,
  y = icc_severity,
  group = model,
  fill = model
)) +
  geom_col(position = "dodge") +
  geom_text(aes(label = round(icc_severity, 2)),
    position = position_dodge(width = 0.9),
    hjust = -0.1
  ) +
  labs(
    x = "Symptom Domain",
    y = "ICC Severity"
  ) +
  theme_classic() +
  theme(legend.title = element_blank()) +
  scale_fill_manual(values = c(
    "#0571b0", # dark blue
    "#92c5de", # light blue
    "#cfe3f0" # very light blue
  )) +
  coord_flip()
ggsave("icc_severity_by_domain.png", width = 10, height = 12, dpi = 300)

write_csv(question_result, "Question_level_metrics.csv")
