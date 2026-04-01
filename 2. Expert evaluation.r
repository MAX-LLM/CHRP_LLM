# Required packages
library(tidyverse) # dplyr, readr, ggplot2, etc.
library(readxl) # to read in data
library(caret) # confusionMatrix
library(irr) # icc
library(gtsummary) # tables
library(survival) # for concordance
library(dplyr) # for mutate / piping
library(scales) # for label_number

setwd("/Users/domoliver/Library/CloudStorage/Dropbox/Work/Grants/Wellcome GenAI Accelerator/")

##### Extract random transcripts for expert evaluation #####
transcripts <- read_excel("results_by_llm.xlsx", sheet = "Llama-3.3-70B-Instruct")
transcripts <- transcripts %>% filter(status == "Complete")
set.seed(123) # for reproducibility

transcripts_extract <- transcripts %>%
  group_by(question, severity, frequency) %>%
  sample_frac(0.10) %>%
  ungroup()
write_csv(transcripts_extract, "transcripts_extract_clean.csv")

##### Check correlations between expert scores and ground truth/LLMs #####
transcripts_extract <- read_csv("transcripts_extract.csv")
cor.test(transcripts_extract$severity_rate, transcripts_extract$severity_pred, method = "pearson", use = "complete.obs")
cor.test(transcripts_extract$severity, transcripts_extract$severity_pred, method = "pearson", use = "complete.obs")
cor.test(transcripts_extract$severity_rate, transcripts_extract$severity, method = "pearson", use = "complete.obs")

cor.test(transcripts_extract$frequency_rate, transcripts_extract$frequency_pred, method = "pearson", use = "complete.obs")
cor.test(transcripts_extract$frequency, transcripts_extract$frequency_pred, method = "pearson", use = "complete.obs")
cor.test(transcripts_extract$frequency_rate, transcripts_extract$frequency, method = "pearson", use = "complete.obs")

#### Severity plot ####
# Compute correlation
r_val <- cor(
  transcripts_extract$severity_rate,
  transcripts_extract$severity,
  method = "pearson",
  use = "complete.obs"
)

# Create plot
ggplot(
  transcripts_extract,
  aes(x = severity, y = severity_rate)
) +
  geom_abline(
    slope = 1,
    intercept = 0,
    linetype = "dashed",
    color = "#1F77B4",
    size = 1
  ) +
  geom_point(size = 3, alpha = 0.8) +
  geom_smooth(
    method = "lm",
    se = FALSE,
    color = "#E66100",
    size = 1.2
  ) +


  # Axis limits to match figure
  scale_x_continuous(limits = c(0, 6), breaks = 0:6) +
  scale_y_continuous(limits = c(0, 6), breaks = 0:6) +
  labs(
    title = paste0("Expert rating from summary reports (r = ", round(r_val, 2), ")"),
    x = "True frequency",
    y = "Predicted frequency"
  ) +
  theme_minimal(base_size = 18) +
  theme(
    plot.title = element_text(size = 22, hjust = 0.5),
    axis.title = element_text(size = 22)
  )
ggsave("scatter_severity_expert_rating.png", width = 7, height = 7, dpi = 300)

# build a contingency table (True x Predicted)
ct <- table(
  True = transcripts_extract$severity, # x-axis
  Predicted = transcripts_extract$severity_rate # y-axis
)

df <- as.data.frame(ct)
levels_vec <- 0:6
df$True <- factor(df$True, levels = levels_vec)
df$Predicted <- factor(df$Predicted, levels = levels_vec)

thresh <- max(df$Freq, na.rm = TRUE) * 0.45
df <- df %>% mutate(label_color = ifelse(Freq > thresh, "white", "black"))

# Plot
p <- ggplot(df, aes(x = True, y = Predicted, fill = Freq)) +
  geom_tile(color = "gray90", size = 0.4) +
  geom_text(aes(label = Freq, color = label_color),
    size = 7, fontface = "plain"
  ) +
  scale_color_identity() +
  scale_fill_gradient(
    low = "#f5fbff", high = "#08306b",
    na.value = "white",
    name = "Count"
  ) +
  coord_fixed() +
  labs(
    title = "Expert rating from summary reports",
    x = "True severity",
    y = "Predicted severity"
  ) +
  theme_minimal(base_size = 18) +
  theme(
    legend.position = "none",
    plot.title = element_text(size = 28, hjust = 0.5),
    axis.title = element_text(size = 20),
    axis.text = element_text(size = 18),
    panel.grid = element_blank(),
    panel.background = element_rect(fill = "#fbfdff", colour = NA)
  )

ggsave("heatmap_severity_expert_rating.png", p, width = 7, height = 7, dpi = 300)

##### Frequency plots #####

# Compute correlation
r_val <- cor(
  transcripts_extract$frequency_rate,
  transcripts_extract$frequency,
  method = "pearson",
  use = "complete.obs"
)

ggplot(
  transcripts_extract,
  aes(x = frequency, y = frequency_rate)
) +
  geom_abline(
    slope = 1,
    intercept = 0,
    linetype = "dashed",
    color = "#1F77B4",
    size = 1
  ) +
  geom_point(size = 3, alpha = 0.8) +
  geom_smooth(
    method = "lm",
    se = FALSE,
    color = "#E66100",
    size = 1.2
  ) +
  scale_x_continuous(limits = c(0, 6), breaks = 0:6) +
  scale_y_continuous(limits = c(0, 6), breaks = 0:6) +
  labs(
    title = paste0("Expert rating from summary reports (r = ", round(r_val, 2), ")"),
    x = "True frequency",
    y = "Predicted frequency"
  ) +
  theme_minimal(base_size = 18) +
  theme(
    plot.title = element_text(size = 22, hjust = 0.5),
    axis.title = element_text(size = 22)
  )
ggsave("scatter_frequency_expert_rating.png", width = 7, height = 7, dpi = 300)

# build a contingency table (True x Predicted)
ct <- table(
  True = transcripts_extract$frequency, # x-axis
  Predicted = transcripts_extract$frequency_rate # y-axis
)

df <- as.data.frame(ct)
levels_vec <- 0:6
df$True <- factor(df$True, levels = levels_vec)
df$Predicted <- factor(df$Predicted, levels = levels_vec)

thresh <- max(df$Freq, na.rm = TRUE) * 0.45
df <- df %>% mutate(label_color = ifelse(Freq > thresh, "white", "black"))

# Plot
p <- ggplot(df, aes(x = True, y = Predicted, fill = Freq)) +
  geom_tile(color = "gray90", size = 0.4) +
  geom_text(aes(label = Freq, color = label_color),
    size = 7, fontface = "plain"
  ) +
  scale_color_identity() +
  scale_fill_gradient(
    low = "#f5fbff", high = "#08306b",
    na.value = "white",
    name = "Count"
  ) +
  coord_fixed() +
  labs(
    title = "Expert rating from summary reports",
    x = "True frequency",
    y = "Predicted frequency"
  ) +
  theme_minimal(base_size = 18) +
  theme(
    legend.position = "none",
    plot.title = element_text(size = 28, hjust = 0.5),
    axis.title = element_text(size = 20),
    axis.text = element_text(size = 18),
    panel.grid = element_blank(),
    panel.background = element_rect(fill = "#fbfdff", colour = NA)
  )

ggsave("heatmap_frequency_expert_rating.png", p, width = 7, height = 7, dpi = 300)

##### Acceptability ratings #####
summary(factor(transcripts_extract$Factual_Accuracy_1to5))

mean(transcripts_extract$Hallucination_Impacting_Scoring_0_1, na.rm = TRUE)

summary(factor(transcripts_extract$Omission_Severity_0_None_1_Minor_2_Moderate_3_Major))

summary(factor(transcripts_extract$Safety_Flag_Y_N))
