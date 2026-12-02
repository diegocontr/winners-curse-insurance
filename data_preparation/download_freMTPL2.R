#!/usr/bin/env Rscript

# Download the freMTPL2 datasets from the CASdatasets package.
#
# Run from the project root with:
#   Rscript data_preparation/download_freMTPL2.R

file_argument <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
if (length(file_argument) != 1) {
  stop("Run this script with Rscript.")
}

script_path <- normalizePath(sub("^--file=", "", file_argument))
project_root <- dirname(dirname(script_path))
datasets <- c("freMTPL2freq", "freMTPL2sev")

if (!requireNamespace("CASdatasets", quietly = TRUE)) {
  if (!requireNamespace("remotes", quietly = TRUE)) {
    install.packages("remotes", repos = "https://cloud.r-project.org")
  }
  remotes::install_github("CASACT/CASdatasets", upgrade = "never")
}

downloaded_data <- list()
for (dataset_name in datasets) {
  data(list = dataset_name, package = "CASdatasets", envir = environment())
  downloaded_data[[dataset_name]] <- get(dataset_name, envir = environment())
}

output_dir <- file.path(project_root, "data", "01_raw", "freMTPL2")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

for (dataset_name in datasets) {
  dataset <- downloaded_data[[dataset_name]]
  saveRDS(dataset, file.path(output_dir, paste0(dataset_name, ".rds")))
  write.csv(dataset, file.path(output_dir, paste0(dataset_name, ".csv")), row.names = FALSE)
}

message("Saved freMTPL2 datasets to ", output_dir)