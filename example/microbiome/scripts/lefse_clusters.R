#!/usr/bin/env Rscript
#
# LEfSe on the HRD consensus clusters -- the table behind Supplementary Fig. S8.
#
# Ported from LDA4Microbiome_Workflow's scripts/lefse_hrd_clusters.R. The test is
# unchanged; the clusters now come from this example's consensus.json, written by
# stripesankey's `sweep`, so they are C1..C8 (the old run's C0..C7, sample for
# sample).
#
# LEfSe (Segata et al. 2011, Genome Biology 12:R60) is multi-class by design:
# Kruskal-Wallis across all eight clusters at once, then pairwise Wilcoxon, then
# linear discriminant analysis for the effect size. microbiomeMarker::run_lefse
# ports that algorithm including the multi-class path (Bioconductor's `lefser`
# takes only a two-level class). LEfSe's "LDA" is linear discriminant analysis,
# unrelated to latent Dirichlet allocation.
#
# `multigrp_strat` is Segata's -y: FALSE = one-against-all (the LEfSe default),
# TRUE = all-against-all (stricter). Both are run; on this cohort nothing survives
# all-against-all, so only the one-against-all table is written.
#
#   Rscript scripts/lefse_clusters.R          (about 4 minutes)
#
# Inputs:  data/asv_table.csv                         289 samples x 6866 ASVs (counts)
#          data/taxonomy.csv                          ASV -> Domain..Species
#          stripesankey_output/results/consensus.json -> sample_to_cluster
# Output:  lefse/lefse_clusters_<strategy>.csv  (+ .pdf, R's own plot_ef_bar,
#          kept as a cross-check of the figure that make_supplementary_s8_s10_s13.py
#          draws from the CSV)

suppressPackageStartupMessages({
  library(microbiomeMarker)
  library(phyloseq)
  library(jsonlite)
})

HERE <- tryCatch(
  dirname(dirname(normalizePath(sub("^--file=", "",
    grep("^--file=", commandArgs(FALSE), value = TRUE)[1])))),
  error = function(e) getwd())                  # example/microbiome

COUNTS    <- file.path(HERE, "data", "asv_table.csv")
TAXONOMY  <- file.path(HERE, "data", "taxonomy.csv")
CONSENSUS <- file.path(HERE, "stripesankey_output", "results", "consensus.json")
OUT       <- file.path(HERE, "lefse")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
for (f in c(COUNTS, TAXONOMY, CONSENSUS))
  if (!file.exists(f)) stop("missing input: ", f)

# LEfSe is conventionally run on named taxa, not raw sequence variants: 6866 ASVs
# against a class with n = 7 is not a test worth running. NA keeps per-ASV features.
RANK <- "Genus"

KW_CUT  <- 0.05
WIL_CUT <- 0.05
LDA_CUT <- 2.0     # Segata's default |LDA score| threshold, log10 scale
# The LDA effect size is averaged over bootstrap resamples (30 by default), so
# without a seed the scores move by up to ~0.2 between runs and a marker near
# the threshold can come and go. The earlier run set none.
SEED <- 1

## ---------------------------------------------------------------------------
## data
## ---------------------------------------------------------------------------
# asv_table.csv is samples x ASVs; phyloseq wants features x samples
counts_all <- t(as.matrix(read.csv(COUNTS, row.names = 1, check.names = FALSE)))
tax_all    <- read.csv(TAXONOMY, row.names = 1, check.names = FALSE)
cat(sprintf("counts: %d features x %d samples (%.1fM reads)\n",
            nrow(counts_all), ncol(counts_all), sum(counts_all) / 1e6))

if (!is.na(RANK)) {
  stopifnot(RANK %in% colnames(tax_all))
  shared <- intersect(rownames(counts_all), rownames(tax_all))
  counts_all <- counts_all[shared, , drop = FALSE]
  lab <- as.character(tax_all[shared, RANK])

  # Only labels that name nothing are dropped. The taxonomy uses compound
  # Family_Genus names, so `Diplorickettsiaceae_uncultured` still names a family
  # and stays; `uncultured_uncultured` and `Unknown_Family` cannot be biomarkers.
  JUNK <- c("uncultured_uncultured", "Unknown_Family")
  drop <- lab %in% JUNK
  cat(sprintf("dropping %d ASVs whose %s is one of {%s} (%.1f%% of reads)\n",
              sum(drop), RANK, paste(JUNK, collapse = ", "),
              100 * sum(counts_all[drop, ]) / sum(counts_all)))
  counts_all <- counts_all[!drop, , drop = FALSE]
  lab <- lab[!drop]

  # Counts are additive, so they are summed -- before any prevalence filtering,
  # or rare ASVs that together make a common genus are filtered away one by one.
  counts_all <- rowsum(counts_all, group = lab)
  cat(sprintf("aggregated to %s: %d features x %d samples\n",
              RANK, nrow(counts_all), ncol(counts_all)))
}

# the consensus clusters, as every StripeSankey figure of this example colours them
s2c <- fromJSON(CONSENSUS)$sample_to_cluster
lab_df <- data.frame(sample = names(s2c), cluster = as.integer(unlist(s2c)),
                     stringsAsFactors = FALSE)
# -1 is the noise bin: unclustered samples are not a class
n_noise <- sum(lab_df$cluster == -1)
lab_df <- lab_df[lab_df$cluster != -1, ]

keep <- intersect(lab_df$sample, colnames(counts_all))
if (length(keep) != nrow(lab_df))
  stop(nrow(lab_df) - length(keep), " clustered samples are not in ", COUNTS)
counts <- counts_all[, keep, drop = FALSE]
grp <- factor(paste0("C", lab_df$cluster[match(keep, lab_df$sample)]),
              levels = paste0("C", sort(unique(lab_df$cluster))))
cat(sprintf("\n%d features x %d samples (%d noise dropped)\n",
            nrow(counts), ncol(counts), n_noise))
print(table(grp))
if (any(table(grp) < 10))
  cat(sprintf("NOTE: %s has n<10 -- it stays in the Kruskal-Wallis test, but any\n",
              paste(names(which(table(grp) < 10)), collapse = ", ")),
      "  marker attributed to it is underpowered; treat those bars as a lead,\n",
      "  not a result.\n", sep = "")
cat("Counts go in raw; run_lefse(norm=\"CPM\") applies LEfSe's own 1e6 scaling.\n")

# microbiomeMarker checks the tax_table column against the standard rank names,
# so the single column is *named* like a rank even though taxa_rank = "none"
# never aggregates by it.
TAXCOL <- if (!is.na(RANK) &&
              RANK %in% c("Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"))
            RANK else "Genus"
tax <- tax_table(as.matrix(setNames(
  data.frame(rownames(counts), row.names = rownames(counts)), TAXCOL)))
ps <- phyloseq(otu_table(counts, taxa_are_rows = TRUE), tax,
               sample_data(data.frame(cluster = grp, row.names = colnames(counts))))

## ---------------------------------------------------------------------------
## multi-class LEfSe: all clusters at once
## ---------------------------------------------------------------------------
run_one <- function(strat, tag) {
  cat(sprintf("\n=== multi-class LEfSe, %s (multigrp_strat=%s) ===\n", tag, strat))
  set.seed(SEED)
  # run_lefse raises rather than returning an empty object when nothing passes,
  # so a null result here is an answer, not a failure.
  mm <- tryCatch(
    run_lefse(ps, group = "cluster", taxa_rank = "none",
              transform = "identity", norm = "CPM",
              kw_cutoff = KW_CUT, wilcoxon_cutoff = WIL_CUT,
              lda_cutoff = LDA_CUT, multigrp_strat = strat),
    error = function(e) {
      if (grepl("non-zero dimensions", conditionMessage(e))) NULL else stop(e)
    })
  if (is.null(mm)) { cat("  no features pass the thresholds\n"); return(NULL) }

  # marker_table is an S4 class containing data.frame; rebuild a plain one, or
  # write.csv's subsetting trips its "non-zero dimensions" validity check.
  mt <- marker_table(mm)
  res <- setNames(as.data.frame(lapply(names(mt), function(n) mt[[n]]),
                                stringsAsFactors = FALSE), names(mt))
  if (!nrow(res)) { cat("  no features pass the thresholds\n"); return(NULL) }
  names(res)[names(res) == "enrich_group"] <- "cluster"
  names(res)[names(res) == "ef_lda"] <- "lda_score"
  res <- res[order(match(res$cluster, levels(grp)), -res$lda_score), ]
  cat(sprintf("  %d markers over %d clusters (|LDA| > %.1f, KW p < %.2f)\n",
              nrow(res), length(unique(res$cluster)), LDA_CUT, KW_CUT))
  for (cl in levels(grp)) {
    sub <- res[res$cluster == cl, ]
    cat(sprintf("    %-4s n=%3d : %s\n", cl, sum(grp == cl),
                if (nrow(sub))
                  paste(sprintf("%s %.2f", sub$feature, sub$lda_score)[1:min(5, nrow(sub))],
                        collapse = ", ")
                else "- no markers -"))
  }
  write.csv(res, file.path(OUT, sprintf("lefse_clusters_%s.csv", tag)), row.names = FALSE)
  pdf(file.path(OUT, sprintf("lefse_clusters_%s.pdf", tag)), width = 9,
      height = max(4, 0.20 * nrow(res) + 1.5))
  print(plot_ef_bar(mm))
  dev.off()
  res
}

res_oaa <- run_one(FALSE, "one-against-all")
res_aaa <- run_one(TRUE,  "all-against-all")
if (!is.null(res_oaa) && !is.null(res_aaa))
  cat(sprintf("\nstrict (all-against-all) keeps %d of the %d one-against-all markers\n",
              sum(res_aaa$feature %in% res_oaa$feature), nrow(res_oaa)))

cat(sprintf("\nwritten -> %s\n", OUT))
cat("versions: ")
cat(paste(sapply(sessionInfo()$otherPkgs, function(p) paste0(p$Package, " ", p$Version)),
          collapse = ", "), "\n")
