#!/usr/bin/env Rscript
# edgeR quasi-likelihood test for one donor-level pseudobulk matrix.
# args: counts.csv (genes x samples, no header), group.csv (case/ctrl), out.csv
suppressPackageStartupMessages(library(edgeR))
args <- commandArgs(trailingOnly = TRUE)
counts <- as.matrix(read.csv(args[[1]], header = FALSE, check.names = FALSE))
group <- factor(read.csv(args[[2]], header = FALSE)[[1]], levels = c("ctrl", "case"))
storage.mode(counts) <- "integer"
y <- DGEList(counts = counts, group = group)
keep <- filterByExpr(y, group = group)
stat <- rep(NA_real_, nrow(counts))
pval <- rep(1, nrow(counts))
logfc <- rep(NA_real_, nrow(counts))
if (sum(keep) >= 2 && length(unique(group)) == 2 && min(table(group)) >= 2) {
  y <- y[keep, , keep.lib.sizes = FALSE]
  y <- calcNormFactors(y, method = "TMM")
  design <- model.matrix(~ group)
  y <- estimateDisp(y, design)
  fit <- glmQLFit(y, design)
  qlf <- glmQLFTest(fit, coef = 2)
  tab <- qlf$table
  idx <- which(keep)
  logfc[idx] <- tab$logFC
  pval[idx] <- tab$PValue
  # signed sqrt of the QL F statistic, matching a t-like direction
  stat[idx] <- sign(tab$logFC) * sqrt(pmax(tab$F, 0))
}
write.csv(data.frame(stat = stat, pvalue = pval, logFC = logfc), args[[3]], row.names = FALSE)
