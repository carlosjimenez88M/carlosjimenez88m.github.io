# Pairwise word correlations (phi) with widyr, following Silge & Robinson,
# "Text Mining with R", ch. 4.2. Unit = unique stanza (repeated choruses removed).
suppressPackageStartupMessages({library(dplyr); library(widyr); library(readr); library(igraph); library(ggraph); library(ggplot2)})
args <- commandArgs(trailingOnly = TRUE)
cache <- args[1]; outdir <- args[2]
d <- read_csv(file.path(cache, "tidy_lemmas.csv"), show_col_types = FALSE)
for (alb in unique(d$album)) {
  tag <- d$tag[d$album == alb][1]
  a <- d %>% filter(album == alb) %>% distinct(unit, lemma, n, title)
  keep <- a %>% count(lemma) %>% filter(n >= 3) %>% pull(lemma)
  cors <- a %>% filter(lemma %in% keep) %>% pairwise_cor(lemma, unit, sort = TRUE)
  write_csv(cors, file.path(outdir, paste0("widyr_cor_", tag, ".csv")))
  # which songs each word lives in (for colouring the graph)
  songs <- a %>% filter(lemma %in% keep) %>% distinct(lemma, title) %>% count(lemma, name = "n_songs")
  write_csv(songs, file.path(outdir, paste0("widyr_spread_", tag, ".csv")))
  cat(alb, ": units", n_distinct(a$unit), "| vocab kept", length(keep), "| pairs", nrow(cors), "\n")
  print(head(cors, 12))
}
