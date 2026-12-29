# Redes de las figuras del post: palabras de 1995 (widyr) y canciones del catálogo (tidygraph), con sus posiciones.
# Uso: Rscript redes_post.R <tidy_lemmas.csv> <carpeta con palabras.csv y meta.csv> <canciones_nodos.csv de redes.R> <salida.json>
# Lee tablas privadas de palabra por estrofa y por canción; escribe solo lemas unidos, títulos y coordenadas.
suppressPackageStartupMessages({library(dplyr); library(tidyr); library(readr); library(widyr); library(tidygraph); library(ggraph); library(igraph); library(jsonlite)})
a <- commandArgs(TRUE)

# 1. Palabras de «Cuando los ángeles lloran»: correlación phi entre lemas presentes en al menos 3 estrofas distintas
d <- read_csv(a[1], show_col_types = FALSE) |> filter(tag == "ang") |> distinct(unit, lemma, title)
voc <- d |> count(lemma) |> filter(n >= 3) |> pull(lemma); d <- filter(d, lemma %in% voc)
U <- n_distinct(d$unit); df <- count(d, lemma, name = "k")
pares <- d |> pairwise_cor(lemma, unit, upper = FALSE) |> rename(phi = correlation) |>
  left_join(pairwise_count(d, lemma, unit, upper = TRUE), by = c("item1", "item2")) |> mutate(n = coalesce(n, 0)) |>
  left_join(df, by = c("item1" = "lemma")) |> left_join(df, by = c("item2" = "lemma"), suffix = c("1", "2")) |>
  mutate(p = phyper(n - 1, k1, U - k1, k2, lower.tail = FALSE), q = p.adjust(p, "BH"))
donde <- function(x, y) paste(sort(intersect(d$title[d$lemma == x], d$title[d$lemma == y])), collapse = "|")
juntas <- function(x, y) { u <- intersect(d$unit[d$lemma == x], d$unit[d$lemma == y]); paste(sort(unique(d$title[d$unit %in% u])), collapse = "|") }
E <- pares |> filter(q < .05, phi > 0) |> rowwise() |> mutate(canciones = juntas(item1, item2)) |> ungroup() |> mutate(n_canciones = lengths(strsplit(canciones, "|", fixed = TRUE)))
cat("estrofas", U, "lemas", length(voc), "pares", nrow(pares), "| uniones", nrow(E), "dentro de una canción", sum(E$n_canciones == 1), "\n")
print(as.data.frame(select(E, item1, item2, phi, n, q, canciones)))
set.seed(5)
g <- tbl_graph(edges = transmute(E, from = item1, to = item2, phi, canciones), directed = FALSE)
L <- create_layout(g, layout = "stress")
palabras <- list(estrofas = U, lemas = length(voc), pares = nrow(pares), uniones = select(E, item1, item2, phi, n, q, canciones), nodos = tibble(lema = L$name, x = L$x, y = L$y))

# 2. Canciones: cada una unida a las tres que más vocabulario comparten; los grupos, con todas las palabras y con dos sorteos
w <- read_csv(file.path(a[2], "palabras.csv"), show_col_types = FALSE); meta <- read_csv(file.path(a[2], "meta.csv"), show_col_types = FALSE); N <- nrow(meta)
tf <- w |> add_count(lemma, name = "df") |> mutate(tf_idf = log1p(n) * (log((1 + N) / (1 + df)) + 1))
vecinos <- function(S) S |> group_by(item1) |> slice_max(similarity, n = 3, with_ties = FALSE) |> ungroup() |> mutate(x = pmin(item1, item2), y = pmax(item1, item2)) |> distinct(x, y, .keep_all = TRUE) |> transmute(from = x, to = y, similarity)
grupos <- function(e) tbl_graph(nodes = tibble(name = meta$song), edges = e, directed = FALSE, node_key = "name") |> activate(nodes) |> mutate(g = group_louvain(weights = .E()$similarity)) |> pull(g)
E2 <- vecinos(pairwise_similarity(tf, song, lemma, tf_idf, upper = TRUE))
base <- read_csv(a[3], show_col_types = FALSE); base <- base[match(meta$song, base$name), ]
set.seed(20261229); lem <- unique(w$lemma)
sorteo <- function() {
  m <- table(sample(lem, replace = TRUE)); t2 <- tf |> filter(lemma %in% names(m)) |> mutate(tf_idf = tf_idf * sqrt(as.numeric(m[lemma])))
  e <- vecinos(pairwise_similarity(t2, song, lemma, tf_idf, upper = TRUE)); list(e = e, g = grupos(e))
}
R <- 200; Z <- replicate(R, sorteo(), simplify = FALSE); S <- sapply(Z, `[[`, "g"); ari <- apply(S, 2, \(x) compare(base$comunidad, x, method = "adjusted.rand"))
G <- tbl_graph(nodes = tibble(name = meta$song), edges = E2, directed = FALSE, node_key = "name")
cat("canciones", N, "uniones", nrow(E2), "grupos", n_distinct(base$comunidad), "modularidad", round(modularity(as.igraph(G), base$comunidad, weights = E2$similarity), 3), "ARI medio", round(mean(ari), 3), "primeros sorteos", round(ari[1:4], 3), "grupos en ellos", apply(S[, 1:4], 2, \(x) length(unique(x))), "\n")
set.seed(11); L2 <- create_layout(G, layout = "fr", weights = similarity)
comunes <- sapply(Z, \(z) mean(paste(E2$from, E2$to) %in% paste(z$e$from, z$e$to)))
cat("uniones que se conservan, media", round(mean(comunes), 2), "y en los dos sorteos", round(comunes[1:2], 2), "\n")
junto <- \(g) outer(g, g, "==")[upper.tri(diag(N))]
J <- junto(base$comunidad); siguen <- apply(S, 2, \(x) mean(junto(x)[J])); azar <- apply(S, 2, \(x) mean(junto(x)))
cat("parejas del mismo grupo que siguen juntas", round(mean(siguen), 3), "| por azar", round(mean(azar), 3), "| en los dos sorteos", round(siguen[1:2], 2), "| rango 95 %", round(quantile(siguen, c(.025, .975)), 2), "\n")
i <- which(meta$song == "nin-09"); cat("compañeras de Te lloré un río:", sum(base$comunidad == base$comunidad[i]) - 1, "siguen", sapply(1:2, \(k) sum(base$comunidad == base$comunidad[i] & S[, k] == S[i, k]) - 1), "\n")
canciones <- list(siguen_juntas = mean(siguen), siguen_sorteos = siguen[1:2], siguen_por_azar = mean(azar), uniones = E2, uniones_1 = select(Z[[1]]$e, from, to), uniones_2 = select(Z[[2]]$e, from, to), uniones_conservadas = mean(comunes), modularidad = modularity(as.igraph(G), base$comunidad, weights = E2$similarity), ari_medio = mean(ari), ari_sorteos = ari[1:2],
  nodos = tibble(id = meta$song, titulo = meta$titulo, x = L2$x, y = L2$y, grupo = base$comunidad, sorteo_1 = S[, 1], sorteo_2 = S[, 2], entre_las_cinco = base$estable_centro))
write_json(list(palabras = palabras, canciones = canciones), a[4], auto_unbox = TRUE, digits = 5, pretty = TRUE)
