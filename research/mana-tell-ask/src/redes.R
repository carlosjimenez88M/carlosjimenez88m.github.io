# Redes de palabras, campos y canciones al estilo widyr + tidygraph.
# Uso: Rscript redes.R <carpeta con tablas ordenadas> <prefijo de salida>
# Unidad: la canción sin líneas repetidas, así que un estribillo cantado seis veces cuenta una.
# Nulo de coocurrencia: intercambios «curveball», que conservan cuántas palabras tiene cada canción y en cuántas canciones está cada palabra.
suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(readr); library(widyr); library(tidygraph); library(igraph)
})
a <- commandArgs(TRUE); d <- a[1]; out <- a[2]
set.seed(20261229)
B <- 2000; K <- 3
leer <- function(f) read_csv(file.path(d, f), show_col_types = FALSE)
w <- leer("palabras.csv"); meta <- leer("meta.csv"); mot <- leer("motivos_linea.csv") |> distinct(song, motivo)
N <- nrow(meta)

trades <- function(L, n) {
  for (k in seq_len(n)) {
    ab <- sample.int(length(L), 2); x <- L[[ab[1]]]; y <- L[[ab[2]]]
    ex <- x[!x %in% y]; ey <- y[!y %in% x]
    if (length(ex) && length(ey)) {
      s <- c(ex, ey); s <- s[sample.int(length(s))]; sh <- x[x %in% y]; i <- seq_along(ex)
      L[[ab[1]]] <- c(sh, s[i]); L[[ab[2]]] <- c(sh, s[-i])
    }
  }
  L
}
nulo <- function(tb, item) {
  f <- factor(tb[[item]]); L <- split(as.integer(f), tb$song); k <- nlevels(f)
  inc <- function(L) { M <- matrix(0, length(L), k); for (i in seq_along(L)) M[i, L[[i]]] <- 1; M }
  O <- crossprod(inc(L)); hi <- lo <- s <- s2 <- matrix(0, k, k); L <- trades(L, 50 * length(L))
  for (b in seq_len(B)) {
    L <- trades(L, 5 * length(L)); C <- crossprod(inc(L))
    hi <- hi + (C >= O); lo <- lo + (C <= O); s <- s + C; s2 <- s2 + C^2
  }
  m <- s / B; sd <- sqrt(pmax(s2 / B - m^2, 1e-12)); ij <- which(upper.tri(O), arr.ind = TRUE)
  tibble(item1 = levels(f)[ij[, 1]], item2 = levels(f)[ij[, 2]], juntas = O[ij], esperadas = m[ij], z = (O[ij] - m[ij]) / sd[ij],
         p_mas = (hi[ij] + 1) / (B + 1), p_dos = pmin(1, 2 * pmin(hi[ij] + 1, lo[ij] + 1) / (B + 1)))
}
pares <- function(tb, item) {
  phi <- tibble(song = tb$song, que = tb[[item]]) |> pairwise_cor(que, song, upper = TRUE) |> rename(phi = correlation)
  nulo(tb, item) |> left_join(phi, by = c("item1", "item2")) |> mutate(q_mas = p.adjust(p_mas, "BH"), q_dos = p.adjust(p_dos, "BH"))
}
grafo <- function(e, peso) {
  tbl_graph(edges = rename(e, from = item1, to = item2), directed = FALSE) |> activate(nodes) |>
    mutate(comunidad = group_louvain(weights = .E()[[peso]]), puente = centrality_betweenness(weights = 1 / .E()[[peso]], normalized = TRUE),
           fuerza = centrality_degree(weights = .E()[[peso]]), centralidad = centrality_eigen(weights = .E()[[peso]]))
}

# 1. Palabras: phi entre lemas que están en al menos max(4, 6 %) canciones
minimo <- max(4, ceiling(.06 * N))
wk <- w |> add_count(lemma, name = "df") |> filter(df >= minimo)
P <- pares(distinct(wk, song, lemma), "lemma") |> arrange(desc(z))
cat(sprintf("PALABRAS %d lemas en >= %d canciones, %d pares; p<0,05: %d (esperados %.1f); q<0,10: %d\n", n_distinct(wk$lemma), minimo, nrow(P), sum(P$p_mas < .05), .05 * nrow(P), sum(P$q_mas < .10)))
print(P |> filter(juntas >= 3) |> select(item1, item2, juntas, esperadas, phi, z, p_mas, q_mas) |> mutate(across(where(is.numeric), \(x) round(x, 3))) |> head(18), n = 18)
Gp <- grafo(filter(P, p_mas < .01, juntas >= 3, phi > 0), "phi")
np <- as_tibble(activate(Gp, nodes)) |> arrange(desc(puente))
cat("puentes:", paste(head(np$name, 8), collapse = ", "), "\n"); cat("comunidades:\n")
np |> group_by(comunidad) |> summarise(n = n(), p = paste(name, collapse = " ")) |> filter(n >= 3) |> mutate(l = paste0("  ", comunidad, " (", n, "): ", p)) |> pull(l) |> cat(sep = "\n"); cat("\n")

# 2. Campos: ¿qué temas van juntos o se evitan en la misma canción?
M <- pares(mot, "motivo") |> arrange(p_dos)
cat(sprintf("CAMPOS %d pares; p<0,05: %d; q<0,10: %d\n", nrow(M), sum(M$p_dos < .05), sum(M$q_dos < .10)))
print(M |> select(item1, item2, juntas, esperadas, phi, z, p_dos, q_dos) |> mutate(across(where(is.numeric), \(x) round(x, 3))) |> head(10), n = 10)

# 3. Canciones: coseno tf-idf (widyr) y cada canción unida a sus K más parecidas
tf <- w |> add_count(lemma, name = "df") |> mutate(tf_idf = log1p(n) * (log((1 + N) / (1 + df)) + 1))
S <- pairwise_similarity(tf, song, lemma, tf_idf, upper = TRUE)
vecinos <- function(S) S |> group_by(item1) |> slice_max(similarity, n = K, with_ties = FALSE) |> ungroup() |>
  mutate(a = pmin(item1, item2), b = pmax(item1, item2)) |> distinct(a, b, .keep_all = TRUE) |> transmute(item1 = a, item2 = b, similarity)
Gs <- grafo(vecinos(S), "similarity"); ns <- as_tibble(activate(Gs, nodes)) |> left_join(meta, by = c("name" = "song"))
mod <- modularity(as.igraph(Gs), ns$comunidad, weights = E(as.igraph(Gs))$similarity)
# estabilidad: remuestreo de lemas; ARI de las comunidades y frecuencia con que cada canción queda entre las cinco más centrales o más puente
R <- 200; lem <- unique(w$lemma); ari <- numeric(R); top <- pue <- setNames(numeric(N), meta$song)
for (r in seq_len(R)) {
  m <- table(sample(lem, replace = TRUE)); t2 <- tf |> filter(lemma %in% names(m)) |> mutate(tf_idf = tf_idf * sqrt(as.numeric(m[lemma])))
  n2 <- as_tibble(activate(grafo(vecinos(pairwise_similarity(t2, song, lemma, tf_idf, upper = TRUE)), "similarity"), nodes))
  ari[r] <- compare(ns$comunidad, n2$comunidad[match(ns$name, n2$name)], method = "adjusted.rand")
  i <- head(n2$name[order(-n2$fuerza)], 5); top[i] <- top[i] + 1; i <- head(n2$name[order(-n2$puente)], 5); pue[i] <- pue[i] + 1
}
ns <- ns |> mutate(estable_centro = top[name] / R, estable_puente = pue[name] / R)
cat(sprintf("CANCIONES %d nodos, %d aristas, %d comunidades, modularidad %.2f, ARI al remuestrear lemas %.2f\n", N, nrow(vecinos(S)), n_distinct(ns$comunidad), mod, mean(ari)))
print(ns |> count(comunidad, tema) |> pivot_wider(names_from = tema, values_from = n, values_fill = 0))
cat("centrales:\n"); print(ns |> arrange(desc(estable_centro)) |> select(titulo, disco, tema, fuerza, estable_centro) |> head(6))
cat("puentes:\n"); print(ns |> arrange(desc(estable_puente)) |> select(titulo, disco, tema, puente, estable_puente) |> head(6))

write_csv(P, paste0(out, "_palabras.csv")); write_csv(np, paste0(out, "_palabras_nodos.csv")); write_csv(M, paste0(out, "_campos.csv"))
write_csv(ns, paste0(out, "_canciones_nodos.csv")); write_csv(vecinos(S), paste0(out, "_canciones_aristas.csv"))
