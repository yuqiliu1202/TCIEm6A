suppressPackageStartupMessages(library(GenomicRanges))

read_track <- function(data_dir, filename) {
  path <- file.path(data_dir, filename)
  if (!file.exists(path) || file.size(path) < 200L)
    stop("Missing track or Git LFS pointer: ", path)
  track <- readRDS(path)
  stopifnot(is(track, "GRanges"), length(track) > 0L)
  track
}

range_ids <- function(query, data_dir, files) {
  if ("id" %in% names(mcols(query))) return(as.character(query$id))
  lookup <- lapply(files, function(filename) {
    ref <- read_track(data_dir, filename)
    stopifnot("id" %in% names(mcols(ref)))
    hits <- findOverlaps(query, ref, type = "equal", ignore.strand = FALSE)
    data.frame(row = queryHits(hits), id = as.character(ref$id[subjectHits(hits)]))
  })
  matches <- unique(do.call(rbind, lookup))
  if (anyDuplicated(matches$row)) stop("Multiple IDs share an input coordinate and strand.")
  ids <- as.character(query)
  ids[matches$row] <- matches$id
  ids
}

group_intervals <- function(index, intervals, n) {
  split(intervals, factor(index, levels = seq_len(n)), drop = FALSE)
}

predict_orfs <- function(circrna, transdecoder) {
  if (!nzchar(transdecoder) || file.access(transdecoder, 1L) != 0L)
    stop("Install TransDecoder.LongOrfs or set TRANSDECODER_LONGORFS to its executable.")
  stopifnot(all(nchar(circrna$sequence) == width(circrna)))
  tmp <- tempfile("circrna_")
  dir.create(tmp)
  on.exit(unlink(tmp, recursive = TRUE), add = TRUE)
  fasta <- file.path(tmp, "circrna.fa")
  dna <- Biostrings::DNAStringSet(circrna$sequence)
  names(dna) <- paste0("seq", seq_along(dna))
  Biostrings::writeXStringSet(dna, fasta)
  log <- system2(transdecoder, c("-t", shQuote(fasta), "--output_dir", shQuote(tmp)),
                 stdout = TRUE, stderr = TRUE)
  path <- file.path(tmp, "circrna.fa.transdecoder_dir", "longest_orfs.cds")
  if (!is.null(attr(log, "status")) || !file.exists(path))
    stop(paste(log, collapse = "\n"))
  cds <- Biostrings::readDNAStringSet(path)
  cds <- cds[grepl("\\(\\+\\)$", names(cds))]
  if (!length(cds))
    return(group_intervals(integer(), IRanges(), length(circrna)))
  loc <- sub("^.*[[:space:]]", "", names(cds))
  fields <- regmatches(loc, regexec("^(seq[0-9]+):([0-9]+)-([0-9]+)\\(\\+\\)$", loc))
  if (any(lengths(fields) != 4L)) stop("Unexpected TransDecoder CDS coordinates.")
  fields <- do.call(rbind, fields)
  i <- match(fields[, 2], names(dna))
  left <- as.integer(fields[, 3])
  right <- as.integer(fields[, 4])
  stopifnot(!anyNA(i), all(left >= 1L & right >= left & right <= width(circrna)[i]),
            all(substring(circrna$sequence[i], left, right) == as.character(cds)))
  forward <- as.character(strand(circrna))[i] == "+"
  lo <- ifelse(forward, start(circrna)[i] + left - 1L, end(circrna)[i] - right + 1L)
  hi <- ifelse(forward, start(circrna)[i] + right - 1L, end(circrna)[i] - left + 1L)
  group_intervals(i, IRanges(lo, hi), length(circrna))
}

annotate_circrna <- function(circrna, data_dir,
                             transdecoder = Sys.getenv("TRANSDECODER_LONGORFS", Sys.which("TransDecoder.LongOrfs"))) {
  stopifnot(is(circrna, "GRanges"), length(circrna) > 0L,
            "sequence" %in% names(mcols(circrna)), !anyDuplicated(circrna),
            all(as.character(strand(circrna)) %in% c("+", "-")))
  circrna$id <- range_ids(circrna, data_dir, c("circrna_positive_all.rds", "circrna_negative_all.rds"))
  stopifnot(!anyNA(circrna$id))
  circrna$ORF <- predict_orfs(circrna, transdecoder)
  ires <- read_track(data_dir, "IRES.rds")
  hits <- findOverlaps(ires, circrna, type = "within", ignore.strand = FALSE)
  circrna$IRES <- group_intervals(subjectHits(hits), ranges(ires)[queryHits(hits)], length(circrna))
  circrna$ORF_Count <- lengths(circrna$ORF)
  circrna$IRES_Count <- lengths(circrna$IRES)
  circrna
}

map_m6a <- function(m6a, annotated) {
  stopifnot(is(m6a, "GRanges"), length(m6a) > 0L, all(width(m6a) == 1L),
            !anyDuplicated(m6a),
            all(as.character(strand(m6a)) %in% c("+", "-")),
            all(c("ORF", "IRES") %in% names(mcols(annotated))))
  if ("sequence" %in% names(mcols(m6a)))
    stopifnot(all(nchar(m6a$sequence) == 41L), all(substr(m6a$sequence, 21L, 21L) == "A"))
  hits <- findOverlaps(m6a, annotated, type = "within", ignore.strand = FALSE)
  if (any(tabulate(queryHits(hits), nbins = length(m6a)) != 1L))
    stop("Each example site must map to exactly one circRNA on the same strand.")
  host <- annotated[subjectHits(hits)[match(seq_along(m6a), queryHits(hits))]]
  pos <- ifelse(as.character(strand(host)) == "+",
                start(m6a) - start(host) + 1L, end(host) - start(m6a) + 1L)
  stopifnot(all(substring(host$sequence, pos, pos) == "A"))
  host
}

interval_features <- function(positions, intervals) {
  size <- vapply(intervals, function(x) if (length(x)) mean(width(x)) else NA_real_, numeric(1))
  relative_position <- vapply(seq_along(positions), function(i) {
    x <- intervals[[i]]
    hit <- which(start(x) <= positions[i] & positions[i] <= end(x))[1L]
    if (is.na(hit)) return(NA_real_)
    lower <- start(x)[hit]
    span <- end(x)[hit] - lower
    if (span == 0L) return(0)
    (positions[i] - lower) / span
  }, numeric(1))
  inside <- !is.na(relative_position)
  relative_position[!inside] <- 0
  data.frame(count = lengths(intervals), size = size, inside = as.integer(inside),
             relative_position = relative_position, row.names = NULL)
}

regulatory_features <- function(sites, data_dir) {
  proteins <- c("HNRNPC", "YTHDC1", "YTHDF1", "YTHDF2", "METTL3", "METTL14",
                "METTL16", "WTAP", "ALKBH5", "FTO", "YTHDF3")
  rbp <- read_track(data_dir, "RBP.rds")
  stopifnot("RBP_name" %in% names(mcols(rbp)))
  hits <- findOverlaps(sites, rbp, ignore.strand = FALSE)
  rows <- queryHits(hits)
  names_hit <- as.character(rbp$RBP_name[subjectHits(hits)])
  stopifnot(!anyNA(names_hit))
  flags <- lapply(proteins, function(p) as.integer(seq_along(sites) %in% rows[names_hit == p]))
  names(flags) <- proteins
  rm(rbp, hits)
  mirna <- read_track(data_dir, "miRNA.rds")
  splice <- read_track(data_dir, "splicing_sites.rds")
  if (!requireNamespace("phastCons100way.UCSC.hg38", quietly = TRUE))
    stop("Install phastCons100way.UCSC.hg38 with BiocManager before extracting features.")
  scores <- phastCons100way.UCSC.hg38::phastCons100way.UCSC.hg38
  conservation <- GenomicScores::gscores(scores, sites)$default
  if (length(conservation) != length(sites) || any(!is.finite(conservation)))
    stop("Missing phastCons score. Check hg38 chromosome names and coordinates.")
  data.frame(flags,
             miRNA = as.integer(overlapsAny(sites, mirna, ignore.strand = FALSE)),
             phastcons = conservation,
             RBP_Num = tabulate(rows, nbins = length(sites)),
             SplicingSite_Num = countOverlaps(sites, splice, ignore.strand = FALSE))
}

min_max <- function(x) {
  stopifnot(all(is.finite(x)))
  limits <- range(x)
  if (limits[1L] == limits[2L]) {
    if (limits[1L] >= 0 && limits[1L] <= 1) return(x)
    return(rep(0, length(x)))
  }
  (x - limits[1L]) / diff(limits)
}

normalize_features <- function(x) {
  counts <- c("IRES_Count", "ORF_Count", "RBP_Num", "SplicingSite_Num")
  continuous <- c("IRES_Length", "ORF_Length", "phastcons")
  scaled <- c(counts, continuous)
  relative <- c("Dist_to_IRES", "Dist_to_ORF")
  binary <- setdiff(names(x), c(scaled, relative))
  stopifnot(all(vapply(x[relative], function(v) all(is.finite(v) & v >= 0 & v <= 1), logical(1))))
  stopifnot(all(vapply(x[binary], function(v) all(v %in% c(0L, 1L)), logical(1))))
  x$IRES_Length[x$IRES_Count == 0L] <- 0
  x$ORF_Length[x$ORF_Count == 0L] <- 0
  x[scaled] <- lapply(x[scaled], min_max)
  x
}

extract_features <- function(m6a, annotated, data_dir, normalize = TRUE) {
  host <- map_m6a(m6a, annotated)
  ids <- range_ids(m6a, data_dir, c("m6A_positive.rds", "m6A_negative.rds"))
  stopifnot(!anyNA(ids), !anyDuplicated(ids))
  orf <- interval_features(start(m6a), host$ORF)
  ires <- interval_features(start(m6a), host$IRES)
  x <- data.frame(IRES = as.integer(ires$count > 0L), IRES_Count = ires$count,
                  IRES_Length = ires$size, m6a_in_IRES = ires$inside, Dist_to_IRES = ires$relative_position,
                  ORF_Count = orf$count, ORF_Length = orf$size, Dist_to_ORF = orf$relative_position,
                  m6a_in_ORF = orf$inside, regulatory_features(m6a, data_dir))
  columns <- c("IRES", "IRES_Count", "IRES_Length", "m6a_in_IRES", "Dist_to_IRES",
               "ORF_Count", "ORF_Length", "Dist_to_ORF", "HNRNPC", "YTHDC1",
               "YTHDF1", "YTHDF2", "METTL3", "METTL14", "METTL16", "WTAP",
               "ALKBH5", "FTO", "miRNA", "phastcons", "m6a_in_ORF", "YTHDF3",
               "RBP_Num", "SplicingSite_Num")
  stopifnot(ncol(x) == 24L, setequal(names(x), columns))
  if (normalize) x <- normalize_features(x)
  data.frame(id = ids, x[columns], matched_circRNA = host$id, row.names = NULL)
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  root <- dirname(dirname(normalizePath(script)))
  data_dir <- if (length(args)) args[1L] else file.path(dirname(root), "Data")
  example <- readRDS(file.path(root, "example_input.rds"))
  annotated <- annotate_circrna(example$circrna, data_dir)
  features <- extract_features(example$m6a, annotated, data_dir)
  print(features, row.names = FALSE)
}
