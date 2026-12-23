# Data, life table and figures of lee_carter_gnm_r.ipynb.

# ------------------------------------------------------------------------------------ Eurostat

# A dataset of the dissemination API (JSON-stat 2.0) as a long table: one column for each dimension,
# the value and the year. The filters select the codes, e.g. geo = "IT".
eurostat <- function(dataset, ...) {
  filters <- list(...)
  codes <- paste0(rep(names(filters), lengths(filters)), "=", unlist(filters))
  url <- paste0(
    "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/", dataset, "?",
    paste(c("format=JSON", "lang=EN", codes), collapse = "&")
  )
  tag <- gsub("[^A-Za-z0-9]+", "_", paste(codes, collapse = "_"))
  json <- fromJSON(cached_download(url, paste0(dataset, "_", tag, ".json")), simplifyVector = FALSE)
  dimensions <- unlist(json$id)
  sizes <- unlist(json$size)
  values <- unlist(json$value)  # named by position, from zero, the last dimension changing first
  position <- as.integer(names(values))
  strides <- rev(cumprod(c(1, rev(sizes)))[seq_along(sizes)])
  columns <- lapply(seq_along(dimensions), function(i) {
    index <- unlist(json$dimension[[dimensions[i]]]$category$index)
    names(sort(index))[(position %/% strides[i]) %% sizes[i] + 1]
  })
  table <- as.data.frame(setNames(columns, dimensions))
  table$value <- as.numeric(values)
  table$year <- as.integer(substr(table$time, 1, 4))
  table
}

# Values by single age, 0 for "Y_LT1", and year; totals and open groups are left out.
by_age_and_year <- function(table) {
  ages <- suppressWarnings(as.integer(sub("^Y", "", sub("^Y_LT1$", "Y0", table$age))))
  known <- !is.na(ages)
  tapply(table$value[known], list(ages[known], table$year[known]), sum)
}

# Deaths D and central exposures E by age and year. The exposure of a year is the average of the
# populations on 1 January of the year and of the next one; incomplete years are left out.
deaths_and_exposures <- function(geo, sex, ages, first_year) {
  deaths <- by_age_and_year(eurostat("demo_magec", geo = geo, sex = sex, unit = "NR"))
  population <- by_age_and_year(eurostat("demo_pjan", geo = geo, sex = sex, unit = "NR"))
  known <- as.integer(colnames(population))
  years <- as.integer(colnames(deaths))
  years <- years[years >= first_year & years %in% known & (years + 1) %in% known]
  ages <- as.character(ages)
  D <- deaths[ages, as.character(years)]
  E <- 0.5 * (population[ages, as.character(years)] + population[ages, as.character(years + 1)])
  complete <- colSums(is.na(D) | is.na(E) | !(E > 0)) == 0
  list(D = D[, complete], E = E[, complete], years = years[complete])
}

# ------------------------------------------------------------------------------------ life table

# Period life expectancy at the first of the ages of the rates m; the last one is an open group.
period_life_expectancy <- function(m) {
  n <- length(m)
  q <- 1 - exp(-m[-n])
  alive <- c(1, cumprod(1 - q))
  sum(alive[-n] * q / m[-n]) + alive[n] / m[n]
}

# ------------------------------------------------------------------------------------ figures

years_axis <- scale_x_continuous(expand = c(0, 0.3))

# Period index estimated in R (thick line) and in Python (thin line), with a gap in missing years.
plot_index <- function(year, r, python) {
  engines <- c("R (gnm)", "Python (longevity_risk)")
  lines <- data.frame(
    year = rep(year, 2),
    k = c(r, python),
    spell = rep(cumsum(c(1, diff(year) > 1)), 2),
    source = factor(rep(engines, each = length(year)), levels = engines)
  )
  digits <- floor(-log10(max(abs(r - python))))
  ggplot(lines, aes(year, k, colour = source, linewidth = source, alpha = source)) +
    geom_line(aes(group = interaction(source, spell))) +
    scale_colour_manual(values = COLORS[2:1]) +
    scale_linewidth_manual(values = c(3, 0.6)) +
    scale_alpha_manual(values = c(0.45, 1)) +
    years_axis +
    scale_y_continuous(labels = minus) +
    labs(
      title = sprintf(
        "R and Python estimate the same mortality index, to %d decimal places", digits
      ),
      subtitle = paste(
        "Period index k(t) of the Poisson Lee-Carter model, Italian men aged 50\u201399,",
        "pandemic years excluded"
      ),
      x = NULL, y = NULL
    )
}

# Estimates of the period index and its projections: columns year, mean, low, high and model.
plot_trends <- function(year, k, bands) {
  models <- levels(bands$model)
  width <- with(subset(bands, year == max(year)), setNames(high - low, model))
  ggplot(bands, aes(year)) +
    geom_ribbon(aes(ymin = low, ymax = high, fill = model), alpha = 0.18) +
    geom_line(aes(y = mean, colour = model, linetype = model), linewidth = 0.8) +
    geom_point(aes(year, k), data = data.frame(year, k), colour = INK[["text"]], size = 1.4) +
    scale_colour_manual(values = COLORS[1:2]) +
    scale_fill_manual(values = COLORS[1:2]) +
    scale_linetype_manual(values = c("solid", "22")) +
    years_axis +
    scale_y_continuous(labels = minus) +
    labs(
      title = sprintf(
        "Same trend, different risk: in %d the auto.arima interval is %.0f%% as wide",
        max(bands$year), 100 * width[[models[2]]] / width[[models[1]]]
      ),
      subtitle = paste(
        "Period index k(t), Italian men aged 50\u201399:",
        "estimates (dots), central projections and 95% intervals"
      ),
      x = NULL, y = NULL
    )
}
