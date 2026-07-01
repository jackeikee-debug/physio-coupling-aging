libdir <- normalizePath(".r-lib", mustWork = FALSE)
dir.create(libdir, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(libdir, .libPaths()))
install.packages("survey", lib = libdir, repos = "https://cloud.r-project.org")
