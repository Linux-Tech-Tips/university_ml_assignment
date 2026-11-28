#!/bin/sh
# Compiles report.tex into report.pdf (runs twice so the table of contents and references resolve)
cd "$(dirname "$0")" || exit 1
for _ in 1 2; do
    pdflatex -interaction=nonstopmode -halt-on-error -file-line-error report.tex || exit 1
done
