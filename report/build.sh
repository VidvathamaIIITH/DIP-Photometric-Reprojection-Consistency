#!/bin/bash
# Regenerate numbers/tables from results and compile the report and slides with Tectonic (set $TECTONIC if it is not on PATH).
set -e
cd "$(dirname "$0")/.."
source env.sh
python -m prc.report_numbers
python -m prc.frontend_numbers
cd report
unset XDG_CACHE_HOME
T=${TECTONIC:-tectonic}
$T -X compile report.tex
$T -X compile slides.tex
$T -X compile slides_notes.tex
$T -X compile deck.tex
$T -X compile deck_notes.tex
