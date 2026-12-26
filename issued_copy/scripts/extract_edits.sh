#!/bin/bash
# extract.sh LANG PERIOD titles_dir out_dir
# Streams one Wikimedia mediawiki_history file and keeps edits to the listed articles
# made by registered, non-bot accounts. PERIOD is YYYY-MM for enwiki, YYYY for the others.
# Output: timestamp, global user id, local user id, item QID, minor, bytes changed, reverted, is revert, revision id
set -eo pipefail
L=$1; P=$2; SNAP=${SNAP:-2026-11}; OUT=$4/$L-$P.tsv
[ -f "$OUT" ] && exit 0
curl -sfL --retry 3 "https://dumps.wikimedia.org/other/mediawiki_history/$SNAP/${L}wiki/$SNAP.${L}wiki.$P.tsv.bz2" | lbzip2 -dc | \
awk -F'\t' -v OFS='\t' 'NR==FNR{t[$1]=$2;next} $3=="revision"&&$4=="create"&&$34=="0"&&$22=="true"&&$15==""&&$16==""&&($31 in t){print $5,$7,$8,t[$31],$63,$67,$73,$76,$61}' "$3/$L.txt" - > "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
