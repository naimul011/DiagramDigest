#!/usr/bin/env bash
# Resume the CubiCasa5K download with 12 parallel HTTP range requests, then start training.
set -e
cd "$(dirname "$0")/../data/raw"
URL=https://zenodo.org/api/records/2613548/files/cubicasa5k.zip/content
TOTAL=5469495706
START=$(stat -c%s cubicasa5k.zip 2>/dev/null || echo 0)
N=12; CH=$(( (TOTAL-START+N-1)/N ))
mkdir -p parts
for i in $(seq 0 $((N-1))); do
  a=$((START+i*CH)); b=$((a+CH-1)); [ $b -ge $TOTAL ] && b=$((TOTAL-1))
  ( for t in 1 2 3 4 5 6; do
      have=$( [ -f parts/p$i ] && stat -c%s parts/p$i || echo 0 )
      need=$((b-a+1)); [ "$have" -ge "$need" ] && break
      curl -sL -r $((a+have))-$b "$URL" >> parts/p$i || sleep 5
    done ) &
done
wait
for i in $(seq 0 $((N-1))); do cat parts/p$i >> cubicasa5k.zip; done
rm -rf parts
ls -la cubicasa5k.zip
unzip -tq cubicasa5k.zip | tail -1
