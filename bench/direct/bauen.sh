#!/usr/bin/env bash
# bauen.sh RAYS.ptx ORDNER: legt ORDNER/bounce.cubin an. Danach: PYRIT_COMPARE=ORDNER pyrit-demo --bench
set -eu
hier=$(cd "$(dirname "$0")" && pwd); weg=$(mktemp -d); trap 'rm -r "$weg"' EXIT
python3 "$hier/bauen.py" "$1" "$weg/a.ptx"
/opt/cuda/bin/ptxas -arch=sm_120 -O3 -maxrregcount 128 "$weg/a.ptx" -o "$weg/a.cubin"
mkdir -p "$2"; python3 "$hier/setze.py" "$weg/a.cubin" "$2/bounce.cubin" render
