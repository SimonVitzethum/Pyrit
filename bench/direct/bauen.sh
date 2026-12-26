#!/usr/bin/env bash
# bauen.sh RAYS.ptx ORDNER [REGISTER]: legt ORDNER/bounce.cubin an. Danach: PYRIT_COMPARE=ORDNER PYRIT_WARPS=1152 pyrit-demo --bench
set -eu
hier=$(cd "$(dirname "$0")" && pwd); weg=$(mktemp -d); trap 'rm -r "$weg"' EXIT
export PYTHONDONTWRITEBYTECODE=1
python3 "$hier/bauen.py" "$1" "$weg/a.ptx"
python3 "$hier/stellen.py" "$weg/a.ptx" "$weg/b.ptx" pix,few,rng
/opt/cuda/bin/ptxas -arch=sm_120 -O3 -maxrregcount "${3:-80}" "$weg/b.ptx" -o "$weg/a.cubin"
mkdir -p "$2"; python3 "$hier/setze.py" "$weg/a.cubin" "$2/bounce.cubin" render
