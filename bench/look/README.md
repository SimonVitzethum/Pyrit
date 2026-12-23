Same view in Pyrit, three.js and Blender Cycles, needs Blender, numpy and Pillow:

```sh
A="--compare --region 96 --middle 240,328"
mkdir data; zig-out/bin/pyrit-demo $A --export data
zig-out/bin/pyrit-demo $A --view 200,12,300,0.6,-0.3 --frames 160 --out pyrit.ppm   # prints the camera
VIEW=<camera> node ../three/run.mjs data 96 webgl three.png 0
blender -b --factory-startup -P cycles.py -- data <camera> reference.npy 2048
python3 compare.py reference.npy pyrit.ppm three.png
```

The difficult shapes, `sky.bin` and `sun.bin` from the export above must lie next to the scene:

```sh
python3 shapes.py data/shapes.bin
zig-out/bin/pyrit-demo --shapes data/shapes.bin --view 256,3.4,266.5,-1.5708,-0.12 --frames 160 --out shapes.ppm
blender -b --factory-startup -P cycles.py -- data/shapes.bin <camera> shapes.npy 1024
```

`python3 shapes.py data/round.bin round` writes thin parts as round segments instead of triangles (Pyrit only).

`python3 glass.py data/glass.bin` writes the glass scene for the same two commands, with
`--view 256,3.0,265,-1.5708,-0.12` and 512 samples.
