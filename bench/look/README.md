Same view in Pyrit, three.js and Blender Cycles, needs Blender, numpy and Pillow:

```sh
A="--compare --region 96 --middle 240,328"
mkdir data; zig-out/bin/pyrit-demo $A --export data
zig-out/bin/pyrit-demo $A --view 200,12,300,0.6,-0.3 --frames 160 --out pyrit.ppm   # prints the camera
VIEW=<camera> node ../three/run.mjs data 96 webgl three.png 0
blender -b --factory-startup -P cycles.py -- data <camera> reference.npy 2048
python3 compare.py reference.npy pyrit.ppm three.png
```
