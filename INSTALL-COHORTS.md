# Installation cohorts

Install this checkout in a fresh Python 3.11 or later environment. It pins core
0.18.0 at `e61aea24da8bbc427b04c779f0d628afd45303ed` and ParticleGAN 0.18.0.
Fresh fits use `particle-joint2-r16-v1` with `unified_v20`.

```sh
python -m pip install '.[test]'
```

The native image factory uses the same checked core. Install `.[native]` for its local runtime dependencies or use the [separate HNDL package](profiles/hndl/README.md).

Replay older FULL/RAW artifacts from the matching product revision and environment.
The [archived installation guide](https://github.com/HyperGAN/supra-particle-sliders/blob/b35e634f4611687c22b1254555c7c1eeec7692fe/INSTALL-COHORTS.md)
retains their exact source and dependency pins.
