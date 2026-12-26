# Installation cohorts

Install this checkout in a fresh Python 3.11 or later environment. It pins core
0.18.1 at `0fcc428add5f94378cf57e7170c682d20b814b50` and ParticleGAN 0.18.1.
Fresh fits use `particle-joint2-r16-v1` with `unified_v20`.

```sh
python -m pip install '.[test]'
```

The native image factory uses the same checked core. Install `.[native]` for its local runtime dependencies or use the [separate HNDL package](profiles/hndl/README.md).

Replay older FULL/RAW artifacts from the matching product revision and environment.
The [archived installation guide](https://github.com/HyperGAN/supra-particle-sliders/blob/b35e634f4611687c22b1254555c7c1eeec7692fe/INSTALL-COHORTS.md)
retains their exact source and dependency pins.
