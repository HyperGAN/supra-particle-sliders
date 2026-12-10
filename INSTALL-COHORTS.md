# Installation cohorts

Install this checkout in a fresh Python 3.11 or later environment. It pins core
0.16.0 at `317e0c1c1a234db5d440ab3fad97f50b62e0a04b` and ParticleGAN 0.16.0.

> Note: that 0.16.0 lock (`backend.lock.json`) is the archived adapter-GAN lifecycle. The `pyproject.toml` install now pins core 0.17.0 at `0f72a7fdb1364dacead7807a03224cee807d760d` and ParticleGAN 0.17.0 for fresh joint2 (`particle-joint2-r16-v1`) training.

```sh
python -m pip install '.[test]'
```

The native image factory uses the same checked core. Install `.[native]` for its local runtime dependencies or use the [separate HNDL package](profiles/hndl/README.md).

Replay older FULL/RAW artifacts from the matching product revision and environment.
The [archived installation guide](https://github.com/HyperGAN/supra-particle-sliders/blob/b35e634f4611687c22b1254555c7c1eeec7692fe/INSTALL-COHORTS.md)
retains their exact source and dependency pins.
