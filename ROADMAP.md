# Roadmap

## Available now

Version 1.0.0 watches GPU memory use, sends threshold alerts, and reports peaks. It can use NVIDIA or PyTorch readings, or simulate readings without a GPU.

## Next priorities

- Compare NVIDIA and PyTorch readings during the same model run. Document which device was sampled and make a missing device easy to spot.
- Test short spikes, steady use, and memory that drops after a peak. Show when there is not enough evidence to estimate time until memory runs out.
- Check that local metrics exports remain useful after a sampling error and do not include input prompts or file paths.

See the [usage and backend guide](README.md) and [export tests](tests/test_exporter.py).
