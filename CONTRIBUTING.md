# Contributing to PhysGraspBench

Use the repository's issue tracker for bugs, proposals and questions about the
benchmark. For a security issue, follow [SECURITY.md](SECURITY.md).

## Development

Create a branch from `main`, make the proposed change and run the existing CPU
checks in a Python environment:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m spaceai_benchmark.cells --check
```

For runner changes, install the `sim` extra on a supported Linux NVIDIA GPU
environment. Record the Newton and Warp versions, GPU type, commit, task, cell,
policy and frozen-set hash, and include the run and record validation results in
the pull request. Keep private paths, host names and credentials out of examples,
records and logs that are committed or shared publicly.

## Protocol and assets

Task declarations, scoring constants, limits and the frozen rows determine
what a result means. Follow [the evaluation protocol](docs/eval_protocol.md).
Regenerate the affected cell files when changing a declaration. Include tests
for changed scoring rules and edge cases. Retain the sources, rights and hashes
of any new assets. Clearly label development runs in any reported results.

Submit one related change per pull request. Describe the problem, what changed
and the verification performed, and link the corresponding issue when available.
Contributions are subject to the [Code of Conduct](CODE_OF_CONDUCT.md) and the
[Apache License 2.0](LICENSE), including its terms for contributions.
