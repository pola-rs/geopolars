# Contributing

## Setting up

Build GeoPolars from source, as described under _Compile GeoPolars from source_ in the
[README](https://github.com/pola-rs/geopolars/blob/main/README.md#installation).

`make pre-commit`

Run `make help` for every target. The ones you'll find yourself needing most:

- `make pre-commit`: formats the code and the docs, lints the Rust, checks the Rust docs, and runs
  `make test`. This requires [dprint](https://dprint.dev/install/), which you can get from your
  package manager or `cargo install dprint`.
- `make test`: the Python tests, without the slow ones.
- `make test-all`: the Rust and Python tests, including the slow ones.
- `make docs-api`: the API reference, into `target/docs/html`.
- `make docs-guide`: the user and developer guides, into `target/docs-guide/site`.
- `make docs-guide-serve`: the guides on <http://localhost:8000>.
- `make docs`: both.

## Building against an unreleased Polars

GeoPolars needs to build against Polars. Normally (with `make install`), it builds against a pinned
release. You might run into a situation where you need to fix something upstream and check how
GeoPolars interacts with it though. For these situations, you can build against your own fork or a
specific commit instead:

1. Point every entry under `[patch.crates-io]` in `Cargo.toml` at your fork, with the full commit
   hash as `rev`.
2. Uncomment the two `.polars` sources in the root `pyproject.toml`. If your commit has another
   version than the `polars` pin there, relax the pin.
3. Run `uv lock` and `make install`. This checks out the commit into `.polars`, and builds Python
   polars from it as well.

Switch back to the release before you open a PR, by running
`git checkout Cargo.toml Cargo.lock pyproject.toml uv.lock` and `make install`.

## Developer documentation

These describe the design and the architecture of GeoPolars.

- [A high-level overview of the architecture](../architecture.md)
- [What happens when you call an expression, at plan and execution time](../typical-expression-flow.md),
  accompanied by
  [a diagram](https://github.com/pola-rs/geopolars/blob/main/docs/source/geo/development/expression-flow.dot)
- [What to consider when implementing new or editing existing expressions](../expression-implementation-guide.md)
- [The views kernels take, in `geopolars-views`](https://github.com/pola-rs/geopolars/blob/main/geopolars-views/README.md)
- [What to consider when writing kernels, in `geopolars-compute`](https://github.com/pola-rs/geopolars/blob/main/geopolars-compute/README.md),
  with separate guides for [native kernels](../native-kernel-implementation-guide.md) and
  [kernels forwarding to GEOS](../geos-kernel-implementation-guide.md) on top of the
  [general kernel guide](../kernel-implementation-guide.md)
- [Which expression is implemented at which _tier_](../tier-per-expression.md)
