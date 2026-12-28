# Releasing

Pushing a tag such as `v0.2.0` runs the [Release workflow](../.github/workflows/release.yml). It publishes eight crates, the npm package and one package per platform, the Python wheels, and a container image, then writes the GitHub release.

A published version can never be replaced, only withdrawn.

## Each release

1. Set the version in `Cargo.toml`, under `[workspace.package]` and on each `veracache` line of `[workspace.dependencies]`. Run `cargo check`.
2. In `crates/veracache-node`, run `npm version 0.2.0 --no-git-tag-version`.
3. Run `npx git-cliff@latest --tag v0.2.0 -o CHANGELOG.md`. Its newest section becomes the release notes.
4. Merge that with a pull request, and run the Bindings workflow by hand, because a pull request builds the packages for Linux only.
5. Push the tag: `git tag v0.2.0 && git push origin v0.2.0`.
6. Approve the `release` environment when the workflow asks.

Nothing goes to crates.io, npm, or PyPI until the container image has passed `scripts/smoke-image.mjs`: two proxies that share one Redis, with the real model. To try it before tagging:

```sh
docker build --tag veracache . && node scripts/smoke-image.mjs veracache
```

If a job fails, run it again. Every job skips what is already published.

## Before the first release

- **GitHub**: create an environment called `release`, with yourself as a required reviewer. Without a reviewer, anyone who can push a tag can publish.
- **PyPI**: add a pending publisher for `veracache` with this repository, the workflow `release.yml`, and the environment `release`. It needs no token.
- **crates.io and npm** only let a package that exists skip tokens. Create a token on each, and store them in the `release` environment as `CARGO_REGISTRY_TOKEN` and `NPM_TOKEN`.

crates.io accepts five new crates at once and then one every ten minutes. So the first run stops after the fifth. Run the job again every ten minutes until all eight are there.

## After the first release

- Set up trusted publishing for every crate and npm package, with the workflow `release.yml` and the environment `release`. Then delete both tokens. The workflow stops using them by itself.
- Make the container image public in its package settings.

## Try it without publishing

```sh
cargo publish --workspace --dry-run
(cd crates/veracache-node && npm run build && npm publish --dry-run)
```
