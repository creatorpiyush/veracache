# Configuration

Every setting is optional. This file shows the defaults:

```toml
{{#include ../../../veracache.example.toml}}
```

Start the proxy with it:

```sh
veracache serve --config veracache.toml
```

Environment variables override the file. Join the section and the name with two underscores, so `VERACACHE_UPSTREAM__BASE_URL` sets `base_url` in `[upstream]`. Use them for secrets.

The Node and Python packages, and `Settings` in Rust, take what is under `[cache]`, with the same names.

A misspelled name is an error, not a warning.
