# Contributing

Use the [issue tracker](https://github.com/ucam-eo/geotessera/issues) for bug reports and feature requests. Include the GeoTessera version, a short example or CLI command, and the result you expected.

## Development setup

Use Python 3.12 or later. From the repository root, install the locked development dependencies with uv.

```sh
uv sync --locked --all-extras --dev
```

Install the GDAL command-line tools and make them available on your PATH if you work on web map tile generation or run the full CLI tests. The [build workflow](.github/workflows/ci.yml) shows how CI installs GDAL on Linux and macOS.

## Tests

Run the Python API tests from the repository root.

```sh
uv run pytest tests -v
```

On Linux and macOS, run the CLI tests with cram.

```sh
env TERM=dumb TTY_INTERACTIVE=0 uv run cram tests -v
```

On Windows, use [the PowerShell CLI test script](tests/cli.ps1) with the project environment active and `geotessera` on your PATH.

Keep changes focused, follow the surrounding code style, and update tests and documentation for affected behavior. In the pull request, link the relevant issue and list the checks you ran.
