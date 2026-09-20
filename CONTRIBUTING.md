# Contributing to KeyDeck

Thanks for thinking about contributing! KeyDeck is small on purpose — a
zero-dependency local relay — and that scope is the product.

## Before you start

- Run the tests: `python -m pytest tests/ -q && python tests/test_e2e.py`
- Keep the dependency count at zero (stdlib only; `tomli` backport for 3.10 is the sole exception).

## Good first issues

Look for issues labeled [`good-first-issue`](https://github.com/CHzqb/keydeck/labels/good-first-issue):
provider presets, docs, edge cases in the translation layer, client compatibility notes.

## Pull requests

1. Fork, create a branch (`feat/...`, `fix/...`)
2. Add/adjust tests — the translation layer is pure functions and easy to test offline
3. One logical change per PR; keep diffs focused
4. PR description: what, why, how tested

## Design rules

- The relay must remain **safe by default**: bind `127.0.0.1`, never log prompts, never persist keys.
- New upstream types plug in via `config.providers[].type` + a small adapter in `server.py`.
- Breaking CLI changes need a deprecation note in the PR.

## License

By contributing you agree your contributions are licensed under MIT.
