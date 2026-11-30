# Builds and releases

Two kinds of download, both on the [Releases
page](https://github.com/MartinoMadeddu/rust-rray/releases), both built by
GitHub Actions (`.github/workflows/release.yml`) for Linux, macOS and
Windows, each with `rray` and `rray-gui`:

- **Builds:** every push to `main` that changes code is published as a
  pre-release, "Build N". A push never changes the version: builds 12 and 13
  are both builds of the version in `Cargo.toml`. Documentation alone does not
  trigger a build.
- **Releases:** when a set of work is done, a version is released by hand
  (below): "Rray 0.3.4", marked latest.

`rray -version` and the GUI's title say which: `0.3.4 · build 12 (a1b2c3d)`
for a build from GitHub, `0.3.4 (local)` when built anywhere else.

## Versions

One version for all of Rray: the root `Cargo.toml`'s `[workspace.package]
version`, which every crate takes (`version.workspace = true`). Before 1.0 it
reads `0.MINOR.PATCH`: **MINOR** for a milestone or a change that breaks the
library's users (XMS | Imago), **PATCH** for the rest. It does not follow
Imago's version.

## Making a release

1. In `CHANGELOG.md`, move what is under **Unreleased** under a new heading,
   `## [0.3.5] - <date>`.
2. Set `version = "0.3.5"` in the root `Cargo.toml`, and run `cargo build`
   once so `Cargo.lock` follows.
3. Commit, tag and push:

       git commit -am "Rray 0.3.5"
       git tag -a v0.3.5 -m "Rray 0.3.5"
       git push && git push origin v0.3.5

The tag builds the release, named "Rray 0.3.5", with the changelog's section
as its notes. A tag that does not match the version in `Cargo.toml` fails the
build, so nothing is published under a wrong number.

| File | Platform |
|---|---|
| `rray-0.3.4-linux-x86_64.tar.gz` | Linux, 64-bit Intel or AMD |
| `rray-0.3.4-windows-x86_64.zip` | Windows, 64-bit |
| `rray-0.3.4-macos-arm64.tar.gz` | macOS, Apple silicon |
| `rray-0.3.4-macos-x86_64.tar.gz` | macOS, Intel |

A build of `main` adds its number: `rray-0.3.4-build12-linux-x86_64.tar.gz`.
Each archive holds `rray`, `rray-gui` (`.exe` on Windows), the README, the
changelog and this guide's Markdown.

## XMS | Imago

Imago uses Rray's library crates by git from `main`; `Cargo.lock` pins the
commit. After pushing Rray, `cargo update -p rray-usd` in Imago moves it to
the new commit.
