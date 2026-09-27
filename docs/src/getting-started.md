# Getting started

## Requirements

- **Rust 1.96 or newer**, installed with [rustup](https://rustup.rs). The `openusd` crate
  needs a recent compiler, and distribution packages are usually too old.
- **macOS**: nothing else.
- **Linux**: development packages for the window system, OpenGL and file dialogs. On Rocky /
  RHEL 8:

  ```sh
  sudo dnf install -y dnf-plugins-core epel-release
  sudo dnf config-manager --set-enabled powertools
  sudo dnf groupinstall -y "Development Tools"
  sudo dnf install -y pkgconf-pkg-config libX11-devel libXcursor-devel libXrandr-devel \
      libXi-devel libxkbcommon-devel libxkbcommon-x11-devel wayland-devel \
      mesa-libGL-devel mesa-libEGL-devel gtk3-devel
  ```

  On Debian / Ubuntu the equivalents are `build-essential pkg-config libx11-dev
  libxcursor-dev libxrandr-dev libxi-dev libxkbcommon-dev libwayland-dev libgl1-mesa-dev`.

> **File dialogs on minimal Linux desktops.** The GUI's file dialogs use the XDG desktop
> portal by default. GNOME and KDE provide it. On other window managers either install
> `xdg-desktop-portal-gtk`, or switch `rfd` to its GTK backend in the root `Cargo.toml`
> (`rfd = { version = "0.15", default-features = false, features = ["gtk3"] }`). Drag and drop
> works regardless.

## Building

The project is a Cargo workspace. From the repository root:

```sh
cargo build --release
```

This produces both programs:

| Binary | Path |
|---|---|
| `rray` (CLI) | `target/release/rray` |
| `rray-gui` | `target/release/rray-gui` |

To put them on your `PATH`:

```sh
cargo install --path apps/rray
cargo install --path apps/rray-gui
```

> **If a build seems to do nothing.** Cargo decides what to rebuild from file modification
> times. Files copied or extracted with old timestamps can look "unchanged". `touch` the
> sources or run `cargo clean -p <crate>` to force a rebuild.

## Your first render

From the command line:

```sh
rray my_scene.usda -o renders/test.1001.exr -info
```

This renders frame 1001 (taken from the output name) through the stage's camera and writes a
linear EXR. Add `-res 2 -spp 4 -o preview.png` for a quick look.

Interactively:

```sh
cargo run --release -p rray-gui
```

The GUI opens with a demo scene. Use **Open…** (or drag a file onto the window) to load a USD,
OBJ or STL file. Start in **Viewport** mode for fast feedback, then switch to **Render** for the
full path-traced image. See [The GUI](gui.md).

## Building this documentation

The guide is an [mdBook](https://rust-lang.github.io/mdBook/) in `docs/`:

```sh
cargo install mdbook          # one-time
mdbook serve docs --open      # live preview while editing
mdbook build docs             # static site in docs/book/
```
