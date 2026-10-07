# Adding a shader node

MaterialX nodes are compiled by `rray-mtlx` into `rray-shade` programs. Before implementing a
node natively, check whether MaterialX's libraries already define it as a graph of other nodes.
If they do, and those nodes are supported, it already works through compound-node inlining.

This walks through a native node, using `invert` (`out = amount − in`) as the example.

## 1. Pick or add an instruction (`rray-shade`)

Programs are flat register instructions (`crates/rray-shade/src/lib.rs`). Many nodes can be
expressed with existing instructions: `invert` is `amount − in`, which is `Op::Sub`. For
something new, add a variant to `Op`, implement it in `Program::exec`, and list its operands in
`Program::textures_per_output` (which the GUI uses to show which textures feed a parameter):

```rust
/// dst = |src|
Abs { dst: Reg, src: Reg },
```

```rust
Op::Abs { dst, src } => r[dst as usize] = r[src as usize].map(f32::abs),
```

Registers are `[f32; 4]`: floats are broadcast, color3 / vector3 use xyz, vector2 uses xy.

## 2. Compile the node (`rray-mtlx`)

In `crates/rray-mtlx/src/compile.rs`, add the category to `Compiler::native`. Read inputs with
`get` (which follows connections and falls back to the node's default), and emit instructions
through the helpers. They fold constants automatically, so an all-constant input produces no
instruction at all:

```rust
"invert" => {
    let input = self.get(scope, node, "in", z);
    let amount = self.get(scope, node, "amount", one);
    match (amount, input) {
        (Some(a), Some(i)) => Some(self.bin(Bin::Sub, a, i)),
        _ => None,
    }
}
```

Returning `None` from an input means an upstream node failed to compile: the binding is dropped
and reported, and the parameter keeps its constant value.

## 3. Test and document

- Add a unit test in `compile.rs`'s `tests` module: build a small `Graph`, compile it, and run
  the program with a stub texture sampler.
- Test end to end with a `.usda` (or `.mtlx`) that feeds the node into `base_color`: render with
  `rray -info` and check the import notes for unsupported nodes.
- Add the node to the table in [Textures and shader networks](textures.md#shader-networks).

## Where other extensions go

| To add… | Start in |
|---|---|
| A material lobe or OpenPBR feature | `rray-render/src/shading/openpbr.rs` (lobe stack), plus a lobe module next to `microfacet.rs` |
| Per-hit data for shader nodes (position, normal, …) | `rray_shade::Context`, filled by the renderer in `rray-render/src/shading/network.rs` |
| A light type | `rray-render/src/lights/shapes.rs` (sampling, pdf, intersection), `lights/mod.rs` (bounds, emission), `rray-usd/src/to_scene.rs` (capture) and `rray-usd/src/scene_lights.rs` (import) |
| A geometry type | `rray-render/src/geom/` (primitive storage + `Blas::intersect` / `surface`), then its USD translator in `rray-usd` |
| A USD attribute | The matching `rray-usd` module; shared helpers are in `values.rs` and `xform.rs` |
| A render setting | `rray-render/src/render/settings.rs`, then the GUI (`settings_panel.rs`) and CLI (`apps/rray/src/main.rs`) |
