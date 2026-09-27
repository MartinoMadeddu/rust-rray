# Adding a shader node

This walks through adding a MaterialX node to the shading networks, using `ND_invert_*`
(`out = amount − in`) as the example. The same pattern applies to any math or utility node.

## 1. Add the node to the renderer

Shading networks live in `crates/rray-render/src/shading/network.rs`. Add a variant to `Node`:

```rust
/// ND_invert_*: amount − in
Invert { input: Input, amount: Input },
```

Evaluate it in `ShadingNetwork::eval_node`. Values are `[f32; 4]`: floats are broadcast, colours
use `xyz`.

```rust
Node::Invert { input, amount } => map2(ev(amount), ev(input), |a, x| a - x),
```

Add it to `collect_textures` so the GUI can show which textures feed a binding:

```rust
Node::Invert { input, amount } => {
    self.collect_textures(input, out, d);
    self.collect_textures(amount, out, d);
}
```

## 2. Translate it from USD

Shader graphs are translated in `crates/rray-usd/src/materialx.rs`. In `build_node`, match the
MaterialX node id and read its inputs with `input_or`, giving the MaterialX default for
unconnected inputs:

```rust
} else if id.starts_with("ND_invert_") {
    Node::Invert {
        input: self.input_or(b, src, "inputs:in", d, [0.0; 4]),
        amount: self.input_or(b, src, "inputs:amount", d, [1.0; 4]),
    }
```

`input_or` follows connections recursively, so upstream nodes are built automatically.
Unknown ids fall through to the "unsupported node" import note, which is how you'll know if an id
doesn't match.

## 3. Document and test

- Add the node to the table in [Textures and shader networks](textures.md#shader-networks).
- Test with a small `.usda` that feeds an image through the node into `base_color`. Render it
  with `rray -info` and check the import notes for unsupported nodes.

## Where other extensions go

| To add… | Start in |
|---|---|
| A material lobe or OpenPBR feature | `rray-render/src/shading/openpbr.rs` (lobe stack), plus a lobe module next to `microfacet.rs` |
| A light type | `rray-render/src/lights/shapes.rs` (sampling, pdf, intersection), `lights/mod.rs` (bounds, emission), `rray-usd/src/usdlux.rs` (import) |
| A geometry type | `rray-render/src/geom/` (primitive storage + `Blas::intersect` / `surface`), then its USD translator in `rray-usd` |
| A USD attribute | The matching `rray-usd` module; shared helpers are in `values.rs` and `xform.rs` |
| A render setting | `rray-render/src/render/settings.rs`, then the GUI (`settings_panel.rs`) and CLI (`apps/rray/src/main.rs`) |
