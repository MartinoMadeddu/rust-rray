//! Light linking: the lights' `lightLink` and `shadowLink` collections
//! (UsdCollectionAPI, read into the scene layer) turned into what the renderer
//! tests cheaply: a bit per linked collection on each light, and per prim a
//! link group, the bits of the collections it is left out of
//! (`rray_render::lights::LinkMask`). Lights without links have no bit and
//! cost nothing.

use std::collections::HashMap;

use rray_render::lights::{LightDesc, LinkMask};
use rray_scene::Collection;

use crate::{UsdBinding, UsdChunk, UsdNode};

/// Each chunk's and each binding part's link group, and what each group is
/// left out of (group 0: nothing). Empty without light links.
#[derive(Clone, Debug, Default)]
pub struct Links {
    pub objects: Vec<u16>,
    pub bindings: Vec<Vec<u16>>,
    pub groups: Vec<LinkMask>,
    /// The DomeLight's bits (the environment)
    pub dome_light: u64,
    pub dome_shadow: u64,
    /// The dome's light group (light path expressions; empty: `default`)
    pub dome_group: String,
}

impl Links {
    pub fn is_empty(&self) -> bool {
        self.groups.len() <= 1
    }
}

/// At most this many light links, and as many shadow links (bits of a u64).
const MAX: usize = 64;

pub(crate) fn resolve(
    lights: &mut [LightDesc],
    light_links: &[(Option<Collection>, Option<Collection>)],
    dome_links: &(Option<Collection>, Option<Collection>),
    nodes: &[UsdNode],
    chunks: &[UsdChunk],
    bindings: &[UsdBinding],
    warnings: &mut Vec<String>,
) -> Links {
    // A bit for each collection that says something, lights first, the dome last
    let (mut light_cols, mut shadow_cols): (Vec<(u64, Collection)>, Vec<(u64, Collection)>) = (vec![], vec![]);
    let mut dropped = 0;
    let mut take = |cols: &mut Vec<(u64, Collection)>, c: &Option<Collection>| -> u64 {
        let Some(c) = c else { return 0 };
        if cols.len() >= MAX {
            dropped += 1;
            return 0;
        }
        let b = 1u64 << cols.len();
        cols.push((b, c.clone()));
        b
    };
    for (l, (ll, sl)) in lights.iter_mut().zip(light_links) {
        l.light_link = take(&mut light_cols, ll);
        l.shadow_link = take(&mut shadow_cols, sl);
    }
    let dome_light = take(&mut light_cols, &dome_links.0);
    let dome_shadow = take(&mut shadow_cols, &dome_links.1);
    if dropped > 0 {
        warnings.push(format!("Light linking: more than {MAX} light or shadow links; {dropped} ignored"));
    }
    if light_cols.is_empty() && shadow_cols.is_empty() {
        return Links::default();
    }

    // A prim's mask, interned as a group
    let mut groups: Vec<LinkMask> = vec![LinkMask::default()];
    let mut index: HashMap<LinkMask, u16> = HashMap::from([(LinkMask::default(), 0)]);
    let mut by_node: HashMap<usize, u16> = HashMap::new();
    let mut group_of = |node: usize| -> u16 {
        if let Some(g) = by_node.get(&node) {
            return *g;
        }
        let path = nodes.get(node).map_or("", |n| n.path.as_str());
        let mask = LinkMask {
            unlit: light_cols.iter().filter(|(_, c)| !c.contains(path)).fold(0, |m, (b, _)| m | b),
            unshadowed: shadow_cols.iter().filter(|(_, c)| !c.contains(path)).fold(0, |m, (b, _)| m | b),
        };
        let g = *index.entry(mask).or_insert_with(|| {
            groups.push(mask);
            (groups.len() - 1).min(u16::MAX as usize) as u16
        });
        by_node.insert(node, g);
        g
    };
    let objects = chunks.iter().map(|c| group_of(c.node)).collect();
    let bindings = bindings.iter().map(|b| b.nodes.iter().map(|&n| group_of(n)).collect()).collect();
    Links { objects, bindings, groups, dome_light, dome_shadow, dome_group: String::new() }
}
