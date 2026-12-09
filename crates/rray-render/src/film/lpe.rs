//! Light path expressions (LPEs): an AOV made of the light that reached the
//! camera along the paths an expression matches, as OSL, Arnold and Karma
//! write them.
//!
//! A path is a string of events, from the camera to the light: `C`, then one
//! per bounce, then where the light came from. An event is `<type scattering
//! 'label'>`:
//!
//! * type: `C` camera, `R` reflection, `T` transmission, `L` a light (the
//!   dome when reached after a bounce), `O` an emissive surface, `B` the
//!   background (what the camera sees directly where nothing is)
//! * scattering: `D` diffuse, `S` specular or glossy (`G` taken as `S`)
//! * label: `'coat'`, `'sheen'`, `'sss'` on those lobes; a light's group
//!   (`primvars:arnold:aov`, `karma:light:lpetag` or `rray:lightGroup`),
//!   else the light's own name (`'default'`: the default sun and sky)
//!
//! Rray's lobes are these events: diffuse `<RD>`, specular `<RS>`, coat
//! `<RS'coat'>`, sheen `<RS'sheen'>`, transmission `<TS>`, subsurface
//! `<TD'sss'>`.
//!
//! The expression: `.` any event, a letter (`L`, `D`) any event of that type
//! or scattering, `'label'` any event with that label, `<…>` an event by its
//! parts (`.` for any), `[…]` any of the events in it, `[^…]` any other,
//! and `*`, `+`, `?`, `{n}`, `{n,m}`, `|`, `(…)`. For example `C<RD>L` direct
//! diffuse, `C<RS[^'coat''sheen']>.*` all specular, `C.*<L.'key'>` the light
//! of the lights grouped `key`.
//!
//! Each expression is compiled to a small automaton over the events a render
//! can produce; a path carries, per expression, how its light splits among
//! the automaton's states, split exactly by each lobe's share at every
//! bounce.

use crate::geom::V3;
use std::collections::{BTreeSet, HashMap};

/// The most LPE AOVs a render takes.
pub const MAX: usize = 16;

/// An event: its type, scattering (`-` none) and label (empty: none).
#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub ty: char,
    pub sc: char,
    pub label: String,
}

impl Event {
    fn new(ty: char, sc: char, label: &str) -> Event {
        Event { ty, sc, label: label.to_string() }
    }
}

/// One part of an event in an expression: anything, or some (or all but
/// some) letters and labels.
#[derive(Clone, Debug)]
enum Pos {
    Any,
    Set { neg: bool, chars: Vec<char>, labels: Vec<String> },
}

impl Pos {
    fn matches(&self, c: Option<char>, label: Option<&str>) -> bool {
        match self {
            Pos::Any => true,
            Pos::Set { neg, chars, labels } => {
                let hit = c.is_some_and(|c| chars.contains(&c)) || label.is_some_and(|l| labels.iter().any(|x| x == l));
                hit != *neg
            }
        }
    }
}

/// What one event in an expression matches.
#[derive(Clone, Debug)]
enum M {
    Any,
    Ev { ty: Pos, sc: Pos, label: Pos },
    Set { neg: bool, items: Vec<M> },
}

impl M {
    fn matches(&self, e: &Event) -> bool {
        match self {
            M::Any => true,
            M::Ev { ty, sc, label } => {
                ty.matches(Some(e.ty), None) && sc.matches(Some(e.sc), None) && label.matches(None, Some(&e.label))
            }
            M::Set { neg, items } => items.iter().any(|m| m.matches(e)) != *neg,
        }
    }

    /// A shorthand letter: a type or a scattering.
    fn letter(c: char) -> Result<M, String> {
        let one = |c: char| Pos::Set { neg: false, chars: vec![c], labels: vec![] };
        match c {
            'C' | 'R' | 'T' | 'V' | 'L' | 'O' | 'B' => Ok(M::Ev { ty: one(c), sc: Pos::Any, label: Pos::Any }),
            'D' | 'S' | 'G' => Ok(M::Ev { ty: Pos::Any, sc: one(scattering(c)), label: Pos::Any }),
            _ => Err(format!("'{c}' is not an event (C R T V L O B, D S G)")),
        }
    }

    fn label(l: String) -> M {
        M::Ev { ty: Pos::Any, sc: Pos::Any, label: Pos::Set { neg: false, chars: vec![], labels: vec![l] } }
    }
}

/// Glossy is specular here.
fn scattering(c: char) -> char {
    if c == 'G' {
        'S'
    } else {
        c
    }
}

#[derive(Clone, Debug)]
enum Ast {
    Atom(M),
    Seq(Vec<Ast>),
    Alt(Vec<Ast>),
    Rep(Box<Ast>, usize, Option<usize>),
}

struct Parser {
    s: Vec<char>,
    i: usize,
}

impl Parser {
    fn peek(&mut self) -> Option<char> {
        while self.s.get(self.i).is_some_and(|c| c.is_whitespace()) {
            self.i += 1;
        }
        self.s.get(self.i).copied()
    }

    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, c: char) -> Result<(), String> {
        if self.eat(c) {
            Ok(())
        } else {
            Err(format!("'{c}' expected at {}", self.i))
        }
    }

    fn alt(&mut self) -> Result<Ast, String> {
        let mut alts = vec![self.seq()?];
        while self.eat('|') {
            alts.push(self.seq()?);
        }
        Ok(if alts.len() == 1 { alts.pop().unwrap() } else { Ast::Alt(alts) })
    }

    fn seq(&mut self) -> Result<Ast, String> {
        let mut items = vec![];
        while !matches!(self.peek(), None | Some('|') | Some(')')) {
            items.push(self.post()?);
        }
        Ok(Ast::Seq(items))
    }

    fn post(&mut self) -> Result<Ast, String> {
        let mut a = self.atom()?;
        loop {
            a = match self.peek() {
                Some('*') => Ast::Rep(Box::new(a), 0, None),
                Some('+') => Ast::Rep(Box::new(a), 1, None),
                Some('?') => Ast::Rep(Box::new(a), 0, Some(1)),
                Some('{') => {
                    self.i += 1;
                    let min = self.number()?;
                    let max = if self.eat(',') { if self.peek() == Some('}') { None } else { Some(self.number()?) } } else { Some(min) };
                    if self.peek() != Some('}') {
                        return Err(format!("'}}' expected at {}", self.i));
                    }
                    if max.is_some_and(|m| m < min) || min > 64 || max.is_some_and(|m| m > 64) {
                        return Err("a repeat of 0 to 64".into());
                    }
                    Ast::Rep(Box::new(a), min, max)
                }
                _ => return Ok(a),
            };
            self.i += 1;
        }
    }

    fn number(&mut self) -> Result<usize, String> {
        self.peek();
        let from = self.i;
        while self.s.get(self.i).is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        self.s[from..self.i].iter().collect::<String>().parse().map_err(|_| format!("a number expected at {from}"))
    }

    fn quoted(&mut self) -> Result<String, String> {
        self.expect('\'')?;
        let from = self.i;
        while self.s.get(self.i).is_some_and(|c| *c != '\'') {
            self.i += 1;
        }
        if self.i >= self.s.len() {
            return Err("a label's closing ' missing".into());
        }
        let l = self.s[from..self.i].iter().collect();
        self.i += 1;
        Ok(l)
    }

    fn atom(&mut self) -> Result<Ast, String> {
        match self.peek() {
            Some('(') => {
                self.i += 1;
                let a = self.alt()?;
                self.expect(')')?;
                Ok(a)
            }
            _ => Ok(Ast::Atom(self.event()?)),
        }
    }

    /// One event: `.`, a letter, a label, `<…>` or `[…]`.
    fn event(&mut self) -> Result<M, String> {
        match self.peek() {
            Some('.') => {
                self.i += 1;
                Ok(M::Any)
            }
            Some('\'') => Ok(M::label(self.quoted()?)),
            Some('<') => {
                self.i += 1;
                let mut parts = [Pos::Any, Pos::Any, Pos::Any];
                let mut k = 0;
                while !self.eat('>') {
                    if k > 2 {
                        return Err(format!("'>' expected at {}", self.i));
                    }
                    let p = self.pos()?;
                    // A label is always the third part
                    if matches!(&p, Pos::Set { chars, labels, .. } if chars.is_empty() && !labels.is_empty()) {
                        k = 2;
                    }
                    parts[k] = p;
                    k += 1;
                }
                let [ty, sc, label] = parts;
                Ok(M::Ev { ty, sc, label })
            }
            Some('[') => {
                self.i += 1;
                let neg = self.eat('^');
                let mut items = vec![];
                while !self.eat(']') {
                    if self.peek().is_none() {
                        return Err("']' missing".into());
                    }
                    items.push(self.event()?);
                }
                Ok(M::Set { neg, items })
            }
            Some(c) if c.is_ascii_alphabetic() => {
                self.i += 1;
                M::letter(c)
            }
            Some(c) => Err(format!("'{c}' unexpected at {}", self.i)),
            None => Err("an event expected at the end".into()),
        }
    }

    /// One part inside `<…>`: `.`, a letter, a label or `[…]` of them.
    fn pos(&mut self) -> Result<Pos, String> {
        match self.peek() {
            Some('.') => {
                self.i += 1;
                Ok(Pos::Any)
            }
            Some('\'') => Ok(Pos::Set { neg: false, chars: vec![], labels: vec![self.quoted()?] }),
            Some('[') => {
                self.i += 1;
                let neg = self.eat('^');
                let (mut chars, mut labels) = (vec![], vec![]);
                while !self.eat(']') {
                    match self.peek() {
                        Some('\'') => labels.push(self.quoted()?),
                        Some(c) if c.is_ascii_alphabetic() => {
                            self.i += 1;
                            chars.push(scattering(c));
                        }
                        _ => return Err(format!("a letter or label expected at {}", self.i)),
                    }
                }
                Ok(Pos::Set { neg, chars, labels })
            }
            Some(c) if c.is_ascii_alphabetic() => {
                self.i += 1;
                Ok(Pos::Set { neg: false, chars: vec![scattering(c)], labels: vec![] })
            }
            Some(c) => Err(format!("'{c}' unexpected at {}", self.i)),
            None => Err("'>' missing".into()),
        }
    }
}

/// An expression's tree, or what is wrong with it.
fn parse(expr: &str) -> Result<Ast, String> {
    let mut p = Parser { s: expr.chars().collect(), i: 0 };
    let a = p.alt()?;
    match p.peek() {
        None => Ok(a),
        Some(c) => Err(format!("'{c}' unexpected at {}", p.i)),
    }
}

/// Whether `expr` is a light path expression Rray reads, and if not, why.
pub fn check(expr: &str) -> Result<(), String> {
    parse(expr).map(|_| ())
}

/// A Thompson automaton: per state, empty moves and one event move.
#[derive(Default)]
struct Nfa {
    eps: Vec<Vec<usize>>,
    edge: Vec<Option<(M, usize)>>,
}

impl Nfa {
    fn state(&mut self) -> usize {
        self.eps.push(vec![]);
        self.edge.push(None);
        self.eps.len() - 1
    }

    /// `a`'s states: (start, end).
    fn build(&mut self, a: &Ast) -> (usize, usize) {
        match a {
            Ast::Atom(m) => {
                let (s, e) = (self.state(), self.state());
                self.edge[s] = Some((m.clone(), e));
                (s, e)
            }
            Ast::Seq(items) => {
                let s = self.state();
                let mut end = s;
                for it in items {
                    let (a, b) = self.build(it);
                    self.eps[end].push(a);
                    end = b;
                }
                (s, end)
            }
            Ast::Alt(alts) => {
                let (s, e) = (self.state(), self.state());
                for it in alts {
                    let (a, b) = self.build(it);
                    self.eps[s].push(a);
                    self.eps[b].push(e);
                }
                (s, e)
            }
            Ast::Rep(x, min, max) => {
                let s = self.state();
                let mut end = s;
                for _ in 0..*min {
                    let (a, b) = self.build(x);
                    self.eps[end].push(a);
                    end = b;
                }
                match max {
                    None => {
                        let (a, b) = self.build(x);
                        let e = self.state();
                        self.eps[end].push(a);
                        self.eps[end].push(e);
                        self.eps[b].push(a);
                        self.eps[b].push(e);
                        (s, e)
                    }
                    Some(max) => {
                        let e = self.state();
                        for _ in *min..*max {
                            let (a, b) = self.build(x);
                            self.eps[end].push(a);
                            self.eps[end].push(e);
                            end = b;
                        }
                        self.eps[end].push(e);
                        (s, e)
                    }
                }
            }
        }
    }

    fn closure(&self, set: &mut BTreeSet<usize>) {
        let mut stack: Vec<usize> = set.iter().copied().collect();
        while let Some(q) = stack.pop() {
            for &n in &self.eps[q] {
                if set.insert(n) {
                    stack.push(n);
                }
            }
        }
    }
}

/// The events a render can produce, by index: the camera, Rray's six lobes
/// (in [`crate::film::aov::SHADING`]'s order), emission, background, then
/// a light per group.
#[derive(Clone, Debug)]
pub struct Alphabet {
    events: Vec<Event>,
}

/// The camera's event.
pub const CAMERA: u16 = 0;
/// The lobes' events, in `SHADING` order.
pub const LOBES: [u16; 6] = [1, 2, 3, 4, 5, 6];
/// An emissive surface's event.
pub const EMISSION: u16 = 7;
/// The background's event.
pub const BACKGROUND: u16 = 8;

impl Alphabet {
    /// With the scene's light groups (`group` of each light: their order).
    pub fn new(groups: &[String]) -> Alphabet {
        let mut events = vec![
            Event::new('C', '-', ""),
            Event::new('R', 'D', ""),
            Event::new('R', 'S', ""),
            Event::new('T', 'S', ""),
            Event::new('T', 'D', "sss"),
            Event::new('R', 'S', "coat"),
            Event::new('R', 'S', "sheen"),
            Event::new('O', '-', "default"),
            Event::new('B', '-', ""),
        ];
        events.extend(groups.iter().map(|g| Event::new('L', '-', g)));
        Alphabet { events }
    }

    /// The light event of light group `g`.
    pub fn light(&self, g: u16) -> u16 {
        9 + g
    }
}

/// A compiled expression: per state and event, the next state; 0 matches
/// nothing more.
#[derive(Clone, Debug)]
pub struct Dfa {
    n: usize,
    next: Vec<u16>,
    accept: Vec<bool>,
    start: u16,
}

impl Dfa {
    /// `expr` over `alphabet`; an expression that is wrong matches nothing.
    pub fn compile(expr: &str, alphabet: &Alphabet) -> Result<Dfa, String> {
        let ast = parse(expr)?;
        let mut nfa = Nfa::default();
        let (s, e) = nfa.build(&ast);
        let n = alphabet.events.len();
        let mut ids: HashMap<BTreeSet<usize>, u16> = HashMap::new();
        let mut sets: Vec<BTreeSet<usize>> = vec![BTreeSet::new()];
        ids.insert(BTreeSet::new(), 0);
        let mut start = BTreeSet::from([s]);
        nfa.closure(&mut start);
        ids.insert(start.clone(), 1);
        sets.push(start);
        let mut next = vec![0u16; 2 * n];
        let mut k = 1;
        while k < sets.len() {
            for (si, ev) in alphabet.events.iter().enumerate() {
                let mut to = BTreeSet::new();
                for &q in &sets[k] {
                    if let Some((m, t)) = &nfa.edge[q] {
                        if m.matches(ev) {
                            to.insert(*t);
                        }
                    }
                }
                nfa.closure(&mut to);
                let id = match ids.get(&to) {
                    Some(id) => *id,
                    None => {
                        if sets.len() >= 4096 {
                            return Err("too complex (over 4096 states)".into());
                        }
                        let id = sets.len() as u16;
                        ids.insert(to.clone(), id);
                        sets.push(to);
                        next.extend(std::iter::repeat_n(0, n));
                        id
                    }
                };
                next[k * n + si] = id;
            }
            k += 1;
        }
        let accept = sets.iter().map(|s| s.contains(&e)).collect();
        Ok(Dfa { n, next, accept, start: 1 })
    }

    /// Matches nothing.
    pub fn none(alphabet: &Alphabet) -> Dfa {
        let n = alphabet.events.len();
        Dfa { n, next: vec![0; 2 * n], accept: vec![false; 2], start: 0 }
    }

    #[inline]
    pub fn step(&self, state: u16, event: u16) -> u16 {
        self.next[state as usize * self.n + event as usize]
    }

    #[inline]
    pub fn accepts(&self, state: u16) -> bool {
        self.accept[state as usize]
    }

    /// Whether the whole path `events` matches.
    pub fn matches(&self, events: &[u16]) -> bool {
        self.accepts(events.iter().fold(self.start, |s, e| self.step(s, *e)))
    }
}

/// The render's LPE AOVs, compiled.
#[derive(Clone, Debug)]
pub struct LpeSet {
    pub alphabet: Alphabet,
    pub dfas: Vec<Dfa>,
}

impl LpeSet {
    /// `exprs` over the scene's light `groups` (an expression that is wrong
    /// matches nothing: see [`check`]).
    pub fn new(exprs: &[String], groups: &[String]) -> LpeSet {
        // `default` always there: lights with no group, the sun
        let fallback = ["default".to_string()];
        let alphabet = Alphabet::new(if groups.is_empty() { &fallback } else { groups });
        let dfas = exprs.iter().take(MAX).map(|e| Dfa::compile(e, &alphabet).unwrap_or_else(|_| Dfa::none(&alphabet))).collect();
        LpeSet { alphabet, dfas }
    }

    /// A camera path's start: the camera's event taken.
    pub fn start(&self) -> LpePath {
        let mut p = LpePath { at: Vec::with_capacity(self.dfas.len() * 2), spare: Vec::new() };
        for (i, d) in self.dfas.iter().enumerate() {
            let s = d.step(d.start, CAMERA);
            if s != 0 {
                p.at.push((i as u16, s, V3::repeat(1.0)));
            }
        }
        p
    }
}

/// Where a path stands in each expression: (expression, state, the share of
/// the path's light per channel).
#[derive(Clone, Debug, Default)]
pub struct LpePath {
    at: Vec<(u16, u16, V3)>,
    spare: Vec<(u16, u16, V3)>,
}

impl LpePath {
    /// Light `c` (already in the path's throughput) arriving by `event` (a
    /// light, emission, the background): into `out` of the expressions it
    /// ends.
    pub fn light(&self, set: &LpeSet, event: u16, c: V3, out: &mut [V3]) {
        for &(i, s, w) in &self.at {
            let d = &set.dfas[i as usize];
            if d.accepts(d.step(s, event)) {
                out[i as usize] += c.component_mul(&w);
            }
        }
    }

    /// Light sampled at this vertex: `by[g][k]` the light of group `g` by
    /// lobe `k` (in `SHADING` order; the path's throughput not in), `scale`
    /// the throughput.
    pub fn sampled(&self, set: &LpeSet, by: &[[V3; 7]], scale: V3, out: &mut [V3]) {
        for &(i, s, w) in &self.at {
            let d = &set.dfas[i as usize];
            let ws = scale.component_mul(&w);
            for (k, lobe) in LOBES.iter().enumerate() {
                let s1 = d.step(s, *lobe);
                if s1 == 0 {
                    continue;
                }
                for (g, parts) in by.iter().enumerate() {
                    if parts[k].max() > 0.0 && d.accepts(d.step(s1, set.alphabet.light(g as u16))) {
                        out[i as usize] += parts[k].component_mul(&ws);
                    }
                }
            }
        }
    }

    /// Light sampled with no event of its own (after a subsurface walk, the
    /// walk's event taken): `by[g]` the light of group `g`.
    pub fn sampled_here(&self, set: &LpeSet, by: &[[V3; 7]], scale: V3, out: &mut [V3]) {
        for &(i, s, w) in &self.at {
            let d = &set.dfas[i as usize];
            let ws = scale.component_mul(&w);
            for (g, parts) in by.iter().enumerate() {
                let total = parts[..6].iter().fold(V3::zeros(), |t, p| t + p);
                if total.max() > 0.0 && d.accepts(d.step(s, set.alphabet.light(g as u16))) {
                    out[i as usize] += total.component_mul(&ws);
                }
            }
        }
    }

    /// A bounce: the path's light split among the lobes by `shares` (per
    /// channel, adding up to 1), each lobe's event taken.
    pub fn bounce(&mut self, set: &LpeSet, shares: &[V3; 6]) {
        self.spare.clear();
        for &(i, s, w) in &self.at {
            let d = &set.dfas[i as usize];
            for (k, lobe) in LOBES.iter().enumerate() {
                if shares[k].max() <= 0.0 {
                    continue;
                }
                let s1 = d.step(s, *lobe);
                if s1 == 0 {
                    continue;
                }
                let add = w.component_mul(&shares[k]);
                match self.spare.iter_mut().find(|e| e.0 == i && e.1 == s1) {
                    Some(e) => e.2 += add,
                    None => self.spare.push((i, s1, add)),
                }
            }
        }
        std::mem::swap(&mut self.at, &mut self.spare);
    }

    /// Nothing more to match: no expression can end here or after.
    pub fn is_done(&self) -> bool {
        self.at.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(exprs: &[&str]) -> LpeSet {
        LpeSet::new(&exprs.iter().map(|e| e.to_string()).collect::<Vec<_>>(), &["default".into(), "key".into()])
    }

    const D: u16 = LOBES[0];
    const SPEC: u16 = LOBES[1];
    const TR: u16 = LOBES[2];
    const SSS: u16 = LOBES[3];
    const COAT: u16 = LOBES[4];

    #[test]
    fn arnold_built_ins_match_as_arnold_has_them() {
        let s = set(&["C<RD>.*", "C<RS[^'coat''sheen']>.*", "C<RS'coat'>.*", "C<TD>.*", "C[LO]", "CB", "C<RD>L", "C.*<L.'key'>"]);
        let l0 = s.alphabet.light(0);
        let key = s.alphabet.light(1);
        let m = |k: usize, ev: &[u16]| s.dfas[k].matches(ev);
        // diffuse: from a diffuse first bounce, whatever follows
        assert!(m(0, &[CAMERA, D, l0]) && m(0, &[CAMERA, D, SPEC, l0]) && !m(0, &[CAMERA, SPEC, l0]));
        // specular, not the coat's
        assert!(m(1, &[CAMERA, SPEC, D, l0]) && !m(1, &[CAMERA, COAT, l0]) && !m(1, &[CAMERA, D, l0]));
        assert!(m(2, &[CAMERA, COAT, l0]) && !m(2, &[CAMERA, SPEC, l0]));
        assert!(m(3, &[CAMERA, SSS, l0]) && !m(3, &[CAMERA, TR, l0]));
        assert!(m(4, &[CAMERA, l0]) && m(4, &[CAMERA, EMISSION]) && !m(4, &[CAMERA, BACKGROUND]));
        assert!(m(5, &[CAMERA, BACKGROUND]));
        assert!(m(6, &[CAMERA, D, l0]) && !m(6, &[CAMERA, D, D, l0]));
        assert!(m(7, &[CAMERA, D, SPEC, key]) && !m(7, &[CAMERA, D, l0]));
    }

    #[test]
    fn shorthand_repeats_and_alternatives() {
        let s = set(&["CD+L", "C(D|S){2}L", "C[^D]*L", "CS?DL", "C'coat'.*"]);
        let l = s.alphabet.light(0);
        let m = |k: usize, ev: &[u16]| s.dfas[k].matches(ev);
        assert!(m(0, &[CAMERA, D, SSS, l]) && !m(0, &[CAMERA, l]) && !m(0, &[CAMERA, SPEC, l]));
        assert!(m(1, &[CAMERA, D, SPEC, l]) && !m(1, &[CAMERA, D, l]) && !m(1, &[CAMERA, D, D, D, l]));
        assert!(m(2, &[CAMERA, SPEC, TR, l]) && !m(2, &[CAMERA, SPEC, D, l]));
        assert!(m(3, &[CAMERA, D, l]) && m(3, &[CAMERA, COAT, D, l]) && !m(3, &[CAMERA, SPEC, SPEC, D, l]));
        assert!(m(4, &[CAMERA, COAT, D, l]) && !m(4, &[CAMERA, SPEC, l]));
    }

    #[test]
    fn wrong_expressions_say_why() {
        for e in ["C<RD", "C[D", "C(DL", "CXL", "CD{3,1}L", "C'coat"] {
            assert!(check(e).is_err(), "{e}");
        }
        assert!(check("C<RS[^'coat''sheen']>.*").is_ok());
    }

    #[test]
    fn a_path_splits_by_lobe_and_adds_up() {
        let s = set(&["C<RD>.*", "C<RS>.*", "C.*"]);
        let mut p = s.start();
        p.bounce(&s, &[V3::repeat(0.25), V3::repeat(0.75), V3::zeros(), V3::zeros(), V3::zeros(), V3::zeros()]);
        p.bounce(&s, &[V3::repeat(1.0), V3::zeros(), V3::zeros(), V3::zeros(), V3::zeros(), V3::zeros()]);
        let mut out = [V3::zeros(); 3];
        p.light(&s, s.alphabet.light(0), V3::repeat(2.0), &mut out);
        assert!((out[0].x - 0.5).abs() < 1e-6 && (out[1].x - 1.5).abs() < 1e-6 && (out[2].x - 2.0).abs() < 1e-6);
    }
}
