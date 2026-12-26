//! Prefix-sharing teacher forcing for causal, revision and ILME scores. Tree indices
//! are local to one bounded submission group; siblings never see each other.
use crate::{context::*, tokenizer::WhisperTokenizer, weights::Tensor, *};
use std::{collections::HashMap, sync::Arc};

#[derive(Default)]
struct Tree {
    nodes: Vec<[u32; 2]>,
    ancestors: Vec<u32>,
    targets: Vec<[u32; 16]>,
    parents: Vec<u32>,
    children: HashMap<(u32, u32), (u32, usize)>,
    paths: Vec<Vec<usize>>,
    stride: usize,
}
impl Tree {
    fn append(&mut self, token: u32, parent: u32, pos: usize) -> u32 {
        let row = self.nodes.len();
        self.nodes.push([token, pos as u32]);
        self.targets.push([0; 16]);
        let start = row * self.stride;
        self.ancestors.resize(start + self.stride, 0);
        if pos > 0 {
            let src = parent as usize * self.stride;
            self.ancestors.copy_within(src..src + pos, start);
        }
        self.ancestors[start + pos] = row as u32;
        row as u32
    }
    fn edge(&mut self, parent: u32, token: u32) -> Result<usize> {
        let index = self.parents.len();
        let slot = self.targets[parent as usize]
            .iter_mut()
            .find(|v| **v == 0)
            .ok_or_else(|| invalid("Too many teacher branches"))?;
        if index >= 65535 {
            return Err(invalid("Teacher edge overflow"));
        }
        *slot = ((index as u32 + 1) << 16) | token;
        self.parents.push(parent);
        Ok(index)
    }
    fn needed(&self, mut prev: u32, path: &[i32]) -> usize {
        for (j, &token) in path.iter().enumerate() {
            let Some(&(child, _)) = self.children.get(&(prev, token as u32)) else {
                return path.len() - j;
            };
            prev = child;
        }
        0
    }
}
pub(crate) struct Teacher {
    pub count: u32,
    stride: u32,
    prefix: u32,
    nodes: Buffer,
    ancestors: Buffer,
    targets: Buffer,
    parents: Buffer,
    selected: Buffer,
    tiles: Buffer,
    paths: Vec<Vec<usize>>,
}
impl Teacher {
    pub fn build(
        gpu: &Arc<Device>,
        paths: &[Vec<i32>],
        tok: &WhisperTokenizer,
        cache: u32,
    ) -> Result<Self> {
        let prefix = tok.prefix.len();
        if paths.is_empty() || paths.len() > 16 || tok.mask.len() > 65536 {
            return Err(invalid("Invalid teacher dimensions"));
        }
        let longest = paths.iter().map(Vec::len).max().unwrap();
        if longest > cache as usize - prefix {
            return Err(invalid("Teacher path exceeds context"));
        }
        let max_rows = (prefix + longest).max(cache.min(128) as usize);
        let mut tree = Tree {
            stride: cache as usize,
            ..Default::default()
        };
        for (pos, &token) in tok.prefix.iter().enumerate() {
            tree.append(token as u32, pos.saturating_sub(1) as u32, pos);
        }
        for path in paths {
            let mut prev = prefix as u32 - 1;
            if tree.nodes.len() + tree.needed(prev, path) > max_rows {
                break;
            }
            let mut edges = Vec::with_capacity(path.len() + 1);
            for (j, &id) in path.iter().enumerate() {
                let token = id as u32;
                if token >= tok.eos || tok.mask[id as usize] & if j == 0 { 2 } else { 1 } == 0 {
                    return Err(invalid("Suppressed teacher edge"));
                }
                let key = (prev, token);
                let (child, edge) = if let Some(&pair) = tree.children.get(&key) {
                    pair
                } else {
                    let pair = (
                        tree.append(token, prev, prefix + j),
                        tree.edge(prev, token)?,
                    );
                    tree.children.insert(key, pair);
                    pair
                };
                prev = child;
                edges.push(edge);
            }
            edges.push(tree.edge(prev, tok.eos)?);
            tree.paths.push(edges);
        }
        let count = tree.nodes.len() as u32;
        Ok(Self {
            count,
            stride: cache,
            prefix: prefix as u32,
            nodes: gpu.upload(tree.nodes.as_flattened())?,
            ancestors: gpu.upload(&tree.ancestors)?,
            targets: gpu.upload(tree.targets.as_flattened())?,
            parents: gpu.upload(&tree.parents)?,
            selected: gpu.host(tree.parents.len() as u64)?,
            tiles: gpu.floats(2 * count * (tok.mask.len() as u32).div_ceil(32))?,
            paths: tree.paths,
        })
    }
    pub fn embed(&self, b: &mut Batch<'_>, v: &Tensor, pos: &Buffer, out: &Buffer) -> Result<()> {
        for s in &v.shards {
            b.dispatch(
                k("turn_search", 3).bits(v.spec.bits),
                bind![&s.buf, &self.nodes, None, None, pos, out],
                &[
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    v.spec.cols,
                    0,
                    0,
                    0,
                    s.first,
                    s.rows,
                ],
                [v.spec.cols.div_ceil(32), self.count, 1],
            )?;
        }
        Ok(())
    }
    pub fn attend(
        &self,
        b: &mut Batch<'_>,
        d: u32,
        heads: u32,
        qkv: &Buffer,
        norm: &Buffer,
    ) -> Result<()> {
        b.dispatch(
            k("turn_search", 4),
            bind![qkv, &self.nodes, &self.ancestors, None, None, norm],
            &[0, 0, 0, 0, 0, self.stride, 0, 0, d, 0, 0, d / heads],
            [heads, self.count, 1],
        )
    }
    pub fn project(
        &self,
        b: &mut Batch<'_>,
        v: &Tensor,
        x: &Buffer,
        mask: &Buffer,
        eos: u32,
    ) -> Result<()> {
        let mut push = [
            v.spec.rows,
            eos,
            0,
            v.spec.rows.div_ceil(32),
            self.prefix,
            0,
            0,
            0,
            v.spec.cols,
            0,
            0,
            0,
            0,
            0,
            self.count,
            0,
        ];
        // Each shader workgroup projects four consecutive tree nodes.
        const NODES_PER_SLICE: u32 = 16;
        for start in (0..self.count).step_by(NODES_PER_SLICE as usize) {
            if start > 0 {
                b.split()?;
            }
            push[15] = start;
            let groups = (self.count - start).min(NODES_PER_SLICE).div_ceil(4);
            for s in &v.shards {
                push[12] = s.first;
                push[13] = s.rows;
                b.dispatch(
                    k("turn_search", 5).bits(v.spec.bits),
                    bind![
                        &s.buf,
                        mask,
                        &self.tiles,
                        None,
                        x,
                        &self.selected,
                        &self.targets
                    ],
                    &push,
                    [s.rows.div_ceil(32), groups, 1],
                )?;
            }
        }
        b.dispatch(
            k("turn_search", 6),
            bind![
                None,
                None,
                &self.tiles,
                None,
                None,
                &self.selected,
                &self.parents
            ],
            &push,
            [(self.parents.size() / 4) as u32, 1, 1],
        )
    }
    pub fn results(&self) -> Result<Vec<f64>> {
        let values = self
            .selected
            .read::<f32>((self.selected.size() / 4) as usize, 0)?;
        self.paths
            .iter()
            .map(|path| {
                let sum = path.iter().map(|&i| f64::from(values[i])).sum::<f64>();
                if sum.is_finite() {
                    Ok(sum)
                } else {
                    Err(backend("Nonfinite teacher score"))
                }
            })
            .collect()
    }
}
