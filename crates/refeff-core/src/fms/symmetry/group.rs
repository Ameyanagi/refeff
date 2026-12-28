//! Symmetries of the finite cluster with its actual cutoff and damping.
use super::{FmsAtom, INVERT, S, SWAP_Z, X, Y};
use crate::fms::fms_atom_distance_squared;
use ndarray::ArrayView2;

// The invariant sites form the core. Operations fix exterior indices only
// as placeholders: the basis never includes these sites.
pub(super) struct PointGroup {
    pub(super) operations: Vec<usize>,
    pub(super) group: Vec<Vec<usize>>,
    pub(super) outside: Vec<bool>,
    pub(super) d2d: bool,
    pub(super) swap: Option<Vec<usize>>,
}

impl PointGroup {
    pub(super) fn apply(op: usize, [mut x, mut y, mut z]: [f32; 3]) -> [f32; 3] {
        if op & X != 0 {
            y = -y;
            z = -z;
        }
        if op & Y != 0 {
            x = -x;
            z = -z;
        }
        if op & S != 0 {
            std::mem::swap(&mut x, &mut y);
        }
        if op & INVERT != 0 {
            x = -x;
            y = -y;
            z = -z;
        }
        if op == SWAP_Z {
            std::mem::swap(&mut x, &mut z);
        }
        [x, y, z]
    }

    pub(super) fn tolerance(atoms: &[FmsAtom]) -> f32 {
        atoms
            .iter()
            .flat_map(|atom| atom.position)
            .map(f32::abs)
            .fold(0., f32::max)
            * (4. * f32::EPSILON)
    }

    pub(super) fn find(
        atoms: &[FmsAtom],
        offsets: &[usize],
        cutoff: f32,
        damping: Option<ArrayView2<'_, f32>>,
    ) -> Option<Self> {
        let n = *offsets.last()?;
        // Subtracting the center after narrowing to f32 can change the last
        // few bits. Require a unique bijection, the same channel counts,
        // and identical damping and direct-cutoff decisions.
        let tolerance = Self::tolerance(atoms);
        let cutoff2 = cutoff * cutoff;
        let inside = |i: usize, j: usize| {
            fms_atom_distance_squared(atoms[i].position, atoms[j].position) <= cutoff2
        };
        let image = |op: usize, a: usize, origin: [f32; 3]| -> Option<usize> {
            let [cx, cy, cz] = origin;
            let [x, y, z] = atoms[a].position;
            let [x, y, z] = Self::apply(op, [x - cx, y - cy, z - cz]);
            let mut matches = atoms.iter().enumerate().filter(|(_, other)| {
                let [u, v, w] = other.position;
                (x - (u - cx)).abs() <= tolerance
                    && (y - (v - cy)).abs() <= tolerance
                    && (z - (w - cz)).abs() <= tolerance
            });
            let (b, _) = matches.next()?;
            (matches.next().is_none() && offsets[a + 1] - offsets[a] == offsets[b + 1] - offsets[b])
                .then_some(b)
        };
        let permutation = |op: usize, origin, outside: &[bool]| -> Option<Vec<usize>> {
            let mut mapping = Vec::with_capacity(atoms.len());
            let mut used = vec![false; atoms.len()];
            for a in 0..atoms.len() {
                if outside[a] {
                    mapping.push(a);
                    continue;
                }
                let b = image(op, a, origin)?;
                if outside[b] || used[b] {
                    return None;
                }
                used[b] = true;
                mapping.push(b);
                if op != 0 {
                    for (j, &k) in mapping.iter().enumerate() {
                        if outside[j] {
                            continue;
                        }
                        if damping.is_some_and(|msd| {
                            msd[(a, j)] != msd[(b, k)] || msd[(j, a)] != msd[(k, b)]
                        }) || inside(a, j) != inside(b, k)
                        {
                            return None;
                        }
                    }
                }
            }
            Some(mapping)
        };
        let mappings = |origin, outside: &[bool]| {
            (0..2 * INVERT)
                .map(|op| permutation(op, origin, outside))
                .collect::<Vec<_>>()
        };
        let mut origin = [0.; 3];
        let mut outside = vec![false; atoms.len()];
        let mut images = mappings(origin, &outside);
        if images[..INVERT].iter().any(Option::is_none) {
            // Lower symmetry: the coordinate sign flips commute, as do
            // x/y interchange, a half-turn about z and inversion. Choose
            // the larger surviving subgroup. Index bits must compose by
            // XOR so that the character projection below is valid.
            let mut best = Vec::new();
            for diagonal in [false, true] {
                let subgroup = (0..2 * INVERT)
                    .filter(|&op| images[op].is_some())
                    .filter(|&op| {
                        if diagonal {
                            (op & X != 0) == (op & Y != 0)
                        } else {
                            op & S == 0
                        }
                    })
                    .collect::<Vec<_>>();
                let size = subgroup.len();
                if size > best.len()
                    && size.is_power_of_two()
                    && (0..size)
                        .all(|i| (0..size).all(|j| subgroup[i ^ j] == subgroup[i] ^ subgroup[j]))
                {
                    best = subgroup;
                }
            }
            // A two-element group needs two LU blocks of about n/2 each.
            // A D2d core has blocks of about n/4 or smaller, but each
            // exterior state needs another solve in every space plus a
            // dense border update. Prefer it only for a thin boundary.
            let (limit, attempts) = match best.len() {
                0 | 1 => (n / 5, 2),
                2 if n >= 384 => (n / 20, 1),
                _ => (0, 0),
            };
            let mut found = false;
            // A displaced center can shift YPREP's origin. If there is
            // no complete subgroup, try the coordinate medians as well.
            // All distances and the actual FEFF propagator stay untouched.
            for attempt in 0..attempts {
                let mut candidate = [0.; 3];
                if attempt != 0 {
                    for (axis, value) in candidate.iter_mut().enumerate() {
                        let mut coords: Vec<_> = atoms.iter().map(|a| a.position[axis]).collect();
                        *value = *coords
                            .select_nth_unstable_by(atoms.len() / 2, f32::total_cmp)
                            .1;
                    }
                    if candidate == origin {
                        break;
                    }
                }
                let mut removed = 0;
                for (a, flag) in outside.iter_mut().enumerate() {
                    *flag = (0..INVERT).any(|op| image(op, a, candidate).is_none());
                    if *flag {
                        removed += offsets[a + 1] - offsets[a];
                        if removed > limit {
                            break;
                        }
                    }
                }
                if removed > limit || (removed == 0 && attempt == 0) {
                    continue;
                }
                let core = mappings(candidate, &outside);
                if core[..INVERT].iter().any(Option::is_none) {
                    continue;
                }
                // Avoid trading a complete subgroup for a host with
                // widespread potential changes. Count all mixed orbits
                // as an upper bound on the number of defect channels.
                if best.len() == 2 {
                    let mixed = atoms
                        .iter()
                        .enumerate()
                        .filter(|&(a, atom)| {
                            core.iter()
                                .flatten()
                                .any(|op| atoms[op[a]].potential != atom.potential)
                        })
                        .map(|(a, _)| offsets[a + 1] - offsets[a])
                        .sum::<usize>();
                    if mixed > n / 8 {
                        break;
                    }
                }
                origin = candidate;
                images = core;
                found = true;
                break;
            }
            if !found {
                if best.len() < 2 {
                    return None;
                }
                outside.fill(false);
                let group = best
                    .iter()
                    .map(|&op| images[op].take())
                    .collect::<Option<_>>()?;
                return Some(Self {
                    operations: best,
                    group,
                    outside,
                    d2d: false,
                    swap: None,
                });
            }
        }
        let size = if images[INVERT..].iter().all(Option::is_some) {
            2 * INVERT
        } else {
            INVERT
        };
        let group = images.into_iter().take(size).collect::<Option<_>>()?;
        // Rotating extra right-hand sides pays off for blocks of ~48 states.
        let swap = (2 * n >= 48 * size)
            .then(|| permutation(SWAP_Z, origin, &outside))
            .flatten();
        Some(Self {
            operations: (0..size).collect(),
            group,
            outside,
            d2d: true,
            swap,
        })
    }
}
