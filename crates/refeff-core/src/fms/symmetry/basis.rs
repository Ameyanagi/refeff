//! Build the independent invariant spaces and sparse source projections.
use super::{
    AuxiliaryEntry, Basis, Block, C, Column, CompactLu, FmsAtom, I, INVERT, ONE, PointGroup, S,
    SymmetryPlan, X, Y,
};
use crate::fms::{FmsDriverSetup, FmsRealSpacePlan};

impl SymmetryPlan {
    pub(in crate::fms) fn new(plan: &FmsRealSpacePlan<'_>) -> Option<Self> {
        let setup = &plan.setup;
        let states = &setup.state_kets.states;
        let n = states.len();
        // For small clusters basis transforms cost more than dense LU.
        if n < 128 {
            return None;
        }
        let layout = CompactLu::new(plan)?;
        let atoms = plan.atoms.as_ref();
        if plan.mean_square_displacements.dim() != (atoms.len(), atoms.len()) {
            return None;
        }
        let mut offsets = vec![0];
        for atom in atoms {
            offsets
                .push(offsets.last()? + (setup.potential_lmax[atom.potential as usize] + 1).pow(2));
        }
        let symmetry = PointGroup::find(
            atoms,
            &offsets,
            plan.direct_cutoff,
            Some(plan.mean_square_displacements.view()),
        )?;
        if n >= 384
            && (symmetry.operations.len() == 2 || symmetry.outside.contains(&true))
            && let Some(result) = Self::complete(plan, &offsets, &layout)
        {
            return Some(result);
        }
        Self::build(setup, atoms, &offsets, symmetry, atoms.len(), layout)
    }

    // Complete a sparse set of missing orbit images in the basis alone.
    // Adding sites with T=0 leaves the physical top block of I - G0 T
    // unchanged. None of the physical coordinates or couplings are replaced.
    fn complete(
        plan: &FmsRealSpacePlan<'_>,
        offsets: &[usize],
        layout: &CompactLu,
    ) -> Option<Self> {
        if plan.mean_square_displacements.iter().any(|&x| x != 0.) {
            return None;
        }
        let count = plan.atoms.len();
        let mut atoms = plan.atoms.to_vec();
        let mut setup = plan.setup.clone();
        let mut offsets = offsets.to_vec();
        let physical = *offsets.last()?;
        let tolerance = PointGroup::tolerance(&atoms);
        for (i, atom) in plan.atoms.iter().enumerate() {
            for op in 1..INVERT {
                let position = PointGroup::apply(op, atom.position);
                if atoms.iter().any(|a| {
                    (0..3).all(|axis| (a.position[axis] - position[axis]).abs() <= tolerance)
                }) {
                    continue;
                }
                let length = offsets[i + 1] - offsets[i];
                if setup.state_kets.states.len() + length - physical > physical / 8 {
                    return None;
                }
                atoms.push(FmsAtom {
                    position,
                    potential: atom.potential,
                });
                for state in &plan.setup.state_kets.states[offsets[i]..offsets[i + 1]] {
                    let mut state = *state;
                    state.atom = atoms.len();
                    setup.state_kets.states.push(state);
                }
                offsets.push(setup.state_kets.states.len());
            }
        }
        if atoms.len() == count {
            return None;
        }
        let group = PointGroup::find(&atoms, &offsets, plan.direct_cutoff, None)?;
        if !group.d2d || group.outside.contains(&true) {
            return None;
        }
        // Below half occupancy the extra columns rarely pay off and
        // the half-turn subspaces can lose all their physical seeds.
        for i in count..atoms.len() {
            let occupied = group.group[..INVERT]
                .iter()
                .filter(|op| op[i] < count)
                .count();
            if occupied < INVERT / 2 {
                return None;
            }
        }
        Self::build(&setup, &atoms, &offsets, group, count, layout.clone())
    }

    fn build(
        setup: &FmsDriverSetup,
        atoms: &[FmsAtom],
        offsets: &[usize],
        symmetry: PointGroup,
        physical_atoms: usize,
        layout: CompactLu,
    ) -> Option<Self> {
        let states = &setup.state_kets.states;
        let n = states.len();
        let physical = offsets[physical_atoms];
        let PointGroup {
            operations,
            group,
            outside,
            d2d,
            swap,
        } = symmetry;
        // On each orbit choose the most frequent potential as the reference.
        // Keep all exceptions explicitly for the small Dyson solve below.
        let mut host_potential = Vec::with_capacity(atoms.len());
        let mut host = Vec::with_capacity(n);
        let mut defects = Vec::new();
        for (a, atom) in atoms.iter().enumerate() {
            let b = group
                .iter()
                .map(|op| op[a])
                .filter(|&b| b < physical_atoms)
                .max_by_key(|&b| {
                    let count = group
                        .iter()
                        .filter(|op| {
                            op[a] < physical_atoms && atoms[op[a]].potential == atoms[b].potential
                        })
                        .count();
                    (count, atoms[b].potential)
                })?;
            if a >= physical_atoms || atoms[b].potential != atom.potential {
                defects.extend(offsets[a]..offsets[a + 1]);
            }
            host_potential.push(atoms[b].potential);
            host.extend(offsets[b]..offsets[b + 1]);
        }
        // A widespread potential change negates the cost reduction.
        if defects.len() > n / 8 {
            return None;
        }
        let core_defects = defects.len();
        for (i, &excluded) in outside.iter().enumerate() {
            if excluded {
                defects.extend(offsets[i]..offsets[i + 1]);
            }
        }
        if defects.len() > n / 5 {
            return None;
        }
        let exterior_count = defects.len() - core_defects;
        // A defect can itself be one of the requested sites. Keep both
        // destinations so the Dyson update can use the same packed layout.
        let mut destinations = vec![Vec::new(); n];
        for (j, &k) in layout.columns.iter().chain(&defects).enumerate() {
            destinations[k].push(j);
        }

        // With ROTXAN's exp(-i*m*phi) bra convention each D2d operation is
        // monomial. X,Y,S send m to -m, with factors (-1)^l, (-1)^(l+m),
        // and (-i)^m respectively. Inversion contributes (-1)^l.
        let transform = |index: usize, k: usize| {
            let op = operations[index];
            let state = states[k];
            let a = state.atom - 1;
            let l = state.angular_momentum as isize;
            let mut m = state.magnetic;
            let mut phase = 0;
            if op & X != 0 {
                phase += 2 * l;
                m = -m;
            }
            if op & Y != 0 {
                phase += 2 * (l + m);
                m = -m;
            }
            if op & S != 0 {
                phase -= m;
                m = -m;
            }
            if op & INVERT != 0 {
                phase += 2 * l;
            }
            (
                offsets[group[index][a]] + (l * l + l + m) as usize,
                [ONE, I, -ONE, -I][phase.rem_euclid(4) as usize],
            )
        };
        // In a cubic or tetrahedral cluster the three nontrivial
        // half-turn eigenspaces are equivalent. U swaps the x and z
        // axes, i.e. a reflection x -> -x followed by Ry(pi/2).
        let swap = swap.filter(|image| {
            image
                .iter()
                .enumerate()
                .all(|(a, &b)| host_potential[a] == host_potential[b])
        });
        let mut rotation = Vec::new();
        if swap.is_some() {
            for l in 0..=*setup.potential_lmax.iter().max()? as i32 {
                for m in -l..=l {
                    let mut row = Vec::new();
                    for mp in -l..=l {
                        let weight =
                            crate::wigner_rotation(std::f64::consts::FRAC_PI_2, l, mp, -m, 1)
                                .ok()?;
                        row.push(((l * l + l + mp) as usize, weight as f32));
                    }
                    rotation.push(row);
                }
            }
        }
        // Under the two axis swaps the half-turn invariant subspace
        // decomposes into A1, A2 and E. A2 is alternating in x,y,z.
        // On a body diagonal its polynomial must contain (x-y)(y-z)(z-x),
        // so s,p,d sources cannot excite A2. At the center it must also
        // survive both half turns, which rules out that cubic for f states.
        // All defect sources must pass the same stabilizer test.
        // On smaller clusters forming the extra image costs as much as
        // factoring the short odd block directly.
        let share_e = n >= 384
            && exterior_count == 0
            && swap.as_ref().is_some_and(|image| {
                layout.columns.iter().chain(&defects).all(|&k| {
                    let state = states[k];
                    let a = state.atom - 1;
                    let centered = group[X][a] == a && group[Y][a] == a;
                    state.angular_momentum <= 2 + usize::from(centered)
                        && group.iter().any(|op| {
                            let b = op[a];
                            group[S][b] == b && image[b] == b
                        })
                })
            });
        let mut dimension = 0;
        let mut blocks = Vec::new();
        for character in 0..group.len() {
            let paired = d2d && ((character & X != 0) != (character & Y != 0));
            if paired && (swap.is_some() || character & (X | S) != 0) {
                continue;
            }
            let mut seen = vec![false; n];
            let mut basis = Basis::new();
            for seed in 0..n {
                if seen[seed] || outside[states[seed].atom - 1] {
                    continue;
                }
                // Project one ket per orbit into a joint eigenspace. A
                // stabilizer with opposite sign annihilates the column.
                let mut col = Column::with_capacity(group.len());
                let mut zero = false;
                for op in 0..group.len() {
                    if paired && op & S != 0 {
                        continue;
                    }
                    let (k, mut weight) = transform(op, seed);
                    if (op & character).count_ones() % 2 != 0 {
                        weight = -weight;
                    }
                    if seen[k] {
                        if !col.contains(&(k, weight)) {
                            zero = true;
                        }
                    } else {
                        seen[k] = true;
                        col.push((k, weight));
                    }
                }
                if !zero {
                    basis.push(col);
                }
            }
            if basis.is_empty() {
                continue;
            }
            let copies = if paired {
                2
            } else if swap.is_some() && character & (X | Y) == (X | Y) {
                3
            } else {
                1
            };
            // Count the original independent spaces, including the one
            // whose response will be supplied by its equivalent E partner.
            dimension += copies * basis.len();
            let sector = character & (X | Y | S);
            if share_e && sector == S {
                continue;
            }
            let partner = share_e && sector == 0;
            let seeds = basis.iter().map(|row| row[0].0).collect();
            let mut spaces = vec![basis];
            // With x <-> z symmetry the (-,-) space supplies a copy of
            // (+,-). Otherwise the latter is solved independently.
            if let Some(image) = &swap
                && (copies == 3 || partner)
            {
                let mut rotated = Basis::new();
                for col in &spaces[0] {
                    let mut out = Column::new();
                    let mut add = |dest, value| {
                        if let Some((_, v)) = out.iter_mut().find(|(i, _)| *i == dest) {
                            *v += value;
                        } else {
                            out.push((dest, value));
                        }
                    };
                    for &(k, z) in col {
                        let a = states[k].atom - 1;
                        for &(offset, weight) in &rotation[k - offsets[a]] {
                            let dest = offsets[image[a]] + offset;
                            let value = z * weight;
                            add(dest, value);
                            if partner {
                                let (other, phase) = transform(S, dest);
                                add(other, -phase * value);
                            }
                        }
                    }
                    if partner {
                        // V = (I-S)U / sqrt(3) kills A1 and maps the even
                        // member of each E pair isometrically to its odd
                        // partner. V Q H Q⁺ V* reuses the even solve H.
                        for (_, v) in &mut out {
                            *v /= 3_f32.sqrt();
                        }
                    }
                    out.retain(|(_, z)| *z != C::default());
                    rotated.push(out);
                }
                spaces.push(rotated);
            }
            // x <-> y exchanges the (+,-) and (-,+) spaces.
            if copies > 1 {
                let other = spaces
                    .last()?
                    .iter()
                    .map(|col| {
                        col.iter()
                            .map(|&(k, z)| {
                                let (i, phase) = transform(S, k);
                                (i, z * phase)
                            })
                            .collect()
                    })
                    .collect();
                spaces.push(other);
            }
            // Write each requested ket e_k in the symmetry bases Q.
            // The dual coefficient uses the original norm of q_i, including
            // for the projected E partner where the columns are redundant.
            let mut selected = Vec::new();
            let count = layout.columns.len() + defects.len();
            let mut coefficients = vec![Column::new(); spaces.len() * count];
            for (i, col) in spaces[0].iter().enumerate() {
                let mut active = false;
                for (space, cols) in spaces.iter().enumerate() {
                    for &(k, z) in &cols[i] {
                        for &j in &destinations[k] {
                            coefficients[space * count + j]
                                .push((selected.len(), z.conj() / col.len() as f32));
                            active = true;
                        }
                    }
                }
                if active {
                    selected.push(i);
                }
            }
            // A source outside the core drives every symmetry space. Its
            // projected RHS follows the selected core columns in each block.
            for space in 0..spaces.len() {
                for (k, &state) in defects[core_defects..].iter().enumerate() {
                    let rhs = selected.len() + space * exterior_count + k;
                    for &j in &destinations[state] {
                        coefficients[space * count + j].push((rhs, ONE));
                    }
                }
            }
            let projections = coefficients
                .into_iter()
                .enumerate()
                .filter(|(_, col)| !col.is_empty())
                .map(|(index, col)| (index / count, index % count, col))
                .collect();
            blocks.push(Block {
                seeds,
                selected,
                projections,
                spaces,
            });
        }
        if dimension + exterior_count != n {
            return None;
        }
        blocks.retain(|block| !block.projections.is_empty());
        let mut order = Vec::new();
        for (b, block) in blocks.iter().enumerate() {
            order.extend((0..block.seeds.len()).map(|j| (b, j)));
        }
        order.sort_unstable_by_key(|&(b, j)| blocks[b].seeds[j]);
        let mut auxiliary = Vec::new();
        if n > physical {
            let mut rows = order
                .iter()
                .map(|&(b, j)| blocks[b].seeds[j])
                .collect::<Vec<_>>();
            rows.dedup();
            if *rows.last()? >= physical {
                return None;
            }
            for col in physical..n {
                let b = states[col].atom - 1;
                let mut images = Vec::with_capacity(rows.len());
                for &row in &rows {
                    let a = states[row].atom - 1;
                    // For U e_i = z_i e_{g i}, covariance gives
                    // G[i,j] = conj(z_i) z_j G[g i,g j]. Use a common
                    // operation so the source is always a real pair.
                    if let Some(op) = group
                        .iter()
                        .position(|p| p[a] < physical_atoms && p[b] < physical_atoms)
                    {
                        let (i, u) = transform(op, row);
                        let (j, v) = transform(op, col);
                        images.push(AuxiliaryEntry {
                            row,
                            source: (i, j),
                            weight: u.conj() * v,
                        });
                        continue;
                    }
                    // The other cubic images factor into two subgroup
                    // operations with one x/z swap between them. An
                    // orbit with no physical pair stays identically zero.
                    let Some(swap) = &swap else { continue };
                    let Some((first, last)) = group.iter().enumerate().find_map(|(first, op)| {
                        let (left, right) = (swap[op[a]], swap[op[b]]);
                        group
                            .iter()
                            .position(|p| p[left] < physical_atoms && p[right] < physical_atoms)
                            .map(|last| (first, last))
                    }) else {
                        continue;
                    };
                    let image = |state| {
                        let (k, z) = transform(first, state);
                        let atom = states[k].atom - 1;
                        let start = offsets[swap[atom]];
                        rotation[k - offsets[atom]]
                            .iter()
                            .filter_map(move |&(offset, weight)| {
                                if weight == 0. {
                                    return None;
                                }
                                let (index, phase) = transform(last, start + offset);
                                Some((index, phase * z * weight))
                            })
                    };
                    for (i, u) in image(row) {
                        for (j, v) in image(col) {
                            images.push(AuxiliaryEntry {
                                row,
                                source: (i, j),
                                weight: u.conj() * v,
                            });
                        }
                    }
                }
                auxiliary.push(images);
            }
        }
        Some(Self {
            blocks,
            order,
            host,
            physical,
            auxiliary,
            defects,
            exterior_count,
            layout,
        })
    }
}
