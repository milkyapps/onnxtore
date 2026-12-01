//! Demanded elements: which elements of its operands an operation reads to make
//! the elements of its results that are needed. Going from what a function
//! returns back through its operations, this says what is computed for nothing.
//!
//! Needed elements are described by a *box*: along each dimension a set of
//! indices, the elements needed being those whose index along every dimension is
//! in its set. A box may say more than is needed, never less.
//!
//! [`operands`] has a rule for the operations that work element by element,
//! broadcasting included, for those that only move elements around, and for
//! matrix products, softmax, reductions and quantized tables:
//!
//! | Operation | An operand's elements needed |
//! |---|---|
//! | element-wise | at the same indices; the one along a broadcast dimension |
//! | `permute` | at the permuted indices |
//! | `reshape`, `squeeze_dims`, `unsqueeze_dims` | those at the same places in order |
//! | `expand` | as when broadcasting |
//! | `slice` | at the indices taken |
//! | `take` | at the indices the needed ones name |
//! | `cat`, `split` | at the indices moved by where each part starts |
//! | `update_slice` | of the update, those within the needed ones |
//! | `shape` | none: only the shape of the input is read |
//! | `matmul` | the needed rows of the left, the needed columns of the right |
//! | `matmul_nbits` | the needed rows of the input; of the rest, what the needed columns hold |
//! | `softmax`, `argmin` | at the needed positions, and all along the axis |
//! | `mean_dim`, `sum_dim` | at the needed positions, and all along the reduced axes |
//! | `gather_block_quantized` | what the needed indices and positions are made of |
//!
//! Two things are needed whatever is needed of a result: the shape of every
//! operand, which stays as it is, and the values of those operands the shapes of
//! the results follow from, such as the target of a `reshape`. Rules read such
//! values, where the caller knows them. An operation without a rule needs all of
//! every operand.

pub mod analysis;
mod hidden;

use std::collections::BTreeSet;

use super::infer::read_type;
use crate::mlir::ast::Operation;

/// The most elements a rule goes through one by one, before it asks for all.
const LIMIT: i64 = 1 << 16;

/// The indices needed along one dimension.
#[derive(Clone, Debug, PartialEq)]
pub enum Along {
    All,
    /// Never empty in a [`Demand`].
    These(BTreeSet<i64>),
}

/// Which elements of a tensor are needed.
#[derive(Clone, Debug, PartialEq)]
pub enum Demand {
    Nothing,
    /// Those within the box, which has a set for each dimension and not all of
    /// them [`Along::All`]. A scalar needed is [`Demand::All`].
    Box(Vec<Along>),
    All,
}

impl Demand {
    /// The box of `sets`, in its simplest form.
    pub fn within(sets: Vec<Along>) -> Self {
        if sets
            .iter()
            .any(|s| matches!(s, Along::These(found) if found.is_empty()))
        {
            Self::Nothing
        } else if sets.iter().all(|s| *s == Along::All) {
            Self::All
        } else {
            Self::Box(sets)
        }
    }

    /// A set for each of `rank` dimensions, or `None` if nothing is needed.
    fn sets(&self, rank: usize) -> Option<Vec<Along>> {
        match self {
            Self::Nothing => None,
            Self::Box(sets) if sets.len() == rank => Some(sets.clone()),
            _ => Some(vec![Along::All; rank]),
        }
    }

    /// Needs, beside what is already needed, what `other` does: the smallest box
    /// holding both.
    pub fn join(&mut self, other: &Self) {
        match (&mut *self, other) {
            (_, Self::Nothing) | (Self::All, _) => {}
            (Self::Nothing, _) => self.clone_from(other),
            (Self::Box(sets), Self::Box(more)) if sets.len() == more.len() => {
                for (set, more) in sets.iter_mut().zip(more) {
                    match (&mut *set, more) {
                        (Along::These(found), Along::These(more)) => found.extend(more),
                        _ => *set = Along::All,
                    }
                }
                *self = Self::within(std::mem::take(sets));
            }
            _ => *self = Self::All,
        }
    }
}

/// The dimensions of a type, if it says its rank; `None` is one it does not say.
type Shape = Option<Vec<Option<i64>>>;

/// What a rule knows of the operation.
struct Of<'a> {
    op: &'a Operation,
    operands: Vec<Shape>,
    results: Vec<Shape>,
    /// The elements of an operand holding integers, if the caller knows them.
    values: &'a dyn Fn(&str) -> Option<Vec<i64>>,
}

/// For each operand of `op`, the elements it reads to make the elements
/// `demanded` of each result. `values` gives the elements of the operands whose
/// value is known while compiling.
pub fn operands(
    op: &Operation,
    demanded: &[Demand],
    values: &dyn Fn(&str) -> Option<Vec<i64>>,
) -> Vec<Demand> {
    let shapes =
        |types: &[String]| -> Vec<Shape> { types.iter().map(|t| read_type(t).1).collect() };
    let of = Of {
        op,
        operands: shapes(&op.operand_types),
        results: shapes(&op.result_types),
        values,
    };
    let mut found = of
        .rule(demanded)
        .unwrap_or_else(|| vec![Demand::All; op.operands.len()]);
    // An omitted operand has no elements.
    for (demand, r#type) in found.iter_mut().zip(&op.operand_types) {
        if r#type == "none" {
            *demand = Demand::Nothing;
        }
    }
    found
}

impl Of<'_> {
    /// `None` without a rule, or if the operation does not look as its rule
    /// expects.
    fn rule(&self, demanded: &[Demand]) -> Option<Vec<Demand>> {
        let name = self.op.name.strip_prefix("runtime.")?;
        let count = self.op.operands.len();
        if demanded.len() != self.op.results.len() {
            return None;
        }
        // All of the operands from `first` on, which shapes follow from.
        let and_shapes = |first: Demand, count: usize| -> Vec<Demand> {
            let mut found = vec![first];
            found.resize(count, Demand::All);
            found
        };
        let first = demanded.first();
        Some(match name {
            "add" | "sub" | "mul" | "div" | "powf" | "max_pair" | "equal" | "lower"
            | "lower_equal" | "bool_and" | "neg" | "recip" | "sqrt" | "log" | "sin" | "cos"
            | "relu" | "sigmoid" | "tanh" | "elu" | "gelu" | "cast" | "clamp" | "select" => (0
                ..count)
                .map(|operand| self.broadcast(first?, operand))
                .collect::<Option<_>>()?,
            "constant" | "weight" | "none" => Vec::new(),
            // Only the shape of the input is read.
            "shape" => vec![Demand::Nothing],
            // The shape is all there is to it.
            "full" => vec![Demand::All],
            "permute" => vec![self.permute(first?)?],
            "reshape" | "squeeze_dims" | "unsqueeze_dims" => {
                and_shapes(self.regroup(first?)?, count)
            }
            "expand" => and_shapes(self.broadcast(first?, 0)?, count),
            "slice" => and_shapes(self.slice(first?)?, count),
            "take" => self.take(first?)?,
            "cat" => self.cat(first?)?,
            "split" => and_shapes(self.split(demanded)?, count),
            "update_slice" => self.update_slice(first?)?,
            "matmul" => self.matmul(first?)?,
            "matmul_nbits" => self.matmul_nbits(first?)?,
            "softmax" => vec![self.along_axis(first?)?],
            "argmin" => vec![self.argmin(first?)?],
            "mean_dim" | "sum_dim" => and_shapes(self.reduce(first?)?, count),
            "gather_block_quantized" => self.gather_block_quantized(first?)?,
            _ => return None,
        })
    }

    /// The elements of `operand` read for `demand` of the result, broadcast as
    /// numpy does: along the dimensions of the result, matched from the last.
    fn broadcast(&self, demand: &Demand, operand: usize) -> Option<Demand> {
        if *demand == Demand::Nothing {
            return Some(Demand::Nothing);
        }
        let result = self.results.first()?.as_ref();
        let (Some(result), Some(Some(input))) = (result, self.operands.get(operand)) else {
            return Some(Demand::All);
        };
        let sets = demand.sets(result.len())?;
        let leading = result.len().checked_sub(input.len())?;
        let along = input.iter().zip(&sets[leading..]).map(|(size, set)| {
            match size {
                // The result's, which such a dimension must have too.
                Some(size) if *size != 1 => set.clone(),
                // The one element, or one that may be.
                _ => Along::All,
            }
        });
        Some(Demand::within(along.collect()))
    }

    fn permute(&self, demand: &Demand) -> Option<Demand> {
        if *demand == Demand::Nothing {
            return Some(Demand::Nothing);
        }
        let rank = self.operands.first()?.as_ref()?.len();
        let list = self.attribute("perm")?;
        let mut order: Vec<usize> = list
            .trim_start_matches('[')
            .trim_end_matches(']')
            .split(',')
            .filter(|item| !item.trim().is_empty())
            .map(|item| item.trim().parse().ok())
            .collect::<Option<_>>()?;
        // None reverses the dimensions.
        if order.is_empty() {
            order = (0..rank).rev().collect();
        }
        let sets = demand.sets(rank)?;
        let mut found = vec![Along::All; rank];
        if order.len() != rank {
            return None;
        }
        // Dimension `i` of the result is `order[i]` of the input.
        for (set, from) in sets.into_iter().zip(order) {
            *found.get_mut(from)? = set;
        }
        Some(Demand::within(found))
    }

    /// The elements of the input of an operation that keeps them in order, under
    /// another shape.
    fn regroup(&self, demand: &Demand) -> Option<Demand> {
        if *demand == Demand::Nothing {
            return Some(Demand::Nothing);
        }
        let (Some(result), Some(input)) = (
            self.results.first()?.as_ref(),
            self.operands.first()?.as_ref(),
        ) else {
            return Some(Demand::All);
        };
        // Without elements, sizes say nothing of one another.
        if result.iter().chain(input).any(|d| *d == Some(0)) {
            return Some(Demand::All);
        }
        let sets = demand.sets(result.len())?;
        let mut found = vec![Along::All; input.len()];
        // Dimensions holding the same elements, from each end as far as their
        // sizes tell: `start` and `end` of those left, of the result and the
        // input.
        let mut start = (0, 0);
        while let Some((to, from)) = group(result[start.0..].iter(), input[start.1..].iter()) {
            let (of, into) = (start.0..start.0 + to, start.1..start.1 + from);
            map(
                &sets[of.clone()],
                &result[of],
                &mut found[into.clone()],
                &input[into],
            );
            start = (start.0 + to, start.1 + from);
        }
        let mut end = (result.len(), input.len());
        while let Some((to, from)) = group(
            result[start.0..end.0].iter().rev(),
            input[start.1..end.1].iter().rev(),
        ) {
            let (of, into) = (end.0 - to..end.0, end.1 - from..end.1);
            map(
                &sets[of.clone()],
                &result[of],
                &mut found[into.clone()],
                &input[into],
            );
            end = (end.0 - to, end.1 - from);
        }
        // One dimension left on each side holds as many elements as the other,
        // all else being matched, whatever its size is.
        if end.0 - start.0 == 1 && end.1 - start.1 == 1 {
            found[start.1] = sets[start.0].clone();
        }
        Some(Demand::within(found))
    }

    fn slice(&self, demand: &Demand) -> Option<Demand> {
        if *demand == Demand::Nothing {
            return Some(Demand::Nothing);
        }
        let input = self.operands.first()?.as_ref()?;
        let rank = input.len();
        let read = |operand: usize| (self.values)(self.op.operands.get(operand)?);
        let given = |operand: usize| {
            self.op
                .operand_types
                .get(operand)
                .is_some_and(|t| t != "none")
        };
        let (starts, ends) = (read(1)?, read(2)?);
        let count = starts.len();
        let axes = match given(3) {
            true => read(3)?,
            false => (0..i64::try_from(count).ok()?).collect(),
        };
        let steps = match given(4) {
            true => read(4)?,
            false => vec![1; count],
        };
        if [ends.len(), axes.len(), steps.len()] != [count; 3] {
            return None;
        }
        let mut sets = demand.sets(rank)?;
        for (((start, end), axis), step) in starts.into_iter().zip(ends).zip(axes).zip(steps) {
            let along = wrap(axis, rank)?;
            let Some(size) = input[along] else {
                sets[along] = Along::All;
                continue;
            };
            if step == 0 {
                return None;
            }
            // As the runtime bounds them.
            let from_back = |v: i64| if v < 0 { v.saturating_add(size) } else { v };
            let (low, high) = match step > 0 {
                true => ((0, size), (0, size)),
                false => ((0, size - 1), (-1, size - 1)),
            };
            let start = from_back(start).max(low.0).min(low.1);
            let end = from_back(end).max(high.0).min(high.1);
            let distance = if step > 0 { end - start } else { start - end };
            let length = u64::try_from(distance).map_or(0, |d| d.div_ceil(step.unsigned_abs()));
            let length = i64::try_from(length).ok()?;
            let taken = |index: i64| index.checked_mul(step)?.checked_add(start);
            sets[along] = match &sets[along] {
                Along::These(found) => {
                    Along::These(found.iter().filter_map(|&i| taken(i)).collect())
                }
                Along::All if length <= LIMIT => {
                    Along::These((0..length).filter_map(taken).collect())
                }
                Along::All => Along::All,
            };
        }
        Some(Demand::within(sets))
    }

    /// The data and the indices of a `take`.
    fn take(&self, demand: &Demand) -> Option<Vec<Demand>> {
        if *demand == Demand::Nothing {
            return Some(vec![Demand::Nothing; 2]);
        }
        let data = self.operands.first()?.as_ref()?;
        let indices = self.operands.get(1)?.as_ref()?;
        let axis = wrap(self.integer("axis")?, data.len())?;
        // The dimensions of the indices stand where the axis was.
        let sets = demand.sets(data.len() - 1 + indices.len())?;
        let (named, after) = (axis..axis + indices.len(), axis + indices.len()..);
        let mut found = vec![Along::All; data.len()];
        found[..axis].clone_from_slice(&sets[..axis]);
        found[axis + 1..].clone_from_slice(&sets[after]);
        let along = || {
            let values = (self.values)(self.op.operands.get(1)?)?;
            let sizes: Vec<i64> = indices.iter().copied().collect::<Option<_>>()?;
            let mut taken = BTreeSet::new();
            for place in places(&sets[named.clone()], &sizes)? {
                let mut index = *values.get(usize::try_from(place).ok()?)?;
                if index < 0 {
                    index += data[axis]?;
                }
                taken.insert(index);
            }
            Some(Along::These(taken))
        };
        found[axis] = along().unwrap_or(Along::All);
        Some(vec![
            Demand::within(found),
            Demand::within(sets[named].to_vec()),
        ])
    }

    fn cat(&self, demand: &Demand) -> Option<Vec<Demand>> {
        let count = self.op.operands.len();
        if *demand == Demand::Nothing {
            return Some(vec![Demand::Nothing; count]);
        }
        let rank = self.operands.first()?.as_ref()?.len();
        let axis = wrap(self.integer("axis")?, rank)?;
        let sets = demand.sets(rank)?;
        // Where the next input starts, as long as the sizes before are known.
        let mut at = Some(0);
        let mut found = Vec::with_capacity(count);
        for input in &self.operands {
            let input = input.as_ref().filter(|input| input.len() == rank)?;
            let size = input[axis];
            let mut sets = sets.clone();
            if let Along::These(wanted) = &sets[axis] {
                sets[axis] = match (at, size) {
                    (Some(at), Some(size)) => Along::These(
                        wanted
                            .range(at..at + size)
                            .map(|index| index - at)
                            .collect(),
                    ),
                    _ => Along::All,
                };
            }
            at = at.zip(size).map(|(at, size)| at + size);
            found.push(Demand::within(sets));
        }
        Some(found)
    }

    /// The input of a `split`, whose results are its parts.
    fn split(&self, demanded: &[Demand]) -> Option<Demand> {
        let rank = self.operands.first()?.as_ref()?.len();
        let axis = wrap(self.integer("axis")?, rank)?;
        let mut at = Some(0);
        let mut input = Demand::Nothing;
        for (demand, result) in demanded.iter().zip(&self.results) {
            let size = result.as_ref().filter(|r| r.len() == rank)?[axis];
            if let Some(mut sets) = demand.sets(rank) {
                sets[axis] = match (at, size) {
                    (Some(at), Some(size)) => match &sets[axis] {
                        Along::These(found) => Along::These(found.iter().map(|i| i + at).collect()),
                        Along::All if size <= LIMIT => Along::These((at..at + size).collect()),
                        Along::All => Along::All,
                    },
                    _ => Along::All,
                };
                input.join(&Demand::within(sets));
            }
            at = at.zip(size).map(|(at, size)| at + size);
        }
        Some(input)
    }

    /// The input, the update and the starts of an `update_slice`.
    fn update_slice(&self, demand: &Demand) -> Option<Vec<Demand>> {
        if *demand == Demand::Nothing {
            return Some(vec![Demand::Nothing; 3]);
        }
        let update = self.operands.get(1)?.as_ref()?;
        let within = || {
            let starts = (self.values)(self.op.operands.get(2)?)?;
            let sets = demand.sets(update.len())?;
            if starts.len() != update.len() {
                return None;
            }
            let moved = sets.into_iter().zip(update).zip(starts);
            Some(Demand::within(
                moved
                    .map(|((set, size), start)| match (set, size) {
                        (Along::These(found), Some(size)) => Along::These(
                            found
                                .range(start..start.saturating_add(*size))
                                .map(|index| index - start)
                                .collect(),
                        ),
                        _ => Along::All,
                    })
                    .collect(),
            ))
        };
        // The input keeps what is written over: a box has no holes.
        Some(vec![
            demand.clone(),
            within().unwrap_or(Demand::All),
            Demand::All,
        ])
    }

    /// The left and the right of a `matmul`.
    fn matmul(&self, demand: &Demand) -> Option<Vec<Demand>> {
        if *demand == Demand::Nothing {
            return Some(vec![Demand::Nothing; 2]);
        }
        let left = self.operands.first()?.as_ref()?;
        let right = self.operands.get(1)?.as_ref()?;
        if left.is_empty() || right.is_empty() {
            return None;
        }
        // The dimensions before the last two broadcast; a vector has none, and
        // adds none to the result.
        let batches = [left, right].map(|dims| dims.len().saturating_sub(2));
        let batch = batches[0].max(batches[1]);
        let (row, column) = (left.len() > 1, right.len() > 1);
        let sets = demand.sets(batch + usize::from(row) + usize::from(column))?;
        let before = |dims: &[Option<i64>], own: usize| -> Vec<Along> {
            dims[..own]
                .iter()
                .zip(&sets[batch - own..batch])
                .map(|(size, set)| match size {
                    Some(size) if *size != 1 => set.clone(),
                    _ => Along::All,
                })
                .collect()
        };
        // Every element along the dimension they share goes into each one.
        let mut a = before(left, batches[0]);
        if row {
            a.push(sets[batch].clone());
        }
        a.push(Along::All);
        let mut b = before(right, batches[1]);
        b.push(Along::All);
        if column {
            b.push(sets[batch + usize::from(row)].clone());
        }
        Some(vec![Demand::within(a), Demand::within(b)])
    }

    /// The input, the weights, the scales, the zero points and the bias of a
    /// `matmul_nbits`.
    fn matmul_nbits(&self, demand: &Demand) -> Option<Vec<Demand>> {
        let count = self.op.operands.len();
        if *demand == Demand::Nothing {
            return Some(vec![Demand::Nothing; count]);
        }
        let rank = self.operands.first()?.as_ref()?.len();
        let columns = self.integer("N")?;
        let mut input = demand.sets(rank)?;
        let wanted = std::mem::replace(input.last_mut()?, Along::All);
        // The others hold something for each column of the result, one column
        // after another.
        let of_columns = |operand: usize| match self.operands.get(operand) {
            Some(Some(dims)) => columns_of(dims, &wanted, columns),
            _ => Demand::All,
        };
        let mut found = vec![Demand::within(input)];
        found.extend((1..count).map(of_columns));
        Some(found)
    }

    /// The elements needed, and all those along the axis the operation goes
    /// along.
    fn along_axis(&self, demand: &Demand) -> Option<Demand> {
        if *demand == Demand::Nothing {
            return Some(Demand::Nothing);
        }
        let rank = self.operands.first()?.as_ref()?.len();
        let axis = wrap(self.integer("axis")?, rank)?;
        let mut sets = demand.sets(rank)?;
        sets[axis] = Along::All;
        Some(Demand::within(sets))
    }

    fn argmin(&self, demand: &Demand) -> Option<Demand> {
        if *demand == Demand::Nothing {
            return Some(Demand::Nothing);
        }
        let rank = self.operands.first()?.as_ref()?.len();
        let axis = wrap(self.integer("axis")?, rank)?;
        let mut reduced = vec![false; rank];
        reduced[axis] = true;
        reduction(demand, &reduced, self.integer("keepdims")? != 0)
    }

    /// The input of a `mean_dim` or a `sum_dim`.
    fn reduce(&self, demand: &Demand) -> Option<Demand> {
        if *demand == Demand::Nothing {
            return Some(Demand::Nothing);
        }
        let rank = self.operands.first()?.as_ref()?.len();
        let given = self.op.operand_types.get(1).is_some_and(|t| t != "none");
        let axes = match given {
            true => (self.values)(self.op.operands.get(1)?)?,
            false => Vec::new(),
        };
        if axes.is_empty() && self.integer("noop_with_empty_axes")? != 0 {
            return Some(demand.clone());
        }
        // Without axes, all of them.
        let mut reduced = vec![axes.is_empty(); rank];
        for axis in axes {
            reduced[wrap(axis, rank)?] = true;
        }
        reduction(demand, &reduced, self.integer("keepdims")? != 0)
    }

    /// The table, the indices, the scales and the zero points of a
    /// `gather_block_quantized`, whose result has the dimensions of the indices
    /// and then those of a row of the table, unpacked.
    fn gather_block_quantized(&self, demand: &Demand) -> Option<Vec<Demand>> {
        let count = self.op.operands.len();
        if *demand == Demand::Nothing {
            return Some(vec![Demand::Nothing; count]);
        }
        let table = self.operands.first()?.as_ref()?;
        let indices = self.operands.get(1)?.as_ref()?;
        // How many values a byte holds, and how many share a scale.
        let packed = 8_i64.checked_div(self.integer("bits")?)?;
        let block = self.integer("block_size")?;
        if table.len() < 2 || packed < 1 || block < 1 {
            return None;
        }
        let sets = demand.sets(indices.len() + table.len() - 1)?;
        let (named, row) = sets.split_at(indices.len());
        let rows = || {
            let values = (self.values)(self.op.operands.get(1)?)?;
            let sizes: Vec<i64> = indices.iter().copied().collect::<Option<_>>()?;
            let size = table[0]?;
            let mut taken = BTreeSet::new();
            for place in places(named, &sizes)? {
                let index = *values.get(usize::try_from(place).ok()?)?;
                let index = if index < 0 { index + size } else { index };
                // Out of the table, a row of zeros comes from nowhere.
                if (0..size).contains(&index) {
                    taken.insert(index);
                }
            }
            Some(Along::These(taken))
        };
        let rows = rows().unwrap_or(Along::All);
        let (last, middle) = row.split_last()?;
        let held = |last: Along| {
            let mut sets = vec![rows.clone()];
            sets.extend_from_slice(middle);
            sets.push(last);
            Demand::within(sets)
        };
        let blocks = divided(last, block);
        let found = [
            held(divided(last, packed)),
            Demand::within(named.to_vec()),
            held(blocks.clone()),
            held(divided(&blocks, packed)),
        ];
        found.get(..count).map(<[Demand]>::to_vec)
    }

    fn attribute(&self, name: &str) -> Option<&str> {
        self.op
            .attributes
            .iter()
            .find(|a| a.name == name)?
            .value
            .as_deref()
    }

    /// `5 : i64`
    fn integer(&self, name: &str) -> Option<i64> {
        self.attribute(name)?.strip_suffix(" : i64")?.parse().ok()
    }
}

/// The indices holding those of `set` when `size` of them are held at each.
fn divided(set: &Along, size: i64) -> Along {
    match set {
        Along::All => Along::All,
        Along::These(these) => Along::These(these.iter().map(|i| i / size).collect()),
    }
}

/// What a tensor of `dims`, holding something for each of `columns` one after
/// another, holds for the `wanted` ones.
fn columns_of(dims: &[Option<i64>], wanted: &Along, columns: i64) -> Demand {
    let Along::These(wanted) = wanted else {
        return Demand::All;
    };
    match dims {
        // A dimension of their own, the first.
        [Some(first), rest @ ..] if *first == columns && !rest.is_empty() => {
            let mut sets = vec![Along::These(wanted.clone())];
            sets.resize(dims.len(), Along::All);
            Demand::within(sets)
        }
        // One run after another.
        [Some(length)] if columns > 0 && length % columns == 0 && *length <= LIMIT => {
            let each = length / columns;
            let places = wanted.iter().flat_map(|c| c * each..(c + 1) * each);
            Demand::within(vec![Along::These(places.collect())])
        }
        _ => Demand::All,
    }
}

/// The input of an operation making one element of all those along the
/// `reduced` dimensions.
fn reduction(demand: &Demand, reduced: &[bool], keepdims: bool) -> Option<Demand> {
    let left = match keepdims {
        true => reduced.len(),
        false => reduced.iter().filter(|r| !**r).count(),
    };
    let mut sets = demand.sets(left)?.into_iter();
    let along = reduced.iter().map(|&reduced| {
        // A reduced dimension takes a place in the result only if kept.
        let set = (keepdims || !reduced).then(|| sets.next()).flatten();
        match reduced {
            true => Some(Along::All),
            false => set,
        }
    });
    Some(Demand::within(along.collect::<Option<_>>()?))
}

/// `axis` counted from the start, of a tensor of `rank` dimensions.
pub(super) fn wrap(axis: i64, rank: usize) -> Option<usize> {
    let rank = i64::try_from(rank).ok()?;
    let axis = if axis < 0 { axis + rank } else { axis };
    usize::try_from(axis).ok().filter(|_| axis < rank)
}

/// How many of the first dimensions of each side hold the same elements: the
/// fewest whose sizes, all known, have one product. `None` if no such start
/// has.
fn group<'a>(
    mut result: impl Iterator<Item = &'a Option<i64>>,
    mut input: impl Iterator<Item = &'a Option<i64>>,
) -> Option<(usize, usize)> {
    let (mut to, mut from) = ((*result.next()?)?, (*input.next()?)?);
    let mut taken = (1, 1);
    while to != from {
        if to < from {
            to = to.checked_mul((*result.next()?)?)?;
            taken.0 += 1;
        } else {
            from = from.checked_mul((*input.next()?)?)?;
            taken.1 += 1;
        }
    }
    Some(taken)
}

/// The places, counted in order, of the elements within `sets` of a tensor of
/// `sizes`; `None` if there are too many to go through.
fn places(sets: &[Along], sizes: &[i64]) -> Option<Vec<i64>> {
    let mut found = vec![0];
    for (set, &size) in sets.iter().zip(sizes) {
        let along: Vec<i64> = match set {
            Along::All if size <= LIMIT => (0..size).collect(),
            Along::All => return None,
            Along::These(these) => these.iter().copied().collect(),
        };
        if i64::try_from(found.len().checked_mul(along.len())?).ok()? > LIMIT {
            return None;
        }
        found = found
            .iter()
            .flat_map(|place| along.iter().map(move |index| place * size + index))
            .collect();
    }
    Some(found)
}

/// Sets `into` to the indices of a group of the input holding the elements
/// within `sets` of the group of the result, both holding as many.
fn map(sets: &[Along], result: &[Option<i64>], into: &mut [Along], input: &[Option<i64>]) {
    if sets.iter().all(|s| *s == Along::All) {
        return;
    }
    // A group's sizes are known.
    let sizes = |dims: &[Option<i64>]| -> Vec<i64> { dims.iter().flatten().copied().collect() };
    let (result, input) = (sizes(result), sizes(input));
    let Some(places) = places(sets, &result) else {
        return;
    };
    let mut found = vec![BTreeSet::new(); input.len()];
    for mut place in places {
        for (set, &size) in found.iter_mut().zip(&input).rev() {
            set.insert(place % size);
            place /= size;
        }
    }
    for ((set, found), size) in into.iter_mut().zip(found).zip(input) {
        if i64::try_from(found.len()).ok() != Some(size) {
            *set = Along::These(found);
        }
    }
}

#[cfg(test)]
mod tests;
