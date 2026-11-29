//! Dimensions that are not known numbers yet: sums and products of symbols
//! (`batch`, `p + 1`, `16 * batch`), held in one normal form so that two
//! expressions that mean the same thing are equal as values.
//!
//! # The normal form
//!
//! A [`Dim`] is either a [`Dim::Const`], a known number, or a [`Dim::Poly`]:
//! a constant plus a sum of monomials, each a product of symbols with an
//! integer coefficient. Values only come into being through [`Dim::normalize`]
//! and the arithmetic below, which keep it canonical:
//!
//! - sums and products are flattened as they are built, never held as a tree;
//! - a `Poly` has at least one term, no coefficient is 0 and no exponent is 0;
//! - monomials are distinct keys of a `BTreeMap`, so the terms have one order;
//! - a sum whose terms have all cancelled is a `Const`, not a `Poly` with
//!   nothing to add: `p - p` is `0`.
//!
//! `PartialEq` is then the derived structural one, so equality is confluent:
//! however an expression was built, equal expressions hold the same maps.
//! [`Dim::Display`] renders a `Dim` deterministically: higher total degree
//! first, monomials in map order within a degree, the plain constant last,
//! with `1 *` left out — `8`, `batch`, `p + 1`, `16 * batch`,
//! `p * p + 2 * batch`.
//!
//! # Giving up
//!
//! [`Dim::add`], [`Dim::mul`] and [`Dim::neg`] answer `None` rather than a
//! wrong dimension, when the arithmetic overflows — checked throughout, since
//! dimensions are not wrapped the way element values are — or when the result
//! would hold more than [`MAX_TERMS`] monomials. [`Dim::div_exact`] answers
//! `None` whenever a quotient is not provably exact. A `None` reads as "this
//! dimension stays unknown", which is what an unknown dimension is in the
//! pass today: giving up costs knowledge, but never states a wrong dimension.
//!
//! The cap counts the `terms` of a `Poly` — monomials, not summands: the
//! plain constant is folded into `constant` and is never a term, so a `Poly`
//! may display one more summand than the cap. The check runs in
//! [`Dim::normalize`], on the merged result, after [`Dim::mul`] has already
//! distributed the whole product (bounded by the two sides' summands times
//! each other, at most 17 × 17 entries) with no early bail. So whether an
//! expression is known depends on how it was built: `(a1 + … + a16) *
//! (q + 7)` distributes to 32 distinct monomials and gives up, while the
//! same polynomial built term by term — `a1 * q + … + a16 * q`, 16 monomials
//! at the cap, `+ 7` folded into the constant — is kept. Reachability by one
//! construction route and give-up by another is allowed incompleteness;
//! what is never allowed is a wrong dimension.
//!
//! # Assumptions
//!
//! Dimensions are assumed to be at least 0, and symbolic expressions to be
//! nonnegative; nothing here checks it, and rank never becomes symbolic.
//! Canceling `batch / batch` to `1` presumes `batch != 0`, which the runtime
//! already presumes to run: its `reshape` errors when a known dimension is 0
//! (`runtime/src/ops/reshape.rs`), so whatever the rules conclude from a
//! cancellation holds whenever the operation runs at all.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::fmt;
use std::rc::Rc;

/// A symbol's name. Interned where it is created, so that equality of `Sym`
/// — the derived one, on the name — is equality of symbols.
pub type Sym = Rc<str>;

/// A product of symbols with exponents: `p * p` is `{p: 2}`. No exponent is 0;
/// the empty monomial is the plain constant, folded away by [`Dim::normalize`].
type Monomial = BTreeMap<Sym, u32>;

/// The most monomials a `Poly` may hold — `terms`, not summands: the plain
/// `constant` is never counted, so a `Poly` may display one more summand
/// than the cap. Arithmetic gives up past it, so that the product of two
/// sums cannot blow up; the check is in [`Dim::normalize`], on the merged
/// result, after `mul` has distributed (see the module docs).
const MAX_TERMS: usize = 16;

/// A dimension: a known number, or a symbolic expression in normal form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dim {
    /// A known number.
    Const(i64),
    /// `constant + sum(coefficient * monomial)`. Canonical: the terms are
    /// non-empty, no coefficient is 0, no exponent is 0, and the monomials
    /// are distinct keys of a `BTreeMap`. A sum with nothing left to add is
    /// a [`Dim::Const`] instead.
    Poly {
        constant: i64,
        terms: BTreeMap<Monomial, i64>,
    },
}

impl From<i64> for Dim {
    fn from(value: i64) -> Self {
        Dim::Const(value)
    }
}

impl Dim {
    /// A single symbol, `batch`.
    pub fn sym(name: Sym) -> Dim {
        let mut terms = BTreeMap::new();
        terms.insert([(name, 1)].into_iter().collect(), 1);
        Dim::Poly { constant: 0, terms }
    }

    /// The number, if this is one.
    pub fn as_const(&self) -> Option<i64> {
        match self {
            Dim::Const(value) => Some(*value),
            Dim::Poly { .. } => None,
        }
    }

    /// The sum; `None` on overflow, or past [`MAX_TERMS`] monomials. Terms
    /// that cancel are dropped, and a sum with nothing left is a number
    /// again.
    pub fn add(&self, other: &Dim) -> Option<Dim> {
        let (mut constant, mut terms) = match self {
            Dim::Const(value) => (*value, BTreeMap::new()),
            Dim::Poly { constant, terms } => (*constant, terms.clone()),
        };
        match other {
            Dim::Const(value) => constant = constant.checked_add(*value)?,
            Dim::Poly {
                constant: other_constant,
                terms: other_terms,
            } => {
                constant = constant.checked_add(*other_constant)?;
                for (monomial, coefficient) in other_terms {
                    match terms.entry(monomial.clone()) {
                        Entry::Occupied(mut entry) => {
                            let existing = entry.get_mut();
                            *existing = existing.checked_add(*coefficient)?;
                        }
                        Entry::Vacant(entry) => {
                            entry.insert(*coefficient);
                        }
                    }
                }
            }
        }
        Self::normalize(constant, terms)
    }

    /// The product, distributed in full before any check; `None` on
    /// overflow, on exponents past what a `u32` holds, or past
    /// [`MAX_TERMS`] monomials.
    pub fn mul(&self, other: &Dim) -> Option<Dim> {
        let mut product: BTreeMap<Monomial, i64> = BTreeMap::new();
        let lefts = self.factors();
        let rights = other.factors();
        for (left, left_coefficient) in &lefts {
            for (right, right_coefficient) in &rights {
                let coefficient = left_coefficient.checked_mul(*right_coefficient)?;
                // The product of two monomials adds the exponents of shared
                // symbols; the empty monomial is the plain constant.
                let mut monomial = left.clone();
                for (name, power) in right {
                    match monomial.entry(name.clone()) {
                        Entry::Occupied(mut entry) => {
                            let existing = entry.get_mut();
                            *existing = existing.checked_add(*power)?;
                        }
                        Entry::Vacant(entry) => {
                            entry.insert(*power);
                        }
                    }
                }
                match product.entry(monomial) {
                    Entry::Occupied(mut entry) => {
                        let existing = entry.get_mut();
                        *existing = existing.checked_add(coefficient)?;
                    }
                    Entry::Vacant(entry) => {
                        entry.insert(coefficient);
                    }
                }
            }
        }
        Self::normalize(0, product)
    }

    /// The negation; `None` on `i64::MIN`.
    pub fn neg(&self) -> Option<Dim> {
        match self {
            Dim::Const(value) => value.checked_neg().map(Dim::Const),
            Dim::Poly { constant, terms } => {
                let terms: Option<BTreeMap<Monomial, i64>> = terms
                    .iter()
                    .map(|(monomial, coefficient)| {
                        Some((monomial.clone(), coefficient.checked_neg()?))
                    })
                    .collect();
                Self::normalize(constant.checked_neg()?, terms?)
            }
        }
    }

    /// The quotient, only when it is provably exact; `None` otherwise, since
    /// a guessed quotient is a wrong dimension. Exactly two cases:
    ///
    /// - `b` is a nonzero [`Dim::Const`]: the constant and every coefficient
    ///   of `a` divide without remainder.
    /// - `a` and `b` are each a single term with no constant: every exponent
    ///   of `b`'s monomial is at most `a`'s, and `b`'s coefficient divides
    ///   `a`'s. The residual monomial carries the quotient coefficient, and
    ///   when the monomials cancel entirely the answer is a number:
    ///   `(16384 * batch) / (2048 * batch)` is `8`. Canceling a symbol
    ///   presumes it is not 0, as the runtime's own `reshape` does.
    ///
    /// A divisor that is a sum, a `Const(0)` divisor, and any inexact case
    /// give up.
    pub fn div_exact(a: &Dim, b: &Dim) -> Option<Dim> {
        if let Dim::Const(divisor) = b {
            return Self::div_by_constant(a, *divisor);
        }
        let Dim::Poly {
            constant: b_constant,
            terms: b_terms,
        } = b
        else {
            return None;
        };
        // The divisor must be a single term with no constant; one with a zero
        // coefficient cannot exist by the invariants, and would give up below
        // anyway.
        if *b_constant != 0 || b_terms.len() != 1 {
            return None;
        }
        let (divisor, divisor_coefficient) = b_terms.iter().next()?;
        // The dividend must be a single term too, or a quotient out of the
        // polynomials is being asked for.
        let Dim::Poly {
            constant: a_constant,
            terms: a_terms,
        } = a
        else {
            return None;
        };
        if *a_constant != 0 || a_terms.len() != 1 {
            return None;
        }
        let (dividend, dividend_coefficient) = a_terms.iter().next()?;
        if dividend_coefficient.checked_rem(*divisor_coefficient)? != 0 {
            return None;
        }
        let coefficient = dividend_coefficient.checked_div(*divisor_coefficient)?;
        // What the divisor does not cancel: every exponent of the divisor has
        // to be met by the dividend's.
        let mut residual = dividend.clone();
        for (name, power) in divisor {
            let existing = residual.get_mut(name)?;
            if *existing < *power {
                return None;
            }
            *existing -= *power;
        }
        residual.retain(|_, power| *power != 0);
        if residual.is_empty() {
            return Some(Dim::Const(coefficient));
        }
        let mut quotient = BTreeMap::new();
        quotient.insert(residual, coefficient);
        Self::normalize(0, quotient)
    }

    /// The first case of [`Dim::div_exact`]: every coefficient, the plain
    /// constant included, must divide `divisor` without remainder. A zero
    /// divisor gives up.
    fn div_by_constant(a: &Dim, divisor: i64) -> Option<Dim> {
        if divisor == 0 {
            return None;
        }
        let mut quotient = BTreeMap::new();
        let constant = match a {
            Dim::Const(value) => *value,
            Dim::Poly { constant, terms } => {
                for (monomial, coefficient) in terms {
                    if coefficient.checked_rem(divisor)? != 0 {
                        return None;
                    }
                    quotient.insert(monomial.clone(), coefficient.checked_div(divisor)?);
                }
                *constant
            }
        };
        if constant.checked_rem(divisor)? != 0 {
            return None;
        }
        Self::normalize(constant.checked_div(divisor)?, quotient)
    }

    /// The summands of a `Dim` as `coefficient * monomial` pairs, the plain
    /// constant as a pair with the empty monomial. `Const(0)` has none, so
    /// that it multiplies to `0`.
    fn factors(&self) -> Vec<(Monomial, i64)> {
        match self {
            Dim::Const(value) => {
                if *value == 0 {
                    Vec::new()
                } else {
                    vec![(Monomial::new(), *value)]
                }
            }
            Dim::Poly { constant, terms } => {
                let mut factors: Vec<(Monomial, i64)> = terms
                    .iter()
                    .map(|(monomial, coefficient)| (monomial.clone(), *coefficient))
                    .collect();
                if *constant != 0 {
                    factors.push((Monomial::new(), *constant));
                }
                factors
            }
        }
    }

    /// The single path to a `Dim`, and the keeper of the canonical form: drop
    /// zero coefficients, fold the plain constant, give up (`None`) when a
    /// fold overflows or more than [`MAX_TERMS`] monomials remain (the
    /// constant is folded, not counted), and answer a [`Dim::Const`] when no
    /// term is left.
    fn normalize(constant: i64, terms: BTreeMap<Monomial, i64>) -> Option<Dim> {
        let mut constant = constant;
        let mut kept: BTreeMap<Monomial, i64> = BTreeMap::new();
        for (monomial, coefficient) in terms {
            if coefficient == 0 {
                continue;
            }
            if monomial.is_empty() {
                constant = constant.checked_add(coefficient)?;
            } else {
                kept.insert(monomial, coefficient);
            }
        }
        if kept.len() > MAX_TERMS {
            return None;
        }
        if kept.is_empty() {
            return Some(Dim::Const(constant));
        }
        Some(Dim::Poly {
            constant,
            terms: kept,
        })
    }
}

/// The sum of a monomial's exponents: `p * p` has degree 2, a plain constant
/// has degree 0. Wide enough that a sum of realistic exponents cannot spill.
fn degree(monomial: &Monomial) -> u64 {
    monomial.values().map(|power| u64::from(*power)).sum()
}

/// One summand of a sum: ` + ` before it, ` - ` when its coefficient is
/// negative (`-` alone when it comes first), the `1 *` of `1 * batch` left
/// out, the monomial as its symbols, each repeated by its exponent:
/// `p * p`. A plain constant is only its magnitude.
fn write_summand(
    f: &mut fmt::Formatter,
    monomial: &Monomial,
    coefficient: i64,
    first: &mut bool,
) -> fmt::Result {
    if *first {
        *first = false;
        if coefficient < 0 {
            f.write_str("-")?;
        }
    } else {
        f.write_str(if coefficient < 0 { " - " } else { " + " })?;
    }
    let magnitude = coefficient.unsigned_abs();
    if monomial.is_empty() {
        return write!(f, "{magnitude}");
    }
    if magnitude != 1 {
        write!(f, "{magnitude} * ")?;
    }
    let mut symbol = true;
    for (name, power) in monomial {
        for _ in 0..*power {
            if !symbol {
                f.write_str(" * ")?;
            }
            write!(f, "{name}")?;
            symbol = false;
        }
    }
    Ok(())
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Dim::Const(value) => write!(f, "{value}"),
            Dim::Poly { constant, terms } => {
                // Higher total degree first, monomials in map order within a
                // degree, and the plain constant last: `p * p + 2 * batch`.
                let mut ordered: Vec<(&Monomial, &i64)> = terms.iter().collect();
                ordered.sort_by(|a, b| degree(b.0).cmp(&degree(a.0)).then(a.0.cmp(b.0)));
                let mut first = true;
                for (monomial, coefficient) in ordered {
                    write_summand(f, monomial, *coefficient, &mut first)?;
                }
                if *constant != 0 {
                    write_summand(f, &Monomial::new(), *constant, &mut first)?;
                }
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A symbol by name.
    fn symbol(name: &str) -> Dim {
        Dim::sym(name.into())
    }

    /// A number.
    fn number(value: i64) -> Dim {
        Dim::from(value)
    }

    /// A monomial, as `{name: power, …}`.
    fn monomial(items: &[(&str, u32)]) -> Monomial {
        items
            .iter()
            .map(|(name, power)| (Rc::from(*name), *power))
            .collect()
    }

    /// A sum of distinct symbols.
    fn sum(names: &[&str]) -> Dim {
        names
            .iter()
            .fold(number(0), |total, name| total.add(&symbol(name)).unwrap())
    }

    /// A sum whose terms have all cancelled is a number again, and a dropped
    /// coefficient leaves the rest: `p - p` is `0`, `(batch + 1) - 1` is
    /// `batch`, and an empty sum normalizes to a `Const`.
    #[test]
    fn cancelled_terms_collapse_to_a_number() {
        let p = symbol("p");
        assert_eq!(p.add(&p.neg().unwrap()), Some(Dim::Const(0)));
        let batch = symbol("batch");
        assert_eq!(
            batch.add(&number(1)).unwrap().add(&number(-1)).unwrap(),
            batch
        );
        assert_eq!(Dim::normalize(5, BTreeMap::new()), Some(Dim::Const(5)));
    }

    /// Multiplying by `1` leaves a symbol alone, and the result is exactly
    /// the symbol: no lingering `1 *` coefficient, no wrapper.
    #[test]
    fn multiplying_by_one_leaves_a_symbol_alone() {
        let batch = symbol("batch");
        assert_eq!(number(1).mul(&batch), Some(batch.clone()));
        assert_eq!(batch.mul(&number(1)), Some(batch));
    }

    /// A product of sums built at once equals the same sum built term by
    /// term, and so does grouping a chain of products either way: the
    /// normal form flattens nested `mul` and nested `add` alike.
    #[test]
    fn a_product_of_sums_equals_its_distribution() {
        let (a, b, c, d) = (symbol("a"), symbol("b"), symbol("c"), symbol("d"));
        let grouped = a.add(&b).unwrap().mul(&c.add(&d).unwrap()).unwrap();
        let distributed = a
            .mul(&c)
            .unwrap()
            .add(&a.mul(&d).unwrap())
            .unwrap()
            .add(&b.mul(&c).unwrap())
            .unwrap()
            .add(&b.mul(&d).unwrap())
            .unwrap();
        assert_eq!(grouped, distributed);
        assert_eq!(grouped.to_string(), "a * c + a * d + b * c + b * d");
        assert_eq!(a.mul(&b).unwrap().mul(&c), a.mul(&b.mul(&c).unwrap()));
    }

    /// `p * p` is one monomial with exponent 2, not two `p`s multiplied and
    /// not two terms.
    #[test]
    fn a_symbol_times_itself_is_one_monomial() {
        let p = symbol("p");
        let product = p.mul(&p).unwrap();
        let mut terms = BTreeMap::new();
        terms.insert(monomial(&[("p", 2)]), 1);
        assert_eq!(product, Dim::Poly { constant: 0, terms });
        assert_eq!(product.to_string(), "p * p");
    }

    /// The exact text a `Dim` shows.
    #[test]
    fn shows_its_normal_form() {
        assert_eq!(number(8).to_string(), "8");
        assert_eq!(number(0).to_string(), "0");
        let batch = symbol("batch");
        let p = symbol("p");
        assert_eq!(batch.to_string(), "batch");
        assert_eq!(p.add(&number(1)).unwrap().to_string(), "p + 1");
        assert_eq!(p.add(&number(-1)).unwrap().to_string(), "p - 1");
        assert_eq!(p.neg().unwrap().to_string(), "-p");
        assert_eq!(number(16).mul(&batch).unwrap().to_string(), "16 * batch");
        let two_p = number(2).mul(&batch).unwrap();
        assert_eq!(
            p.mul(&p).unwrap().add(&two_p).unwrap().to_string(),
            "p * p + 2 * batch"
        );
    }

    /// The same expression built in either order is one value and prints one
    /// way, in the order of the normal form rather than of construction.
    #[test]
    fn order_of_build_changes_neither_value_nor_display() {
        let batch = symbol("batch");
        let p = symbol("p");
        let squared = p.mul(&p).unwrap();
        let twice = number(2).mul(&batch).unwrap();
        let one_way = squared.add(&twice).unwrap();
        let other = twice.add(&squared).unwrap();
        assert_eq!(one_way, other);
        assert_eq!(one_way.to_string(), "p * p + 2 * batch");
        assert_eq!(other.to_string(), "p * p + 2 * batch");
    }

    /// The case this is all for: the `-1` of a reshape to
    /// `[batch, 16, -1, 128]` of a `batch x 16 x 1024` tensor is
    /// `(16384 * batch) / (2048 * batch)`, a number.
    #[test]
    fn divides_the_reshape_case_exactly() {
        let batch = symbol("batch");
        let total = number(16384).mul(&batch).unwrap();
        let others = number(2048).mul(&batch).unwrap();
        assert_eq!(Dim::div_exact(&total, &others), Some(Dim::Const(8)));
    }

    /// Division by a nonzero constant is exact when every coefficient, the
    /// plain constant included, divides without remainder.
    #[test]
    fn divides_by_a_constant_when_every_coefficient_divides() {
        let batch = symbol("batch");
        assert_eq!(
            Dim::div_exact(&number(16).mul(&batch).unwrap(), &number(2)),
            number(8).mul(&batch)
        );
        let total = number(16).mul(&batch).unwrap().add(&number(4)).unwrap();
        assert_eq!(
            Dim::div_exact(&total, &number(2)),
            number(8).mul(&batch).unwrap().add(&number(2))
        );
        assert_eq!(Dim::div_exact(&number(16), &number(4)), Some(number(4)));
    }

    /// An undivisible coefficient, a dividend with a constant the divisor
    /// does not divide, and a number over a symbol are all inexact, and
    /// give up rather than guess.
    #[test]
    fn gives_up_when_division_is_inexact() {
        let batch = symbol("batch");
        assert_eq!(
            Dim::div_exact(&number(15).mul(&batch).unwrap(), &number(2)),
            None
        );
        assert_eq!(
            Dim::div_exact(
                &number(16).mul(&batch).unwrap().add(&number(1)).unwrap(),
                &number(2)
            ),
            None
        );
        assert_eq!(Dim::div_exact(&number(3), &number(2)), None);
        assert_eq!(Dim::div_exact(&number(8), &batch), None);
    }

    /// A divisor whose exponent the dividend does not carry is not exact;
    /// one it does cancels down to a symbol or a number.
    #[test]
    fn gives_up_when_an_exponent_is_short() {
        let batch = symbol("batch");
        let squared = batch.mul(&batch).unwrap();
        assert_eq!(Dim::div_exact(&batch, &squared), None);
        assert_eq!(Dim::div_exact(&squared, &batch), Some(batch.clone()));
        let p = symbol("p");
        assert_eq!(
            Dim::div_exact(
                &p.mul(&p).unwrap().mul(&batch).unwrap(),
                &p.mul(&batch).unwrap()
            ),
            Some(p)
        );
    }

    /// A divisor that is a sum is not one of the two exact cases, however
    /// tidy the quotient would look, and neither is a zero divisor.
    #[test]
    fn gives_up_on_a_sum_or_zero_divisor() {
        let batch = symbol("batch");
        assert_eq!(
            Dim::div_exact(&batch, &batch.add(&number(1)).unwrap()),
            None
        );
        // A single term over the same single term cancels to its coefficient
        // quotient, which here is 1 — a number, not a guess.
        let product = symbol("p").mul(&symbol("q")).unwrap();
        assert_eq!(Dim::div_exact(&product, &product), Some(number(1)));
        assert_eq!(
            Dim::div_exact(
                &symbol("p").mul(&symbol("q")).unwrap(),
                &symbol("p").add(&symbol("q")).unwrap()
            ),
            None
        );
        assert_eq!(Dim::div_exact(&number(16), &Dim::Const(0)), None);
        assert_eq!(
            Dim::div_exact(&number(16).mul(&batch).unwrap(), &Dim::Const(0)),
            None
        );
    }

    /// Past `MAX_TERMS` terms the product gives up; exactly at the cap it is
    /// kept. Sums are capped the same way, so an expression stays bounded.
    #[test]
    fn gives_up_past_the_term_cap() {
        let four = sum(&["a", "b", "c", "d"]);
        let other_four = sum(&["w", "x", "y", "z"]);
        let five = sum(&["e", "f", "g", "h", "i"]);
        assert!(four.mul(&other_four).is_some()); // 16 terms, at the cap
        assert_eq!(four.mul(&five), None); // 20 terms, past it
        assert_eq!(
            four.mul(&other_four).unwrap().to_string(),
            "a * w + a * x + a * y + a * z + b * w + b * x + b * y + b * z \
             + c * w + c * x + c * y + c * z + d * w + d * x + d * y + d * z"
        );
    }

    /// Overflow gives up, the way an unknown dimension does; it never wraps,
    /// not for a constant and not for a coefficient.
    #[test]
    fn gives_up_instead_of_wrapping() {
        assert_eq!(number(i64::MAX).add(&number(1)), None);
        assert_eq!(number(i64::MAX).mul(&number(2)), None);
        assert_eq!(number(i64::MIN).neg(), None);
        let twice_p = number(2).mul(&symbol("p")).unwrap();
        assert_eq!(number(i64::MAX).mul(&twice_p), None);
    }
}
