//! Exact reduced rational arithmetic (`num / den`, `den > 0`, `gcd(|num|, den) == 1`),
//! matching Python's `fractions.Fraction` for zero-drift A/V clock synchronization.

use std::fmt;
use std::ops::{Add, Mul, Neg, Sub};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::{MediaError, Result};

/// Exact reduced rational number `num / den` (`den > 0`, `gcd(|num|, den) == 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "RawRational")]
pub struct Rational {
    num: i64,
    den: i64,
}

#[derive(Deserialize)]
struct RawRational {
    num: i64,
    den: i64,
}

impl TryFrom<RawRational> for Rational {
    type Error = MediaError;

    fn try_from(raw: RawRational) -> Result<Self> {
        Self::new(raw.num, raw.den)
    }
}

impl Default for Rational {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl Rational {
    pub const ZERO: Self = Self { num: 0, den: 1 };
    pub const ONE: Self = Self { num: 1, den: 1 };

    /// Construct a reduced rational `num / den`, returning an error if `den == 0` or on negation overflow.
    pub fn new(num: i64, den: i64) -> Result<Self> {
        if den == 0 {
            return Err(MediaError::Geometry(
                "Rational denominator cannot be zero".into(),
            ));
        }
        let (n, d) = if den < 0 {
            (
                num.checked_neg().ok_or_else(|| {
                    MediaError::Geometry("Rational numerator negation overflow".into())
                })?,
                den.checked_neg().ok_or_else(|| {
                    MediaError::Geometry("Rational denominator negation overflow".into())
                })?,
            )
        } else {
            (num, den)
        };
        if n == 0 {
            return Ok(Self::ZERO);
        }
        let g = gcd_u64(n.unsigned_abs(), d.unsigned_abs()) as i64;
        Ok(Self {
            num: n / g,
            den: d / g,
        })
    }

    /// Construct a reduced rational in a `const` context (`den` must be strictly positive).
    pub const fn from_ratio_const(num: i64, den: i64) -> Self {
        assert!(den > 0, "Rational::from_ratio_const requires den > 0");
        if num == 0 {
            return Self::ZERO;
        }
        let g = gcd_u64(num.unsigned_abs(), den.unsigned_abs()) as i64;
        Self {
            num: num / g,
            den: den / g,
        }
    }

    #[inline]
    pub const fn from_int(n: i64) -> Self {
        Self { num: n, den: 1 }
    }

    #[inline]
    pub const fn num(self) -> i64 {
        self.num
    }

    #[inline]
    pub const fn den(self) -> i64 {
        self.den
    }

    #[inline]
    pub const fn is_zero(self) -> bool {
        self.num == 0
    }

    #[inline]
    pub fn to_f64(self) -> f64 {
        (self.num as f64) / (self.den as f64)
    }

    pub fn checked_add(self, rhs: Self) -> Result<Self> {
        let lhs_term = i128::from(self.num)
            .checked_mul(i128::from(rhs.den))
            .ok_or_else(|| MediaError::Geometry("Rational add lhs overflow".into()))?;
        let rhs_term = i128::from(rhs.num)
            .checked_mul(i128::from(self.den))
            .ok_or_else(|| MediaError::Geometry("Rational add rhs overflow".into()))?;
        let n = lhs_term
            .checked_add(rhs_term)
            .ok_or_else(|| MediaError::Geometry("Rational add sum overflow".into()))?;
        let d = i128::from(self.den)
            .checked_mul(i128::from(rhs.den))
            .ok_or_else(|| MediaError::Geometry("Rational add den overflow".into()))?;
        from_i128_pair(n, d)
    }

    pub fn checked_sub(self, rhs: Self) -> Result<Self> {
        let lhs_term = i128::from(self.num)
            .checked_mul(i128::from(rhs.den))
            .ok_or_else(|| MediaError::Geometry("Rational sub lhs overflow".into()))?;
        let rhs_term = i128::from(rhs.num)
            .checked_mul(i128::from(self.den))
            .ok_or_else(|| MediaError::Geometry("Rational sub rhs overflow".into()))?;
        let n = lhs_term
            .checked_sub(rhs_term)
            .ok_or_else(|| MediaError::Geometry("Rational sub diff overflow".into()))?;
        let d = i128::from(self.den)
            .checked_mul(i128::from(rhs.den))
            .ok_or_else(|| MediaError::Geometry("Rational sub den overflow".into()))?;
        from_i128_pair(n, d)
    }

    pub fn checked_mul(self, rhs: Self) -> Result<Self> {
        let n = i128::from(self.num)
            .checked_mul(i128::from(rhs.num))
            .ok_or_else(|| MediaError::Geometry("Rational mul num overflow".into()))?;
        let d = i128::from(self.den)
            .checked_mul(i128::from(rhs.den))
            .ok_or_else(|| MediaError::Geometry("Rational mul den overflow".into()))?;
        from_i128_pair(n, d)
    }

    /// Exact ceiling integer (`math.ceil(Fraction)`).
    pub fn ceil(self) -> i64 {
        let q = self.num.div_euclid(self.den);
        let r = self.num.rem_euclid(self.den);
        if r > 0 { q + 1 } else { q }
    }

    /// Exact floor integer (`math.floor(Fraction)`).
    pub fn floor(self) -> i64 {
        self.num.div_euclid(self.den)
    }

    /// Exact round-half-to-even (banker's rounding, matching Python 3 `round(Fraction)`).
    pub fn round_ties_to_even(self) -> i64 {
        let q = self.num.div_euclid(self.den);
        let r = self.num.rem_euclid(self.den);
        let twice_r = i128::from(r) * 2;
        let den = i128::from(self.den);
        match twice_r.cmp(&den) {
            std::cmp::Ordering::Less => q,
            std::cmp::Ordering::Greater => q + 1,
            std::cmp::Ordering::Equal => {
                if q % 2 == 0 {
                    q
                } else {
                    q + 1
                }
            }
        }
    }

    /// Returns `true` when `self` is in canonical reduced form, `self.den` divides `denom_divides`,
    /// and `self` lies in `[-bound, +bound]`.
    #[inline]
    pub fn is_on_bounded_grid(self, denom_divides: i64, bound: Self) -> bool {
        let canonical = self.den > 0
            && ((self.num == 0 && self.den == 1)
                || gcd_u64(self.num.unsigned_abs(), self.den.unsigned_abs()) == 1);
        canonical
            && denom_divides > 0
            && denom_divides % self.den == 0
            && self >= -bound
            && self <= bound
    }

    /// Convert exact rational tick bounds `[start_ticks, end_ticks)` into banker-rounded PCM
    /// sample indices `[start_sample, end_sample)` at `sample_rate` Hz and `ticks_per_sec` ticks/s.
    pub fn audio_sample_range(
        start_ticks: Self,
        end_ticks: Self,
        sample_rate: u32,
        ticks_per_sec: u32,
    ) -> Result<(usize, usize)> {
        if start_ticks < Self::ZERO {
            return Err(MediaError::Geometry(
                "audio_sample_range start_ticks cannot be negative".into(),
            ));
        }
        if end_ticks < start_ticks {
            return Err(MediaError::Geometry(
                "audio_sample_range end_ticks must be >= start_ticks".into(),
            ));
        }
        if ticks_per_sec == 0 {
            return Err(MediaError::Geometry(
                "audio_sample_range ticks_per_sec must be positive".into(),
            ));
        }
        let per_tick = Self::new(i64::from(sample_rate), i64::from(ticks_per_sec))?;
        let s_idx = start_ticks.checked_mul(per_tick)?.round_ties_to_even();
        let e_idx = end_ticks.checked_mul(per_tick)?.round_ties_to_even();
        let s_u = usize::try_from(s_idx)
            .map_err(|_| MediaError::Geometry("audio start sample index overflow".into()))?;
        let e_u = usize::try_from(e_idx)
            .map_err(|_| MediaError::Geometry("audio end sample index overflow".into()))?;
        Ok((s_u, e_u))
    }
}

impl Ord for Rational {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let lhs = i128::from(self.num) * i128::from(other.den);
        let rhs = i128::from(other.num) * i128::from(self.den);
        lhs.cmp(&rhs)
    }
}

impl PartialOrd for Rational {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Neg for Rational {
    type Output = Self;

    fn neg(self) -> Self {
        Self {
            num: -self.num,
            den: self.den,
        }
    }
}

impl Add for Rational {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        self.checked_add(rhs)
            .expect("Rational addition overflowed i64")
    }
}

impl Sub for Rational {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        self.checked_sub(rhs)
            .expect("Rational subtraction overflowed i64")
    }
}

impl Mul for Rational {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        self.checked_mul(rhs)
            .expect("Rational multiplication overflowed i64")
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

impl FromStr for Rational {
    type Err = MediaError;

    fn from_str(s: &str) -> Result<Self> {
        let trimmed = s.trim();
        if let Some((a, b)) = trimmed.split_once('/') {
            let num: i64 = a.trim().parse().map_err(|e| {
                MediaError::Geometry(format!("invalid rational numerator in {s:?}: {e}"))
            })?;
            let den: i64 = b.trim().parse().map_err(|e| {
                MediaError::Geometry(format!("invalid rational denominator in {s:?}: {e}"))
            })?;
            Self::new(num, den)
        } else {
            let num: i64 = trimmed
                .parse()
                .map_err(|e| MediaError::Geometry(format!("invalid rational {s:?}: {e}")))?;
            Ok(Self::from_int(num))
        }
    }
}

const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    if a == 0 { 1 } else { a }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn from_i128_pair(n: i128, d: i128) -> Result<Rational> {
    if d == 0 {
        return Err(MediaError::Geometry(
            "Rational denominator cannot be zero".into(),
        ));
    }
    if n == 0 {
        return Ok(Rational::ZERO);
    }
    let (n, d) = if d < 0 { (-n, -d) } else { (n, d) };
    let g = gcd_u128(n.unsigned_abs(), d.unsigned_abs()) as i128;
    let rn = i64::try_from(n / g)
        .map_err(|_| MediaError::Geometry("Rational numerator overflow".into()))?;
    let rd = i64::try_from(d / g)
        .map_err(|_| MediaError::Geometry("Rational denominator overflow".into()))?;
    Ok(Rational { num: rn, den: rd })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rational_reduction_rounding_arithmetic_and_parsing() {
        assert!(Rational::new(1, 0).is_err());
        assert_eq!(Rational::new(0, -7).unwrap(), Rational::ZERO);
        assert_eq!(Rational::new(6, -9).unwrap(), Rational::new(-2, 3).unwrap());
        assert_eq!(Rational::from_ratio_const(40, 24), Rational::new(5, 3).unwrap());

        // Banker's rounding (ties to even), ceil, floor
        assert_eq!(Rational::new(1, 2).unwrap().round_ties_to_even(), 0);
        assert_eq!(Rational::new(3, 2).unwrap().round_ties_to_even(), 2);
        assert_eq!(Rational::new(5, 2).unwrap().round_ties_to_even(), 2);
        assert_eq!(Rational::new(-1, 2).unwrap().round_ties_to_even(), 0);
        assert_eq!(Rational::new(-3, 2).unwrap().round_ties_to_even(), -2);
        assert_eq!(Rational::new(7, 3).unwrap().ceil(), 3);
        assert_eq!(Rational::new(7, 3).unwrap().floor(), 2);
        assert_eq!(Rational::new(-7, 3).unwrap().ceil(), -2);
        assert_eq!(Rational::new(-7, 3).unwrap().floor(), -3);

        // Arithmetic & ordering
        let a = Rational::new(5, 3).unwrap();
        let b = Rational::new(1, 3).unwrap();
        assert_eq!(a + b, Rational::from_int(2));
        assert_eq!(a - b, Rational::new(4, 3).unwrap());
        assert_eq!(a * Rational::new(3, 5).unwrap(), Rational::ONE);
        assert!(b < a);

        // Display & FromStr
        assert_eq!(Rational::from_int(4).to_string(), "4");
        assert_eq!(Rational::new(-2, 3).unwrap().to_string(), "-2/3");
        assert_eq!("-4/6".parse::<Rational>().unwrap(), Rational::new(-2, 3).unwrap());
        assert_eq!("42".parse::<Rational>().unwrap(), Rational::from_int(42));
        assert!("1/0".parse::<Rational>().is_err());

        // Serde deserialization canonicalizes reduced form and rejects zero / overflow denominators.
        let r_unreduced: Rational = serde_json::from_str(r#"{"num": 2, "den": 6}"#).unwrap();
        assert_eq!((r_unreduced.num(), r_unreduced.den()), (1, 3));
        let r_neg_den: Rational = serde_json::from_str(r#"{"num": 1, "den": -3}"#).unwrap();
        assert_eq!((r_neg_den.num(), r_neg_den.den()), (-1, 3));
        let r_zero: Rational = serde_json::from_str(r#"{"num": 0, "den": 5}"#).unwrap();
        assert_eq!((r_zero.num(), r_zero.den()), (0, 1));
        assert!(serde_json::from_str::<Rational>(r#"{"num": 1, "den": 0}"#).is_err());
        assert!(serde_json::from_str::<Rational>(r#"{"num": 1, "den": -9223372036854775808}"#).is_err());
    }
}
