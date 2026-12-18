//! Executable design note. Run with rustc --edition 2021 --test memory_example.rs.
//! Takes already bound, ordered physical-use information. No knowledge of model names,
//! sequence lengths, denoising, or approximations. The binder guarantees each page is charged
//! once per pool and interval. Unordered uses on different streams must overlap until fenced.
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Pool {
    Gpu(u32),
    PinnedHost,
    HostTotal,
}

#[derive(Clone, Copy)]
struct Use {
    pool: Pool,
    storage: u32, // Identifies a physical backing extent, shared by its aliases.
    bytes: u64,   // Rounded size of the whole extent, never a view's logical length.
    start: u32,
    end: u32, // First reusable event, strictly after the last consumer.
}

struct Choice<'a> {
    work: &'a [Use],
    predicted_us: u64,
}
type Bytes = BTreeMap<Pool, u64>;

#[derive(Debug, PartialEq, Eq)]
enum Fault {
    InvalidUse,
    Overflow,
    MissingBudget(Pool),
}

fn peaks(uses: &[Use]) -> Result<Bytes, Fault> {
    let mut sizes = BTreeMap::new();
    let mut events = Vec::new();
    for u in uses {
        if u.start >= u.end || u.bytes == 0 {
            return Err(Fault::InvalidUse);
        }
        let key = (u.pool, u.storage);
        if sizes
            .insert(key, u.bytes)
            .is_some_and(|prev| prev != u.bytes)
        {
            return Err(Fault::InvalidUse);
        }
        events.push((u.start, true, key));
        events.push((u.end, false, key));
    }
    events.sort_unstable(); // Releases before reuses at the same proven fence.
    let mut counts = BTreeMap::new();
    let mut now = Bytes::new();
    let mut high = Bytes::new();
    for (_, begin, key) in events {
        let n = counts.entry(key).or_insert(0u64);
        if begin {
            *n = n.checked_add(1).ok_or(Fault::Overflow)?;
            if *n != 1 {
                continue;
            }
        } else {
            *n = n.checked_sub(1).ok_or(Fault::InvalidUse)?;
            if *n != 0 {
                continue;
            }
        }
        let pool = key.0;
        let charges = [
            Some(pool),
            (pool == Pool::PinnedHost).then_some(Pool::HostTotal),
        ];
        for p in charges.into_iter().flatten() {
            let amount = now.entry(p).or_default();
            *amount = if begin {
                amount.checked_add(sizes[&key]).ok_or(Fault::Overflow)?
            } else {
                amount.checked_sub(sizes[&key]).ok_or(Fault::InvalidUse)?
            };
            let peak = high.entry(p).or_default();
            *peak = (*peak).max(*amount);
        }
    }
    Ok(high)
}

// Only quality-equivalent choices from an operation lowerer may enter this function.
// None means no supplied plan currently fits. It does not prove physical impossibility.
fn select(plans: &[Choice<'_>], limits: &Bytes) -> Result<Option<usize>, Fault> {
    let mut best = None;
    let mut unknown = None;
    for (i, candidate) in plans.iter().enumerate() {
        let mut fits = true;
        for (pool, used) in peaks(candidate.work)? {
            match limits.get(&pool) {
                Some(&limit) if used <= limit => (),
                Some(_) => fits = false,
                None => {
                    unknown = Some(pool);
                    fits = false;
                }
            }
        }
        let score = (candidate.predicted_us, i);
        if fits && best.is_none_or(|b| score < b) {
            best = Some(score);
        }
    }
    match (best, unknown) {
        (Some((_, i)), _) => Ok(Some(i)),
        (None, Some(pool)) => Err(Fault::MissingBudget(pool)),
        _ => Ok(None),
    }
}

#[cfg(test)]
mod examples {
    use super::*;
    use Pool::*;
    const MIB: u64 = 1 << 20;
    fn span(pool: Pool, storage: u32, bytes: u64, start: u32, end: u32) -> Use {
        Use {
            pool,
            storage,
            bytes,
            start,
            end,
        }
    }

    #[test]
    fn image_overlap_is_derived_from_the_four_allocations() {
        let rows = 16384 + 1280;
        let width = rows * 3072 * 2;
        let uses = [
            span(Gpu(0), 0, width, 0, 5),            // normalized
            span(Gpu(0), 1, width, 1, 6),            // attention output
            span(Gpu(0), 2, width, 2, 6),            // feed-forward output
            span(Gpu(0), 3, rows * 18432 * 2, 3, 4), // intermediate
        ];
        assert_eq!(peaks(&uses).unwrap()[&Gpu(0)], 976_748_544);
    }

    #[test]
    fn video_denoise_then_decode_also_charges_transfer_overlap() {
        let uses = [
            span(Gpu(0), 1, 100, 0, 4),
            span(Gpu(1), 1, 100, 0, 4),
            span(Gpu(0), 2, 40, 3, 5), // gathered state survives into decode
            span(Gpu(0), 3, 160, 4, 5), // only after denoise
            span(PinnedHost, 9, 60, 0, 2),
            span(HostTotal, 10, 50, 1, 3),
        ];
        assert_eq!(
            peaks(&uses).unwrap(),
            Bytes::from([
                (Gpu(0), 200),
                (Gpu(1), 100),
                (PinnedHost, 60),
                (HostTotal, 110),
            ])
        );
    }

    #[test]
    fn kv_aliases_are_shared_but_growing_kv_needs_a_grant() {
        let shared = span(Gpu(2), 1, 16 * MIB, 0, 5);
        let uses = [
            shared,
            span(Gpu(2), 1, 16 * MIB, 1, 4),
            span(Gpu(2), 2, 8 * MIB, 3, 5),
        ];
        let plans = [Choice {
            work: &uses,
            predicted_us: 500,
        }];
        assert_eq!(select(&plans, &Bytes::from([(Gpu(2), 23 * MIB)])), Ok(None));
        assert_eq!(
            select(&plans, &Bytes::from([(Gpu(2), 24 * MIB)])),
            Ok(Some(0))
        );
    }

    #[test]
    fn a_plan_must_fit_all_ranks_at_once() {
        let a = [span(Gpu(0), 1, 4, 0, 1), span(Gpu(1), 1, 9, 0, 1)];
        let b = [span(Gpu(0), 1, 9, 0, 1), span(Gpu(1), 1, 4, 0, 1)];
        let c = [span(Gpu(0), 1, 6, 0, 1), span(Gpu(1), 1, 6, 0, 1)];
        let plans = [
            Choice {
                work: &a,
                predicted_us: 100,
            },
            Choice {
                work: &b,
                predicted_us: 120,
            },
            Choice {
                work: &c,
                predicted_us: 150,
            },
        ];
        let limits = Bytes::from([(Gpu(0), 6), (Gpu(1), 6)]);
        assert_eq!(select(&plans[..2], &limits), Ok(None));
        assert_eq!(select(&plans, &limits), Ok(Some(2)));
        assert_eq!(
            select(&plans, &Bytes::from([(Gpu(0), 10)])),
            Err(Fault::MissingBudget(Gpu(1)))
        );
        assert_eq!(
            select(&plans, &Bytes::from([(Gpu(0), 10), (Gpu(1), 10)])),
            Ok(Some(0))
        );
    }

    #[test]
    fn invalid_intervals_aliases_and_overflow_are_rejected() {
        assert_eq!(peaks(&[span(Gpu(0), 1, 1, 2, 2)]), Err(Fault::InvalidUse));
        assert_eq!(
            peaks(&[span(Gpu(0), 1, 3, 0, 1), span(Gpu(0), 1, 4, 0, 1)]),
            Err(Fault::InvalidUse)
        );
        assert_eq!(
            peaks(&[span(Gpu(0), 1, u64::MAX, 0, 2), span(Gpu(0), 2, 1, 1, 2)]),
            Err(Fault::Overflow)
        );
    }
}
