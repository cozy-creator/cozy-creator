//! The one retry rule, for every request (object_store's and the AWS SDKs'). Asked again: what may answer next time, a
//! transport failure (no connection, a name that doesn't resolve, 30 s with no bytes, a body cut off) or a "not now"
//! answer (408, 425, 429, 499, 5xx but 501 and 505), after an exponential backoff with jitter or the wait the answer
//! states, capped ([`Backoff`]). Failed at once: every other answer (a 4xx is the server's refusal, in its own words), a
//! certificate that isn't trusted, an answer that can't be read. Only what is safe to repeat is asked again: a GET, HEAD,
//! PUT or DELETE, or a POST under an idempotency key or that sets what it names.
//! An attempt that moved bytes starts the count over; [`ATTEMPTS`] in a row that moved nothing end it, and a call a
//! person waits on ends within a minute whatever its attempts took.

use std::hash::{BuildHasher as _, RandomState};
use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::net::{shown, site, Client, GetError, HeaderMap};
use super::token::TokenProvider;
use crate::err::{Code, Refusal};

/// Attempts in a row that moved nothing before a request fails (object_store's `max_retries`).
pub const ATTEMPTS: usize = 10;

/// An answer that means "not now": 499 is a proxy's own dropped exchange (the Hub's blobs, run
/// 15391). 501 and 505 say the ask can never be answered.
pub(crate) fn weather(status: u16) -> bool {
    matches!(status, 408 | 425 | 429 | 499 | 500..=599) && !matches!(status, 501 | 505)
}

/// A failure the next attempt may not have.
pub(crate) fn transient(refusal: &Refusal) -> bool {
    matches!(refusal.code, Code::TRANSFER_FAILED | Code::HUB_UNREACHABLE | Code::FD_HEADROOM)
}

/// What a call a person waits on may take in all, attempts and pauses: past it the call fails with its last reason.
const CALL: Duration = Duration::from_secs(60);
/// The longest wait an answer's Retry-After is given.
const STATED: Duration = Duration::from_secs(60);

/// Where no connection came about of late, by origin, for all that this process asks on a person's own computer.
static UNREACHED: Mutex<BTreeMap<String, Instant>> = Mutex::new(BTreeMap::new());

/// A connection to `origin` came about, or `none` did.
pub fn unreached(origin: &str, none: bool) {
    let mut unreached = UNREACHED.lock().unwrap_or_else(PoisonError::into_inner);
    match none {
        true => drop(unreached.insert(origin.to_owned(), Instant::now())),
        false => drop(unreached.remove(origin)),
    }
}

/// Whether none did within the time that one is given ([`super::net::CONNECT`]): a computer without a network then waits for one
/// connection, not for one at every question.
pub fn just_unreached(origin: &str) -> bool {
    UNREACHED.lock().unwrap_or_else(PoisonError::into_inner).get(origin).is_some_and(|at| at.elapsed() < super::net::CONNECT)
}

/// The pauses between one ask's attempts, the same rule wherever cozy asks again: a pause that doubles to a
/// ceiling, lengthened by up to itself again at random but never past the ceiling, or the wait the answer states (at
/// most [`STATED`]); an attempt
/// that moved bytes starts the count over, and a fixed number in a row that moved nothing end it, or the time it was
/// given in all. Each pause is said.
pub struct Backoff {
    first: Duration,
    most: Duration,
    attempts: usize,
    next: Duration,
    made: usize,
    total_made: usize,
    began: Instant,
    within: Option<Duration>,
}

impl Backoff {
    /// A transfer's request: [`ATTEMPTS`] consecutive non-progress attempts, 100 ms doubling to
    /// 15 s, with no cumulative deadline or total-attempt cap (tfs-311: a slow link that moves
    /// bytes finishes).
    pub fn transfer() -> Backoff {
        Backoff::of(ATTEMPTS, Duration::from_millis(100), Duration::from_secs(15), None)
    }

    /// A call a person waits on: 5 attempts, about 1.5, 3, 6 and 12 s apart, and [`CALL`] in all.
    pub fn call() -> Backoff {
        Backoff::of(5, Duration::from_secs(1), Duration::from_secs(16), Some(CALL))
    }

    /// Work no one waits on (an output brought here, a report): 5 attempts, about 3, 6, 12 and 24 s apart.
    pub fn background() -> Backoff {
        Backoff::of(5, Duration::from_secs(2), Duration::from_secs(16), None)
    }

    fn of(attempts: usize, first: Duration, most: Duration, within: Option<Duration>) -> Backoff {
        Backoff {
            first,
            most,
            attempts,
            next: first,
            made: 1,
            total_made: 1,
            began: Instant::now(),
            within,
        }
    }

    /// How many attempts in a row may move nothing.
    pub fn attempts(&self) -> usize {
        self.attempts
    }

    /// The pause after a failed attempt (`moved`: it made progress; `stated`: the answer's
    /// Retry-After), or None once consecutive non-progress attempts (or a call's budget) are
    /// exhausted.
    pub fn after(&mut self, moved: bool, stated: Option<Duration>) -> Option<Duration> {
        if moved {
            (self.next, self.made) = (self.first, 1);
        }
        if self.made >= self.attempts {
            return None;
        }
        let pause = self.next;
        // A uniform fraction from the 53 high bits of a fresh random hash.
        let jitter = (RandomState::new().hash_one(()) >> 11) as f64 / (1u64 << 53) as f64;
        // Jitter never takes a pause past the ceiling: at 15 s it reached 30 (tfs-149).
        let pause = stated.map_or((pause + pause.mul_f64(jitter)).min(self.most), |stated| stated.min(STATED));
        // Another attempt would start past the time given in all.
        if self.within.is_some_and(|within| self.began.elapsed() + pause >= within) {
            return None;
        }
        self.made += 1;
        self.total_made += 1;
        self.next = (self.next * 2).min(self.most);
        Some(pause)
    }

    /// [`Backoff::after`] with the line that says it: `<why>; attempt 2/5 in 3 s`.
    pub fn again(&mut self, why: &str, moved: bool, stated: Option<Duration>) -> Option<(Duration, String)> {
        let pause = self.after(moved, stated)?;
        let wait = match pause.as_secs_f64() {
            s if s < 1.0 => format!("{s:.1}"),
            s => format!("{}", s.round() as u64),
        };
        Some((pause, format!("{why}; attempt {}/{} in {wait} s", self.made, self.attempts)))
    }

    /// A failed attempt at `url` as a log has it, whose next is in `pause`: the site and its answer's status (none: no whole answer came),
    /// never what was asked for or what was said of it.
    pub(crate) fn retried(&self, url: &str, status: Option<u16>, pause: Duration) -> String {
        let answer = status.map_or("no whole answer".to_owned(), |status| status.to_string());
        format!("{}: {answer}; attempt {}/{} in {:.1} s", site(url), self.made, self.attempts, pause.as_secs_f64())
    }

    /// The last failure's line once it's given up: `<why>, after 2 attempts in 62 s`.
    pub fn spent(&self, why: &str) -> String {
        format!("{why}, after {} attempts in {} s", self.total_made, self.began.elapsed().as_secs())
    }
}

/// Where [`get`] puts a body: each frame with the byte it starts at.
pub(crate) type Sink<'a> = dyn FnMut(u64, &[u8]) -> Result<(), Refusal> + Send + 'a;

/// GET `url` (`range`: from, and through) into `sink`, asked again by the rule from the byte reached;
/// a 200 to an open-ended ask starts the body over. The answer's headers, or the status of an answer
/// neither data nor weather.
pub(crate) async fn get(
    client: &Client,
    url: &str,
    headers: &[(String, String)],
    provider: Option<&dyn TokenProvider>,
    range: Option<(u64, Option<u64>)>,
    sink: &mut Sink<'_>,
) -> Result<Result<HeaderMap, u16>, GetError> {
    get_sized(client, url, headers, provider, range, sink, &mut |_| Ok(())).await
}

/// `get`, telling how long the whole is once an answer says it, before its bytes: who's told may refuse it.
pub(crate) async fn get_sized(
    client: &Client,
    url: &str,
    headers: &[(String, String)],
    provider: Option<&dyn TokenProvider>,
    range: Option<(u64, Option<u64>)>,
    sink: &mut Sink<'_>,
    sized: &mut (dyn FnMut(u64) -> Result<(), Refusal> + Send + '_),
) -> Result<Result<HeaderMap, u16>, GetError> {
    let (mut at, through) = range.unwrap_or((0, None));
    let mut backoff = Backoff::transfer();
    let mut attempts_made: u32 = 0;
    loop {
        attempts_made += 1;
        let from = at;
        let Weather { status, why, wait } = match attempt(client, url, headers, provider, &mut at, through, sink, sized, attempts_made >= 2).await {
            Ok(Ok(done)) => return Ok(done),
            Ok(Err(weather)) => weather,
            Err(GetError::Exchange(refusal)) if transient(&refusal) => refusal.into(),
            Err(error) => return Err(error),
        };
        let moved = at > from;
        match backoff.after(moved, wait) {
            Some(pause) => {
                tracing::info!(at, "{}", backoff.retried(url, status, pause));
                tokio::time::sleep(pause).await;
            }
            None => {
                let detail = backoff.spent(&why);
                return Err(GetError::Exchange(Refusal { code: Code::HUB_UNREACHABLE, detail }));
            }
        }
    }
}

/// Why an attempt may go better later: its answer's status, if it had one, and the wait it stated.
pub(crate) struct Weather {
    pub status: Option<u16>,
    pub why: String,
    pub wait: Option<Duration>,
}

impl From<Refusal> for Weather {
    fn from(refusal: Refusal) -> Weather {
        Weather { status: None, why: refusal.detail, wait: None }
    }
}

type Tried = Result<Result<HeaderMap, u16>, Weather>;

async fn attempt(
    client: &Client,
    url: &str,
    headers: &[(String, String)],
    provider: Option<&dyn TokenProvider>,
    at: &mut u64,
    through: Option<u64>,
    sink: &mut Sink<'_>,
    sized: &mut (dyn FnMut(u64) -> Result<(), Refusal> + Send + '_),
    fresh: bool,
) -> Result<Tried, GetError> {
    let mut headers = headers.to_vec();
    if *at > 0 || through.is_some() {
        let through = through.map_or(String::new(), |t| t.to_string());
        headers.push(("range".into(), format!("bytes={at}-{through}")));
    }
    let mut answer = match fresh {
        true => client.get_authorized_fresh(url, &headers, provider).await?,
        false => client.get_authorized(url, &headers, provider).await?,
    };
    let status = answer.status();
    match status {
        _ if weather(status) => {
            let wait = answer.stated_wait();
            return Ok(Err(Weather { status: Some(status), why: format!("GET {}: {status} {}", shown(url), answer.said().await), wait }));
        }
        200 if through.is_none() => *at = 0,
        206 if answer.content_range().is_some_and(|(first, _)| first == *at) => {}
        _ => return Ok(Ok(Err(status))),
    }
    let whole = match status {
        200 => answer.header("content-length").and_then(|length| length.parse().ok()),
        _ => answer.content_range().and_then(|(_, whole)| whole),
    };
    if let Some(whole) = whole {
        sized(whole).map_err(GetError::Caller)?;
    }
    loop {
        match answer.frame().await {
            Ok(Some(frame)) => {
                sink(*at, &frame).map_err(GetError::Caller)?;
                *at += frame.len() as u64;
            }
            Ok(None) => return Ok(Ok(Ok(answer.response.headers().clone()))),
            Err(refusal) => return Ok(Err(Weather { status: None, why: format!("GET {}: {}", shown(url), refusal.detail), wait: None })),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transfer_backoff_terminates_after_consecutive_non_progress_attempts() {
        let mut backoff = Backoff::transfer();
        let mut retries = 0;
        while backoff.after(false, None).is_some() {
            retries += 1;
            assert!(retries <= ATTEMPTS, "stalled retries must terminate within ATTEMPTS");
        }
        assert_eq!(retries, ATTEMPTS - 1);
    }

    #[test]
    fn transfer_backoff_allows_unlimited_progressing_retries_without_magic_deadline() {
        let mut backoff = Backoff::transfer();
        assert!(backoff.within.is_none(), "transfers must have no cumulative clock deadline (tfs-311)");
        for _ in 0..40 {
            assert!(
                backoff.after(true, None).is_some(),
                "a slow transfer that keeps moving bytes must never hit a magic attempt cap"
            );
        }
    }
}
