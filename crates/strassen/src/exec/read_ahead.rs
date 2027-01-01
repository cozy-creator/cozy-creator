//! What [`super::dma_stage::DmaRing`] reads before it's asked for: the weights that every step copies in, block by block, round and
//! round over the steps.
//!
//! Only the reading runs ahead. Where the bytes go on the card is said when their block's turn has come, by the thread that also
//! starts the copies, records their events and launches the kernels. So nothing changes in the order of a stream.

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::ops::Range;

use super::dma_stage::{CopyPart, DmaRingBackend, Filling, UploadSource};
use super::graph::WeightRef;

/// A stretch of a block's bytes, in the order in which they are queued.
pub(crate) struct Read {
    pub(crate) src: UploadSource,
    pub(crate) len: usize,
    /// Work for the card follows it, such as a LoRA's merge, which waits for all before it. So what comes next goes into another piece.
    pub(crate) ends: bool,
}

/// Says what is read for a block. What can't be read ahead isn't in it.
pub(crate) type ReadsOf = Box<dyn Fn(&[WeightRef]) -> Vec<Read> + Send>;

/// Of blocks of these sizes that every step reads in turn, those that stay in RAM, where `room` is less than all of them. The page cache by
/// itself keeps what was read last, which in a round is what's needed last. Each block has a rank of its own, and the ranks lie evenly in the
/// round (the golden section's multiples), so the disk brings about as much at any time, and with less room some leave but no others come.
pub(super) fn stay_in_ram(sizes: &[u64], room: u64) -> Vec<bool> {
    let mut by_rank: Vec<usize> = (0..sizes.len()).collect();
    by_rank.sort_by_key(|&at| (at as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let (mut stay, mut kept) = (vec![false; sizes.len()], 0);
    for at in by_rank {
        kept += sizes[at];
        if kept > room {
            break;
        }
        stay[at] = true;
    }
    stay
}

pub(super) struct Ahead<B: DmaRingBackend> {
    round: Vec<Vec<WeightRef>>,
    /// Which of them stay in RAM. The others leave it once they're read, as soon as it's sure that they come again and again.
    stay: Vec<bool>,
    comes_again: bool,
    reads_of: ReadsOf,
    /// The block whose turn it is, counted on from round to round.
    turn: u64,
    /// Pieces that are read or being read, in the order they'll be asked for.
    pieces: VecDeque<AheadPiece<B>>,
    next: Next,
}

/// Where reading goes on.
struct Next {
    turn: u64,
    /// Of that block, once it has been asked for.
    reads: Option<VecDeque<Read>>,
}

pub(super) struct AheadPiece<B: DmaRingBackend> {
    turn: u64,
    pub(super) filling: Filling<B::Slot>,
    /// What lies in it and hasn't been asked for.
    reads: VecDeque<(UploadSource, Range<usize>)>,
    /// Its last read ends it, see [`Read::ends`].
    ends: bool,
    pub(super) parts: Vec<CopyPart<B::Dst>>,
}

/// What a piece is to be filled with.
pub(super) struct Fill {
    turn: u64,
    reads: Vec<(UploadSource, Range<usize>)>,
    ends: bool,
    stays: bool,
}

impl<B: DmaRingBackend> Ahead<B> {
    pub(super) fn new(round: Vec<Vec<WeightRef>>, stay: Vec<bool>, reads_of: ReadsOf) -> Self {
        Self { round, stay, comes_again: false, reads_of, turn: 0, pieces: VecDeque::new(), next: Next { turn: 0, reads: None } }
    }

    pub(super) fn is_of<'a>(&self, round: impl Iterator<Item = &'a Vec<WeightRef>>) -> bool {
        round.eq(&self.round)
    }

    fn block(&self, turn: u64) -> &[WeightRef] {
        &self.round[(turn % self.round.len() as u64) as usize]
    }

    /// The next step copies in the same: it's a round. What goes through once, such as a prompt, leaves the page cache as it finds it.
    pub(super) fn comes_again(&mut self) {
        self.comes_again = true;
    }

    fn stays(&self, turn: u64) -> bool {
        !self.comes_again || self.stay.get((turn % self.round.len() as u64) as usize).copied().unwrap_or(true)
    }

    /// Whether the block whose turn it is stays in RAM.
    pub(super) fn this_stays(&self) -> bool {
        self.stays(self.turn)
    }

    /// It's the turn of `weights`. Returns the pieces of blocks that were passed over. False if the round hasn't got them.
    pub(super) fn turn_to(&mut self, weights: &[WeightRef]) -> (bool, Vec<AheadPiece<B>>) {
        let turns = self.turn..self.turn + self.round.len() as u64;
        let Some(turn) = turns.into_iter().find(|&turn| self.block(turn) == weights) else { return (false, Vec::new()) };
        self.turn = turn;
        (true, self.passed_over())
    }

    /// The block whose turn it was has all it needs.
    pub(super) fn turn_is_over(&mut self) -> Vec<AheadPiece<B>> {
        self.turn += 1;
        self.passed_over()
    }

    fn passed_over(&mut self) -> Vec<AheadPiece<B>> {
        if self.next.turn < self.turn {
            self.next = Next { turn: self.turn, reads: None };
        }
        let keep = self.pieces.iter().position(|piece| piece.turn >= self.turn).unwrap_or(self.pieces.len());
        self.pieces.drain(..keep).collect()
    }

    /// Gives all pieces back. Reading begins again with the block whose turn it is.
    pub(super) fn forget(&mut self) -> Vec<AheadPiece<B>> {
        self.next = Next { turn: self.turn, reads: None };
        self.pieces.drain(..).collect()
    }

    /// Gives back the piece that is asked for last. It will be read again.
    pub(super) fn take_last(&mut self) -> Option<AheadPiece<B>> {
        // One that is partly asked for has bytes in it which are on their way.
        let mut last = self.pieces.pop_back_if(|piece| piece.parts.is_empty())?;
        if self.next.turn != last.turn {
            // Nothing of the block behind it was read after this piece.
            self.next = Next { turn: last.turn, reads: None };
        }
        let left = self.next.reads.get_or_insert_default();
        let mut ends = last.ends;
        for (src, range) in last.reads.drain(..).rev() {
            match left.front_mut() {
                Some(next) if !ends && src.skip(range.len()).is(&next.src) => (next.src, next.len) = (src, next.len + range.len()),
                _ => left.push_front(Read { src, len: range.len(), ends }),
            }
            ends = false;
        }
        Some(last)
    }

    fn reads(&self, turn: u64) -> VecDeque<Read> {
        (self.reads_of)(self.block(turn)).into()
    }

    /// What the next free piece of `bytes` gets. `None`: a whole round is read or on its way.
    pub(super) fn next_fill(&mut self, bytes: usize, align: usize) -> Option<Fill> {
        while self.next.turn < self.turn + self.round.len() as u64 {
            let turn = self.next.turn;
            if self.next.reads.is_none() {
                self.next.reads = Some(self.reads(turn));
            }
            let left = self.next.reads.as_mut().expect("asked for above");
            let (mut reads, mut used, mut ends) = (Vec::new(), 0, false);
            while !ends && used < bytes && let Some(read) = left.front_mut() {
                let n = read.len.min(bytes - used);
                reads.push((read.src.clone(), used..used + n));
                used = (used + n).next_multiple_of(align);
                (read.src, read.len) = (read.src.skip(n), read.len - n);
                if read.len == 0 {
                    ends = left.pop_front().is_some_and(|read| read.ends);
                }
            }
            if !reads.is_empty() {
                return Some(Fill { turn, reads, ends, stays: self.stays(turn) });
            }
            self.next = Next { turn: turn + 1, reads: None };
        }
        None
    }

    pub(super) fn is_filled_with(&mut self, Fill { turn, reads, ends, stays }: Fill, fill: impl FnOnce(Vec<(UploadSource, Range<usize>)>, bool) -> Filling<B::Slot>) {
        let filling = fill(reads.clone(), stays);
        self.pieces.push_back(AheadPiece { turn, filling, reads: reads.into(), ends, parts: Vec::new() });
    }

    /// Of the bytes that `src` begins with, how many lie in the next piece; that many then go to `dst`. 0: they aren't read ahead.
    pub(super) fn send(&mut self, dst: &B::Dst, dst_offset: usize, src: &UploadSource, len: usize) -> usize {
        let Some(piece) = self.pieces.front_mut().filter(|piece| piece.turn == self.turn) else { return 0 };
        let Some((read, range)) = piece.reads.front_mut().filter(|(read, _)| read.is(src)) else { return 0 };
        let n = range.len().min(len);
        piece.parts.push(CopyPart { dst: dst.clone(), dst_offset, offset: range.start, len: n });
        (*read, range.start) = (read.skip(n), range.start + n);
        if range.is_empty() {
            piece.reads.pop_front();
        }
        n
    }

    /// The next piece, if all in it has been asked for, or with `partly` if anything has.
    pub(super) fn take_sent(&mut self, partly: bool) -> Option<AheadPiece<B>> {
        self.pieces.pop_front_if(|piece| !piece.parts.is_empty() && (partly || piece.reads.is_empty()))
    }

    /// `len` bytes of `src` were read because they were asked for before their turn to be read ahead came.
    pub(super) fn is_read(&mut self, src: &UploadSource, len: usize) {
        if self.next.turn == self.turn {
            if self.next.reads.is_none() {
                self.next.reads = Some(self.reads(self.turn));
            }
            skip(self.next.reads.as_mut().expect("asked for above"), src, len);
        }
    }
}

/// Leaves out `len` bytes that begin with `src`, if they come next.
fn skip(reads: &mut VecDeque<Read>, src: &UploadSource, len: usize) {
    let Some(next) = reads.front_mut().filter(|next| next.src.is(src)) else { return };
    let n = len.min(next.len);
    (next.src, next.len) = (next.src.skip(n), next.len - n);
    if next.len == 0 {
        reads.pop_front();
    }
}

#[cfg(test)]
mod tests;
