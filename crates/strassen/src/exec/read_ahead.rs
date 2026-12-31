//! Reads a file's pieces into RAM ahead of whoever asks for them, for weights that go round in a fixed order and don't fit in RAM.
//!
//! There are a few rooms, each for one piece. The process's reader threads fill them in the order the pieces will be asked for,
//! beginning anew after the last. A room given back gets the next piece as soon as its last one has been copied away, so reading
//! goes on while the card computes. The rooms are all the RAM this takes.

#![forbid(unsafe_code)]

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io;
use std::sync::{Arc, mpsc};

use super::dma_stage::on_reader;

pub(crate) trait Room: Send + 'static {
    /// The room's bytes, once nobody reads them any more.
    fn emptied(&mut self) -> io::Result<&mut [u8]>;
}

/// A piece by its name and where it lies in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    pub id: u32,
    pub offset: u64,
    pub bytes: usize,
}

pub(crate) struct ReadAhead<R: Room> {
    file: Arc<File>,
    round: Vec<Piece>,
    places: HashMap<u32, usize>,
    /// The piece the next free room gets.
    next: usize,
    coming: VecDeque<(usize, mpsc::Receiver<(R, io::Result<()>)>)>,
}

impl<R: Room> ReadAhead<R> {
    /// Begins to read at once. No more `rooms` are taken than there are pieces.
    pub(crate) fn new(file: Arc<File>, round: Vec<Piece>, rooms: Vec<R>) -> Self {
        let places = round.iter().enumerate().map(|(place, piece)| (piece.id, place)).collect();
        let mut this = Self { file, round, places, next: 0, coming: VecDeque::new() };
        for room in rooms.into_iter().take(this.round.len()) {
            this.give_back(room);
        }
        this
    }

    /// The room with piece `id` in it, waiting for it if need be. Pieces passed over are let go.
    pub(crate) fn take(&mut self, id: u32) -> io::Result<R> {
        let place = *self.places.get(&id).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no piece {id} is read ahead")))?;
        if !self.coming.iter().any(|(coming, _)| *coming == place) {
            // Whoever asks has jumped, after a run that was stopped for example.
            let rooms: Vec<_> = self.coming.drain(..).filter_map(|(_, room)| room.recv().ok()).collect();
            self.next = place;
            rooms.into_iter().for_each(|(room, _)| self.give_back(room));
        }
        while let Some((coming, room)) = self.coming.pop_front() {
            // A reader that panicked takes its room along.
            let Ok((room, read)) = room.recv() else { continue };
            if coming != place {
                self.give_back(room);
                continue;
            }
            return match read {
                Ok(()) => Ok(room),
                Err(err) => {
                    self.give_back(room);
                    Err(err)
                }
            };
        }
        Err(io::Error::other(format!("no room is left to read piece {id} into")))
    }

    /// Has the room filled with the next piece.
    pub(crate) fn give_back(&mut self, mut room: R) {
        let place = self.next;
        self.next = (place + 1) % self.round.len();
        let (piece, file) = (self.round[place], Arc::clone(&self.file));
        let (send, filled) = mpsc::sync_channel(1);
        self.coming.push_back((place, filled));
        on_reader(Box::new(move || {
            let read = room.emptied().and_then(|bytes| {
                let bytes = bytes.get_mut(..piece.bytes).ok_or(io::ErrorKind::InvalidInput)?;
                cozytensors::direct::read_file_exact_at(&file, bytes, piece.offset)
            });
            let _ = send.send((room, read));
        }));
    }
}

impl<R: Room> Drop for ReadAhead<R> {
    /// The rooms go where the caller lets go of them, not on a reader's thread.
    fn drop(&mut self) {
        for (_, room) in self.coming.drain(..) {
            let _ = room.recv();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    struct Ram {
        bytes: Vec<u8>,
        made: Arc<AtomicUsize>,
    }

    impl Room for Ram {
        fn emptied(&mut self) -> io::Result<&mut [u8]> {
            Ok(&mut self.bytes)
        }
    }

    impl Drop for Ram {
        fn drop(&mut self) {
            self.made.fetch_sub(1, Ordering::SeqCst);
        }
    }

    const PIECE: usize = 4096;

    /// `pieces` pieces named from 100 on, the k-th full of k, and `rooms` rooms that are counted.
    fn ahead(pieces: usize, rooms: usize) -> (ReadAhead<Ram>, Arc<AtomicUsize>, tempfile::NamedTempFile) {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        for k in 0..pieces {
            file.write_all(&[k as u8; PIECE]).unwrap();
        }
        let made = Arc::new(AtomicUsize::new(rooms));
        let room = || Ram { bytes: vec![0xff; PIECE], made: Arc::clone(&made) };
        let round = (0..pieces).map(|k| Piece { id: 100 + k as u32, offset: (k * PIECE) as u64, bytes: PIECE }).collect();
        let rooms = (0..rooms).map(|_| room()).collect();
        (ReadAhead::new(Arc::new(file.reopen().unwrap()), round, rooms), made, file)
    }

    fn asks(ahead: &mut ReadAhead<Ram>, k: usize) {
        let room = ahead.take(100 + k as u32).unwrap();
        assert_eq!(room.bytes, [k as u8; PIECE], "piece {k}");
        ahead.give_back(room);
    }

    #[test]
    fn every_round_gets_each_piece_whole_in_the_same_few_rooms() {
        let (mut ahead, made, _file) = ahead(10, 3);
        for k in (0..10).cycle().take(35) {
            asks(&mut ahead, k);
            assert_eq!((ahead.coming.len(), made.load(Ordering::SeqCst)), (3, 3));
        }
        drop(ahead);
        assert_eq!(made.load(Ordering::SeqCst), 0, "a room is left behind");
    }

    #[test]
    fn pieces_may_be_passed_over_and_a_round_broken_off() {
        let (mut ahead, _, _file) = ahead(10, 3);
        for k in [0, 1, 3, 4, 7, 8, 9, 2, 0, 1, 1, 9] {
            asks(&mut ahead, k);
            assert_eq!(ahead.coming.len(), 3);
        }
    }

    #[test]
    fn a_file_that_ends_early_is_told_and_keeps_its_rooms() {
        let (mut ahead, made, file) = ahead(4, 2);
        asks(&mut ahead, 0);
        file.as_file().set_len(2 * PIECE as u64).unwrap();
        // Pieces 2 and 3 are read after this one was given back, so from the shortened file.
        for k in [1, 0, 1] {
            asks(&mut ahead, k);
        }
        assert_eq!(ahead.take(103).err().map(|e| e.kind()), Some(io::ErrorKind::UnexpectedEof));
        asks(&mut ahead, 0);
        assert_eq!(made.load(Ordering::SeqCst), 2);
        assert!(ahead.take(7).is_err());
    }

    #[test]
    fn no_more_rooms_than_pieces() {
        let (mut ahead, made, _file) = ahead(2, 5);
        assert_eq!(made.load(Ordering::SeqCst), 2);
        for k in [0, 1, 0, 1, 0] {
            asks(&mut ahead, k);
        }
    }
}
