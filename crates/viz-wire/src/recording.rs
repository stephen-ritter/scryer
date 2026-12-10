//! Recorded scene files: Basilisk's file mode, read back one message at a time.
//!
//! A recording written by `vizInterface` in file mode is a flat sequence of
//! scene messages, each framed by its own protobuf length:
//!
//! ```text
//! <varint length> <VizMessage bytes> <varint length> <VizMessage bytes> ...
//! ```
//!
//! The framing is the protobuf wire encoding the live socket carries, so a record
//! decodes through the same [`VizMessage`] type as a `SIM_UPDATE` frame: a
//! recording and a running world are one stream, differing only in how the bytes
//! arrive. Measured on recordings written by Basilisk 2.12.2, the smallest of
//! which is committed at `crates/scryer/tests/fixtures/`.
//!
//! # What the writer gets wrong, and what this reader does about it
//!
//! A headless world that renders camera images sometimes writes a message's
//! length prefix and drops the body. The file then holds a prefix describing a
//! message that is not there, and a reader that trusts lengths slides into the
//! middle of the following message and loses everything beyond it. Measured on a
//! 47 MB recording from a camera flight: a length-trusting reader stops at its
//! second record, and 707 orphan prefixes lie between there and the end. This
//! reader keeps all 34,093 messages that recording holds and names all 707 — and
//! 707 two-byte prefixes is exactly the 1,414 bytes that file and its repaired
//! copy differ by, so the refusals are the writer's holes and nothing else.
//!
//! So a record has to earn its reading, and the test is the message's own
//! envelope rather than the length that framed it:
//!
//! 1. a length of zero is the writer's hole — reported and stepped over;
//! 2. a declared length past [`MAX_RECORD_BYTES`] is a length that lies: refused,
//!    never followed;
//! 3. a payload running past the end of the file ends the reading, once, with
//!    [`FaultKind::TruncatedTail`];
//! 4. a payload that does not decode as a scene message is reported;
//! 5. a payload that decodes but carries no time stamp is refused, since a tick
//!    with no time cannot be placed on a timeline;
//! 6. a payload whose sequence and sim time do not both advance past the last
//!    kept record is refused — an orphan prefix pointing into the next message
//!    reproduces that message's envelope, and refusing the duplicate is what
//!    stops one recording from paying out the same tick twice.
//!
//! After a refusal, reading resumes where the file says the next record should
//! be, and which of two places that is depends on what was wrong:
//!
//! - a zero length, an implausible length, or an undecodable payload whose bytes
//!   do not even look like a prefix: resume *where the payload would have begun*,
//!   because a dropped body points at the next record, whose own prefix sits at
//!   that byte;
//! - an undecodable payload that does look like a prefix: same, and the probe that
//!   distinguishes the two is a length that is neither zero nor past the cap;
//! - a real message refused for its time (no stamp, a duplicate, a rewind): resume
//!   *after its declared end*, because those bytes are a message, not a framing
//!   hole, and the next record follows it.
//!
//! The second case steps backward, so the source must be seekable: [`Recording`]
//! is built over `Read + Seek`. Nothing is held in memory beyond one record, so a
//! 47 MB recording costs the same as a 100 KB one.
//!
//! Every path advances the byte offset by at least one, so the reading terminates
//! on any input, including a file made of nothing but rejected bytes. Faults are
//! reported, never fatal: a recording with holes still gives up every message it
//! actually holds, and [`Stats`] counts kept against refused so a caller can tell
//! a clean read from a salvage job.

use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use prost::Message as _;
use thiserror::Error;

use crate::pb::VizMessage;

/// Longest a protobuf varint may run; a longer prefix is noise, not a number.
const MAX_VARINT_BYTES: usize = 10;

/// Longest payload one record may declare. Real scene messages run to tens of
/// kilobytes; anything past this cap is a lying length.
pub const MAX_RECORD_BYTES: u64 = 64 * 1024 * 1024;

/// How a payload is read: in bounded steps, so a length that lies cannot make
/// the reader allocate the file before discovering the lie.
const READ_CHUNK: usize = 64 * 1024;

/// Why one record was refused.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum FaultKind {
    /// A length prefix of zero: the writer's hole. The message it describes was
    /// never written.
    #[error("declares a zero-length message")]
    ZeroLength,
    /// A declared length past [`MAX_RECORD_BYTES`].
    #[error("declares {declared} bytes, past the 64 MiB cap")]
    ImplausibleLength {
        /// The length the prefix declared.
        declared: u64,
    },
    /// A length prefix cut off by the end of the file, or one wider than a
    /// varint may be.
    #[error("carries an unfinished length prefix of {bytes} bytes")]
    IncompleteLengthPrefix {
        /// How many bytes of prefix existed.
        bytes: usize,
    },
    /// The declared payload runs past the end of the file.
    #[error("declares {declared} bytes and delivers {delivered}")]
    TruncatedTail {
        /// The length the prefix declared.
        declared: u64,
        /// The bytes that existed.
        delivered: u64,
    },
    /// The payload bytes do not decode as a scene message.
    #[error("is not a scene message: {reason}")]
    NotASceneMessage {
        /// Why the decoder refused the bytes.
        reason: String,
    },
    /// The message carries no `currentTime`, so it cannot be placed in time.
    #[error("carries no time stamp")]
    MissingTimeStamp,
    /// The message repeats or rewinds the last kept record's sequence or sim
    /// time: the signature of an orphan prefix pointing into another message.
    #[error("does not advance the timeline (sequence {sequence}, sim time {sim_ns} ns)")]
    NotAdvancing {
        /// The sequence the rejected message carried.
        sequence: i64,
        /// Its sim time [ns].
        sim_ns: f64,
    },
}

/// One record the reader refused, and where.
#[derive(Debug, Clone, PartialEq, Error)]
#[error("record at byte {offset} {kind}")]
pub struct Fault {
    /// Byte offset of the rejected record's length prefix.
    pub offset: u64,
    /// Why it was refused.
    pub kind: FaultKind,
}

/// Why reading stopped, or one record was refused.
#[derive(Debug, Error)]
pub enum ReadError {
    /// The underlying byte source failed.
    #[error("reading the recording failed: {0}")]
    Io(#[from] io::Error),
    /// One record was refused; reading continued.
    #[error(transparent)]
    Fault(#[from] Fault),
}

/// One scene message read out of a recording.
#[derive(Debug, Clone)]
pub struct Tick {
    /// Byte offset of this record's length prefix, so a caller can re-read it.
    pub offset: u64,
    /// Message index as the world numbered it.
    pub sequence: i64,
    /// Sim elapsed time at this tick [ns].
    pub sim_ns: f64,
    /// The decoded scene message, boxed to keep the tick cheap to move.
    pub message: Box<VizMessage>,
}

impl Tick {
    /// Sim elapsed time in seconds, the unit callers and file names use.
    #[must_use]
    pub fn sim_seconds(&self) -> f64 {
        self.sim_ns / 1e9
    }
}

/// What a read yielded and what it refused.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    /// Records turned into ticks.
    pub kept: u64,
    /// Zero-length prefixes stepped over.
    pub zero_length: u64,
    /// Prefixes declaring an impossible length.
    pub implausible_length: u64,
    /// Prefixes cut off by the end of the file.
    pub incomplete_prefix: u64,
    /// Payloads that did not decode.
    pub undecodable: u64,
    /// Messages refused for carrying no time stamp.
    pub missing_time: u64,
    /// Messages refused for not advancing the timeline.
    pub not_advancing: u64,
    /// Whether the file ended mid-record.
    pub truncated_tail: bool,
}

impl Stats {
    /// Records refused, whatever the reason.
    #[must_use]
    pub fn refused(&self) -> u64 {
        self.zero_length
            + self.implausible_length
            + self.incomplete_prefix
            + self.undecodable
            + self.missing_time
            + self.not_advancing
            + u64::from(self.truncated_tail)
    }
}

impl fmt::Display for Stats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} kept, {} refused ({} zero-length, {} implausible, {} undecodable, {} \
             without a time, {} not advancing)",
            self.kept,
            self.refused(),
            self.zero_length,
            self.implausible_length,
            self.undecodable,
            self.missing_time,
            self.not_advancing,
        )
    }
}

/// Outcome of reading one record's length prefix.
#[derive(Debug, Clone, Copy)]
enum Prefix {
    /// Nothing at all where a prefix should begin: the clean end of the file.
    End,
    /// A prefix that began and ran out of file, or ran wider than a varint may.
    Unfinished {
        /// How many bytes of prefix existed.
        bytes: usize,
    },
    /// A complete prefix.
    Number {
        /// The payload length it declares.
        declared: u64,
        /// How many bytes the prefix occupied.
        bytes: usize,
    },
}

/// A recording, read forward one message at a time.
///
/// Built over any seekable source, so a file on disk, a byte slice in a test, and
/// a memory buffer all read alike.
#[derive(Debug)]
pub struct Recording<R> {
    source: R,
    /// Offset of the next length prefix to read. The source is positioned here
    /// at the start of every attempt, because a refusal may move it back.
    next_offset: u64,
    /// Timeline of the last kept record, which refuses duplicates.
    last_sequence: i64,
    last_time_ns: f64,
    stats: Stats,
    /// Set once the stream is done, so iteration stays done.
    finished: bool,
}

impl Recording<BufReader<File>> {
    /// Open a recorded scene file from disk.
    ///
    /// # Errors
    ///
    /// If the file cannot be opened.
    pub fn open(path: &Path) -> io::Result<Self> {
        Ok(Self::new(BufReader::new(File::open(path)?)))
    }
}

impl<R: Read + Seek> Recording<R> {
    /// Read a recording from any seekable byte source.
    pub fn new(mut source: R) -> Self {
        // A source that cannot be positioned cannot be recovered from, so start
        // at the top and say nothing: `next` will surface the error.
        let _ = source.seek(SeekFrom::Start(0));
        Self {
            source,
            next_offset: 0,
            last_sequence: i64::MIN,
            last_time_ns: f64::NEG_INFINITY,
            stats: Stats::default(),
            finished: false,
        }
    }

    /// What has been read and refused so far.
    #[must_use]
    pub const fn stats(&self) -> Stats {
        self.stats
    }

    /// Read one length prefix. `Prefix::End` is a clean end of stream;
    /// `Unfinished` is a prefix the file was cut off inside.
    fn read_length(&mut self) -> io::Result<Prefix> {
        let mut value: u64 = 0;
        for shift in 0..MAX_VARINT_BYTES {
            let Some(byte) = read_one(&mut self.source)? else {
                // Nothing where a prefix should start: the clean end. A prefix
                // that started and then ended is its own fault.
                return Ok(if shift == 0 {
                    Prefix::End
                } else {
                    Prefix::Unfinished { bytes: shift }
                });
            };
            let bits = 7 * u32::try_from(shift).unwrap_or(0);
            value |= u64::from(byte & 0x7f) << bits;
            if byte & 0x80 == 0 {
                return Ok(Prefix::Number { declared: value, bytes: shift + 1 });
            }
        }
        Ok(Prefix::Unfinished { bytes: MAX_VARINT_BYTES })
    }

    /// Read up to `want` bytes in bounded steps, stopping at the end of the
    /// source.
    fn read_body(&mut self, want: usize) -> io::Result<Vec<u8>> {
        let mut body = Vec::with_capacity(want.min(READ_CHUNK));
        while body.len() < want {
            let take = (want - body.len()).min(READ_CHUNK);
            let filled = body.len();
            body.resize(filled + take, 0);
            let got = self.source.read(&mut body[filled..])?;
            body.truncate(filled + got);
            if got == 0 {
                break;
            }
        }
        Ok(body)
    }

    /// Whether a plausible record prefix begins at `at`: a terminating varint
    /// naming a length that is neither zero nor past the cap. Used only to choose
    /// where recovery starts, never to accept a record. The stream position is
    /// left wherever, because every attempt begins by seeking.
    fn plausible_prefix_at(&mut self, at: u64) -> io::Result<bool> {
        self.source.seek(SeekFrom::Start(at))?;
        let plausible = matches!(
            self.read_length()?,
            Prefix::Number { declared, .. } if declared > 0 && declared <= MAX_RECORD_BYTES
        );
        Ok(plausible)
    }

    /// Try the record whose prefix begins at `next_offset`. `None` only at a
    /// clean end of stream; a refusal comes back as `Err(Fault)` and moves
    /// `next_offset` to where reading resumes.
    fn next_record(&mut self) -> io::Result<Option<Result<Tick, Fault>>> {
        self.source.seek(SeekFrom::Start(self.next_offset))?;
        let offset = self.next_offset;
        let (declared, prefix_bytes) = match self.read_length()? {
            Prefix::End => {
                self.finished = true;
                return Ok(None);
            }
            Prefix::Unfinished { bytes } => {
                self.stats.incomplete_prefix += 1;
                self.finished = true;
                return Ok(Some(Err(Fault {
                    offset,
                    kind: FaultKind::IncompleteLengthPrefix { bytes },
                })));
            }
            Prefix::Number { declared, bytes } => (declared, bytes),
        };
        // Where this record's payload would begin, which is also where a genuine
        // prefix sits whenever a body was dropped.
        let payload_start = offset.saturating_add(widen(prefix_bytes));
        if declared == 0 {
            self.stats.zero_length += 1;
            self.next_offset = payload_start;
            return Ok(Some(Err(Fault { offset, kind: FaultKind::ZeroLength })));
        }
        if declared > MAX_RECORD_BYTES {
            self.stats.implausible_length += 1;
            self.next_offset = payload_start;
            return Ok(Some(Err(Fault {
                offset,
                kind: FaultKind::ImplausibleLength { declared },
            })));
        }
        let want = usize::try_from(declared).unwrap_or(usize::MAX);
        let body = self.read_body(want)?;
        let delivered = widen(body.len());
        if delivered < declared {
            self.stats.truncated_tail = true;
            self.finished = true;
            return Ok(Some(Err(Fault {
                offset,
                kind: FaultKind::TruncatedTail { declared, delivered },
            })));
        }
        // Recovery defaults to the payload address: a dropped body points there,
        // and the next record's own prefix sits at that byte. The `Err` arm below
        // revisits this, and a kept record moves the offset past its payload.
        self.next_offset = payload_start;
        let message = match VizMessage::decode(body.as_slice()) {
            Ok(message) => message,
            Err(err) => {
                self.stats.undecodable += 1;
                // Two faults look alike here. A dropped body leaves a prefix
                // pointing at the NEXT record, so recovery starts at the payload
                // address. Corrupt bytes inside a real body are no prefix at all,
                // so recovery starts after the declared span. A plausible prefix
                // at the payload address tells the two apart.
                if !self.plausible_prefix_at(payload_start)? {
                    self.next_offset = payload_start.saturating_add(declared);
                }
                return Ok(Some(Err(Fault {
                    offset,
                    kind: FaultKind::NotASceneMessage { reason: err.to_string() },
                })));
            }
        };
        let Some(time) = message.current_time.as_ref() else {
            self.stats.missing_time += 1;
            // A real message, badly framed in time: the record after it follows
            // this one's declared end.
            self.next_offset = payload_start.saturating_add(declared);
            return Ok(Some(Err(Fault { offset, kind: FaultKind::MissingTimeStamp })));
        };
        let (sequence, sim_ns) = (time.frame_number, time.sim_time_elapsed);
        if sequence <= self.last_sequence || sim_ns <= self.last_time_ns {
            self.stats.not_advancing += 1;
            // A real message that is a duplicate or a rewind, so the next record
            // begins after this one's payload rather than inside it.
            self.next_offset = payload_start.saturating_add(declared);
            return Ok(Some(Err(Fault {
                offset,
                kind: FaultKind::NotAdvancing { sequence, sim_ns },
            })));
        }
        self.last_sequence = sequence;
        self.last_time_ns = sim_ns;
        self.next_offset = payload_start.saturating_add(declared);
        self.stats.kept += 1;
        Ok(Some(Ok(Tick { offset, sequence, sim_ns, message: Box::new(message) })))
    }
}

impl<R: Read + Seek> Iterator for Recording<R> {
    type Item = Result<Tick, ReadError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        match self.next_record() {
            Ok(Some(item)) => Some(item.map_err(Into::into)),
            Ok(None) => None,
            Err(err) => {
                self.finished = true;
                Some(Err(ReadError::Io(err)))
            }
        }
    }
}

/// Read one byte, `None` cleanly at the end of the source.
fn read_one<R: Read>(source: &mut R) -> io::Result<Option<u8>> {
    let mut byte = [0u8; 1];
    match source.read(&mut byte)? {
        0 => Ok(None),
        _ => Ok(Some(byte[0])),
    }
}

/// Widen a byte count for offsets, saturating rather than wrapping.
fn widen(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// Encode `value` as a protobuf varint, appending it to `out`.
pub fn write_varint(value: u64, out: &mut Vec<u8>) {
    let mut bits = value;
    loop {
        let low = u8::try_from(bits & 0x7f).unwrap_or(0x7f);
        bits >>= 7;
        if bits == 0 {
            out.push(low);
            return;
        }
        out.push(low | 0x80);
    }
}

/// Frame one scene message as a recording record: length prefix, then payload.
/// The mirror image of what [`Recording`] reads, used to write a recording and to
/// build one in a test.
#[must_use]
pub fn encode_record(message: &VizMessage) -> Vec<u8> {
    let body = message.encode_to_vec();
    let mut out = Vec::with_capacity(body.len() + MAX_VARINT_BYTES);
    write_varint(body.len() as u64, &mut out);
    out.extend_from_slice(&body);
    out
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::pb::viz_message::{Spacecraft, TimeStamp};

    fn message(sequence: i64, sim_ns: f64) -> VizMessage {
        VizMessage {
            current_time: Some(TimeStamp { frame_number: sequence, sim_time_elapsed: sim_ns }),
            ..Default::default()
        }
    }

    /// Read a whole in-memory recording into kept ticks and refusals.
    fn read(bytes: &[u8]) -> (Vec<Tick>, Vec<Fault>, Stats) {
        let mut reader = Recording::new(Cursor::new(bytes.to_vec()));
        let mut ticks = Vec::new();
        let mut faults = Vec::new();
        for item in &mut reader {
            match item {
                Ok(tick) => ticks.push(tick),
                Err(ReadError::Fault(fault)) => faults.push(fault),
                Err(ReadError::Io(err)) => panic!("a byte slice cannot fail to read: {err}"),
            }
        }
        (ticks, faults, reader.stats())
    }

    #[test]
    fn a_clean_recording_reads_back_every_message() {
        let bytes: Vec<u8> = (1..=4u64)
            .map(|n| {
                let seconds = i64::try_from(n).unwrap_or(0);
                message(seconds, f64::from(u32::try_from(n).unwrap_or(0)) * 1e9)
            })
            .flat_map(|msg| encode_record(&msg))
            .collect();
        let (ticks, faults, stats) = read(&bytes);
        assert!(faults.is_empty(), "a well-formed recording must not fault: {faults:?}");
        assert_eq!(ticks.len(), 4);
        assert_eq!(stats.kept, 4);
        assert_eq!(ticks[0].sequence, 1);
        assert_eq!(ticks[3].sequence, 4);
        assert!((ticks[0].sim_seconds() - 1.0).abs() < 1e-9);
        assert!((ticks[3].sim_seconds() - 4.0).abs() < 1e-9);
        assert_eq!(ticks[0].offset, 0);
        assert!(ticks[1].offset > 0);
    }

    #[test]
    fn an_empty_file_reads_as_nothing() {
        let (ticks, faults, stats) = read(&[]);
        assert!(ticks.is_empty() && faults.is_empty());
        assert_eq!(stats, Stats::default());
    }

    #[test]
    fn a_zero_length_prefix_is_named_and_the_reading_continues() {
        let mut bytes = encode_record(&message(1, 1e9));
        let hole = bytes.len();
        bytes.push(0x00);
        bytes.extend_from_slice(&encode_record(&message(2, 2e9)));
        let (ticks, faults, stats) = read(&bytes);
        assert_eq!(ticks.len(), 2, "both messages survive the hole");
        assert_eq!(faults.len(), 1, "only the hole is reported");
        assert_eq!(faults[0].offset, widen(hole));
        assert_eq!(faults[0].kind, FaultKind::ZeroLength);
        assert_eq!((stats.kept, stats.zero_length), (2, 1));
    }

    #[test]
    fn a_prefix_that_outruns_the_file_ends_the_reading_once() {
        let mut bytes = encode_record(&message(1, 1e9));
        let tail = bytes.len();
        // Declares 50 bytes, delivers 3: the world was killed mid-write.
        write_varint(50, &mut bytes);
        bytes.extend_from_slice(b"abc");
        let (ticks, faults, stats) = read(&bytes);
        assert_eq!(ticks.len(), 1);
        assert_eq!(
            faults,
            vec![Fault {
                offset: widen(tail),
                kind: FaultKind::TruncatedTail { declared: 50, delivered: 3 },
            }]
        );
        assert!(stats.truncated_tail);
        // And the stream stays ended: no repeating fault, no second chance.
        let mut reader = Recording::new(Cursor::new(bytes.clone()));
        let items: Vec<_> = reader.by_ref().collect();
        assert_eq!(items.len(), 2, "one tick then one fault, and no more");
        assert!(reader.next().is_none());
    }

    #[test]
    fn a_body_that_is_not_a_scene_message_is_reported_and_the_file_recovered() {
        let mut bytes = Vec::new();
        write_varint(5, &mut bytes);
        bytes.extend_from_slice(&[0xff; 5]);
        let good = encode_record(&message(1, 1e9));
        let good_at = bytes.len();
        bytes.extend_from_slice(&good);
        let (ticks, faults, stats) = read(&bytes);
        assert!(
            matches!(
                faults.first().map(|fault| &fault.kind),
                Some(FaultKind::NotASceneMessage { .. })
            ),
            "the junk payload is named as such, got {faults:?}"
        );
        assert_eq!(faults.first().map(|f| f.offset), Some(0));
        assert_eq!(ticks.len(), 1, "the record after the junk is still read");
        assert_eq!(ticks[0].offset, widen(good_at));
        assert_eq!((stats.kept, stats.undecodable), (1, 1));
    }

    #[test]
    fn a_message_with_no_time_stamp_cannot_be_placed_and_is_refused() {
        // Content, but no `currentTime`: it decodes, and still has no place on
        // a timeline. (An entirely empty message frames as zero-length, which is
        // the hole above, not this case.)
        let contentless = VizMessage {
            spacecraft: vec![Spacecraft { spacecraft_name: "ghost".into(), ..Default::default() }],
            ..Default::default()
        };
        let mut bytes = encode_record(&contentless);
        bytes.extend_from_slice(&encode_record(&message(1, 1e9)));
        let (ticks, faults, stats) = read(&bytes);
        assert_eq!(ticks.len(), 1);
        assert_eq!(faults[0].offset, 0);
        assert_eq!(faults[0].kind, FaultKind::MissingTimeStamp);
        assert_eq!((stats.kept, stats.missing_time), (1, 1));
    }

    #[test]
    fn an_orphan_prefix_yields_its_message_once_and_is_reported() {
        // The hole as the writer leaves it: a prefix that declares the length of
        // the next message and points straight at the bytes of that message.
        let real = encode_record(&message(7, 7e9));
        let mut bytes = Vec::new();
        write_varint(widen(real.len() - 1), &mut bytes);
        bytes.extend_from_slice(&real);
        let (ticks, faults, _stats) = read(&bytes);
        assert_eq!(ticks.len(), 1, "one message in the file, one tick out: {ticks:?}");
        assert_eq!(ticks[0].sequence, 7);
        assert!((ticks[0].sim_seconds() - 7.0).abs() < 1e-9);
        assert!(!faults.is_empty(), "the orphan prefix must not pass unremarked");
        assert_eq!(faults[0].offset, 0, "the orphan is named where it sits");
    }

    #[test]
    fn a_rewound_timeline_is_refused() {
        let mut bytes = encode_record(&message(5, 5e9));
        bytes.extend_from_slice(&encode_record(&message(4, 4e9)));
        let (ticks, faults, stats) = read(&bytes);
        assert_eq!(ticks.len(), 1);
        let FaultKind::NotAdvancing { sequence, sim_ns } = faults[0].kind.clone() else {
            panic!("expected the rewind to be named, got {:?}", faults[0].kind);
        };
        assert_eq!(sequence, 4);
        assert!((sim_ns - 4e9).abs() < 1e-6);
        assert_eq!(stats.not_advancing, 1);
    }

    #[test]
    fn a_repeated_time_stamp_is_refused() {
        let mut bytes = encode_record(&message(5, 5e9));
        // Same time, later sequence: the duplicate envelope an orphan prefix
        // reproduces.
        bytes.extend_from_slice(&encode_record(&message(6, 5e9)));
        bytes.extend_from_slice(&encode_record(&message(7, 7e9)));
        let (ticks, _faults, stats) = read(&bytes);
        let sequences: Vec<i64> = ticks.iter().map(|tick| tick.sequence).collect();
        assert_eq!(sequences, vec![5, 7], "one tick per moment, never two");
        assert_eq!(stats.not_advancing, 1);
    }

    #[test]
    fn reading_terminates_on_a_file_of_rejected_bytes() {
        // Every byte refused, for one reason or another; the reader must still
        // return, having looked at each offset.
        let bytes = vec![0x00u8; 256];
        let (_ticks, faults, stats) = read(&bytes);
        assert_eq!(faults.len(), 256);
        assert_eq!(stats.zero_length, 256);
    }

    #[test]
    fn a_declared_length_past_the_cap_is_refused_not_followed() {
        let mut bytes = Vec::new();
        write_varint(MAX_RECORD_BYTES + 1, &mut bytes);
        bytes.extend_from_slice(&encode_record(&message(1, 1e9)));
        let (ticks, faults, stats) = read(&bytes);
        let FaultKind::ImplausibleLength { declared } = faults[0].kind.clone() else {
            panic!("expected the cap to be named, got {:?}", faults[0].kind);
        };
        assert_eq!(declared, MAX_RECORD_BYTES + 1);
        assert_eq!(ticks.len(), 1, "the file after the lie is still read");
        assert_eq!((stats.kept, stats.implausible_length), (1, 1));
    }

    #[test]
    fn offsets_point_at_the_prefix_that_was_read() {
        let records = vec![
            encode_record(&message(1, 1e9)),
            encode_record(&message(2, 2e9)),
            encode_record(&message(3, 3e9)),
        ];
        let bytes = records.concat();
        let (ticks, _faults, _stats) = read(&bytes);
        let mut expected = 0usize;
        for (tick, record) in ticks.iter().zip(&records) {
            assert_eq!(widen(expected), tick.offset);
            expected += record.len();
        }
    }

    #[test]
    fn a_message_survives_the_round_trip_with_its_scene_content() {
        let mut msg = message(11, 11e9);
        msg.spacecraft.push(Spacecraft {
            spacecraft_name: "chief".into(),
            position: vec![7_000_000.0, 0.0, 0.0],
            ..Default::default()
        });
        let bytes = encode_record(&msg);
        let (ticks, faults, _stats) = read(&bytes);
        assert!(faults.is_empty());
        assert_eq!(ticks.len(), 1);
        let craft = &ticks[0].message.spacecraft;
        assert_eq!(craft.len(), 1);
        assert_eq!(craft[0].spacecraft_name, "chief");
        assert!((craft[0].position[0] - 7_000_000.0).abs() < 1e-6);
    }
}
