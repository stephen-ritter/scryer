//! Reader for scene recordings written by `vizInterface` in file mode.
//!
//! A recording is a sequence of `<varint length> <VizMessage bytes>` records.
//! The writer sometimes emits a length prefix and drops its body, so lengths are
//! not trusted: a record is kept only if it decodes, carries a time stamp, and
//! advances both sequence and sim time past the last kept record. After a framing
//! fault (zero, oversized or undecodable length) reading resumes at the payload
//! address; after a refused real message it resumes past the declared end. Every
//! path advances at least one byte, and faults are reported, never fatal.

use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use prost::Message as _;
use thiserror::Error;

use crate::pb::VizMessage;

/// Longest valid protobuf varint.
const MAX_VARINT_BYTES: usize = 10;

/// Longest payload one record may declare; larger lengths are refused.
pub const MAX_RECORD_BYTES: u64 = 64 * 1024 * 1024;

/// Payload read step, so a bogus length cannot force a large allocation.
const READ_CHUNK: usize = 64 * 1024;

/// Why one record was refused.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum FaultKind {
    /// A zero length prefix: the message was never written.
    #[error("declares a zero-length message")]
    ZeroLength,
    /// A declared length past [`MAX_RECORD_BYTES`].
    #[error("declares {declared} bytes, past the 64 MiB cap")]
    ImplausibleLength {
        /// The length the prefix declared.
        declared: u64,
    },
    /// A length prefix cut off by end of file, or wider than a varint.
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
    /// The message repeats or rewinds the last kept record's sequence or sim time.
    #[error("does not advance the timeline (sequence {sequence}, sim time {sim_ns} ns)")]
    NotAdvancing {
        /// The sequence the rejected message carried.
        sequence: i64,
        /// Its sim time \[ns\].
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
    /// Byte offset of this record's length prefix.
    pub offset: u64,
    /// Message sequence number.
    pub sequence: i64,
    /// Sim elapsed time at this tick \[ns\].
    pub sim_ns: f64,
    /// The decoded scene message.
    pub message: Box<VizMessage>,
}

impl Tick {
    /// Sim elapsed time \[s\].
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
    /// Clean end of file.
    End,
    /// A prefix cut off by end of file, or wider than a varint.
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
#[derive(Debug)]
pub struct Recording<R> {
    source: R,
    /// Offset of the next length prefix; each attempt seeks here first.
    next_offset: u64,
    /// Sequence and time of the last kept record.
    last_sequence: i64,
    last_time_ns: f64,
    stats: Stats,
    /// Keeps the iterator fused.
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
        // A seek error resurfaces from `next`.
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

    /// Read one varint length prefix.
    fn read_length(&mut self) -> io::Result<Prefix> {
        let mut value: u64 = 0;
        for shift in 0..MAX_VARINT_BYTES {
            let Some(byte) = read_one(&mut self.source)? else {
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

    /// Read up to `want` bytes in bounded steps, stopping at end of source.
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

    /// Whether a varint with a length in `1..=MAX_RECORD_BYTES` begins at `at`.
    fn plausible_prefix_at(&mut self, at: u64) -> io::Result<bool> {
        self.source.seek(SeekFrom::Start(at))?;
        let plausible = matches!(
            self.read_length()?,
            Prefix::Number { declared, .. } if declared > 0 && declared <= MAX_RECORD_BYTES
        );
        Ok(plausible)
    }

    /// Read the record at `next_offset`; `None` at a clean end of stream.
    /// A refusal returns `Err(Fault)` and moves `next_offset` to the resume point.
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
        self.next_offset = payload_start;
        let message = match VizMessage::decode(body.as_slice()) {
            Ok(message) => message,
            Err(err) => {
                self.stats.undecodable += 1;
                // A plausible prefix at the payload address means a dropped body;
                // otherwise the body is corrupt and is skipped whole.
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
            self.next_offset = payload_start.saturating_add(declared);
            return Ok(Some(Err(Fault { offset, kind: FaultKind::MissingTimeStamp })));
        };
        let (sequence, sim_ns) = (time.frame_number, time.sim_time_elapsed);
        if sequence <= self.last_sequence || sim_ns <= self.last_time_ns {
            self.stats.not_advancing += 1;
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

/// Read one byte, `None` at end of source.
fn read_one<R: Read>(source: &mut R) -> io::Result<Option<u8>> {
    let mut byte = [0u8; 1];
    match source.read(&mut byte)? {
        0 => Ok(None),
        _ => Ok(Some(byte[0])),
    }
}

/// Widen a byte count to an offset, saturating.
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
        // Declares 50 bytes, delivers 3.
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
        // Non-empty so it does not encode as a zero-length record.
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
        // A dropped body: the orphan prefix points at the next record's prefix.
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
        // Same time, later sequence.
        bytes.extend_from_slice(&encode_record(&message(6, 5e9)));
        bytes.extend_from_slice(&encode_record(&message(7, 7e9)));
        let (ticks, _faults, stats) = read(&bytes);
        let sequences: Vec<i64> = ticks.iter().map(|tick| tick.sequence).collect();
        assert_eq!(sequences, vec![5, 7], "one tick per moment, never two");
        assert_eq!(stats.not_advancing, 1);
    }

    #[test]
    fn reading_terminates_on_a_file_of_rejected_bytes() {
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
