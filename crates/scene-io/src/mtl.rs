//! Wavefront `.mtl`: the paint a mesh file names for itself.
//!
//! The format's own documentation is thin and exporters are inconsistent, so
//! this reader follows the same law as [`crate::obj`]: directives whose intent
//! is clear are honoured, decoration and unknown words pass, and a directive
//! that names something it cannot deliver is an error the caller hears about
//! rather than a silently wrong colour.
//!
//! What is read is what this renderer can use: the diffuse colour (`Kd`), the
//! opacity (`d`, or `Tr` read the other way round), and the diffuse image
//! (`map_Kd`). The rest — `Ka`, `Ks`, `Ns`, `Ni`, `illum`, `decal`, `refl` — is
//! skipped on purpose. Every mesh scryer draws is lit by one measured law, the
//! one `renderer-vk/src/material.rs` documents fitting; a file arriving with its
//! own ambient and specular terms would move a craft's brightness away from that
//! measurement with nothing checking the result. So those words are read past,
//! not lost to a typo.
//!
//! Paths inside `map_Kd` are returned exactly as written, relative to nothing.
//! Resolving them against the mesh's own directory, and deciding whether a file
//! may be read at all, is the caller's job — this crate has no view of the disk.

use thiserror::Error;

/// One `newmtl` block, in the subset this renderer paints with.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    /// The name the block was declared under.
    pub name: String,
    /// Diffuse colour, each channel `0..=1`. The wavefront default — white —
    /// stands until `Kd` says otherwise.
    pub diffuse: [f32; 3],
    /// Opacity, `0..=1`. `d` sets it directly; `Tr` is transmittance, so it
    /// sets `1 - Tr`.
    pub opacity: f32,
    /// The image named by `map_Kd`, written as the file wrote it, or `None`.
    pub diffuse_map: Option<String>,
}

impl Material {
    /// The block a file gets when it names no colour at all: white, opaque, no
    /// map — which is what the format's defaults add up to.
    pub fn uncoloured(name: impl Into<String>) -> Self {
        Self { name: name.into(), diffuse: [1.0, 1.0, 1.0], opacity: 1.0, diffuse_map: None }
    }

    /// The diffuse colour as the bytes a texture is uploaded in.
    ///
    /// Opacity rides along in the fourth byte. The renderer draws opaque
    /// geometry, so a file that says otherwise is kept as data rather than
    /// applied to the draw.
    #[must_use]
    pub fn diffuse_bytes(&self) -> [u8; 4] {
        // Clamp then round then cast: the same total conversion `sky.rs` uses,
        // where the range check makes the truncation impossible.
        let byte = |channel: f32| (channel.clamp(0.0, 1.0) * 255.0).round() as u8;
        [byte(self.diffuse[0]), byte(self.diffuse[1]), byte(self.diffuse[2]), byte(self.opacity)]
    }
}

/// Every block a material file declared, in the order they appeared.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MaterialLibrary {
    materials: Vec<Material>,
}

impl MaterialLibrary {
    /// The block named `name`, matched exactly as written.
    ///
    /// Exact matching is the format's own rule; it is also what makes a missed
    /// name visible: a file whose `usemtl` does not match any `newmtl` gets no
    /// paint rather than the first block that happened to be there.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Material> {
        self.materials.iter().find(|material| material.name == name)
    }

    /// The first declared block, for a mesh that names none.
    #[must_use]
    pub fn first(&self) -> Option<&Material> {
        self.materials.first()
    }

    /// How many blocks were declared.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.materials.len()
    }

    /// Whether the file declared nothing.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }
}

/// Why a material file could not be read.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum MtlError {
    /// The bytes were not text.
    #[error("material file is not valid UTF-8 text")]
    NotText,
    /// A line this reader honours could not be honoured.
    #[error("material file line {line}: {reason}")]
    BadLine {
        /// 1-based line number.
        line: usize,
        /// What went wrong.
        reason: String,
    },
}

/// Parse Wavefront `.mtl` text.
///
/// A file that declares no `newmtl` block parses to an empty library: there is
/// nothing wrong with it, and there is nothing to paint with.
///
/// # Errors
///
/// [`MtlError`] if the bytes are not text, or a directive this reader honours
/// (`newmtl`, `Kd`, `d`, `Tr`, `map_Kd`) is missing its value or carries one
/// that is not a number. A number outside its range is capped rather than
/// refused: a file that writes `Kd 2 2 2` means white, and nothing downstream
/// can use the excess.
pub fn parse_mtl(text: &[u8]) -> Result<MaterialLibrary, MtlError> {
    let text = std::str::from_utf8(text).map_err(|_| MtlError::NotText)?;
    let mut materials: Vec<Material> = Vec::new();
    for (number, source) in text.lines().enumerate() {
        let line = number + 1;
        let words: Vec<&str> = source.split_whitespace().collect();
        let (Some(&directive), rest) = (words.first(), words.get(1..).unwrap_or_default()) else {
            continue;
        };
        match directive {
            "newmtl" => {
                let name = rest.first().copied().ok_or_else(|| MtlError::BadLine {
                    line,
                    reason: "newmtl names nothing".into(),
                })?;
                materials.push(Material::uncoloured(name));
            }
            "Kd" => {
                let colour = rgb(rest, line)?;
                last(&mut materials, line)?.diffuse = colour;
            }
            "d" => {
                last(&mut materials, line)?.opacity = unit(word(rest, line, "d")?, line, "d")?;
            }
            "Tr" => {
                let transmitted = unit(word(rest, line, "Tr")?, line, "Tr")?;
                last(&mut materials, line)?.opacity = 1.0 - transmitted;
            }
            "map_Kd" => {
                let path = map_path(source, rest).ok_or_else(|| MtlError::BadLine {
                    line,
                    reason: "map_Kd names no file".into(),
                })?;
                last(&mut materials, line)?.diffuse_map = Some(path);
            }
            // Decoration this renderer does not apply (Ka, Ks, Ns, Ni, illum,
            // decal, refl) and anything an exporter invented: pass.
            _ => {}
        }
    }
    Ok(MaterialLibrary { materials })
}

/// The block a value belongs to: the last one declared.
fn last(materials: &mut [Material], line: usize) -> Result<&mut Material, MtlError> {
    materials.last_mut().ok_or_else(|| MtlError::BadLine {
        line,
        reason: "a value appears before any newmtl block".into(),
    })
}

fn word<'a>(words: &[&'a str], line: usize, directive: &str) -> Result<&'a str, MtlError> {
    words
        .first()
        .copied()
        .ok_or_else(|| MtlError::BadLine { line, reason: format!("{directive} carries no value") })
}

/// One number in `0..=1`. Not a number is the file's mistake; a number out of
/// range is an exporter's rounding habit, and gets capped to what it meant.
fn unit(text: &str, line: usize, directive: &str) -> Result<f32, MtlError> {
    let value: f32 = text.parse().map_err(|_| MtlError::BadLine {
        line,
        reason: format!("{directive} expects a number between 0 and 1, got {text:?}"),
    })?;
    Ok(value.clamp(0.0, 1.0))
}

/// Three channels, each capped at 1: a colour an exporter wrote brighter than
/// white is still white, not an error, because nothing downstream can use the
/// excess.
fn rgb(words: &[&str], line: usize) -> Result<[f32; 3], MtlError> {
    if words.len() < 3 {
        return Err(MtlError::BadLine { line, reason: "Kd needs three components".into() });
    }
    let channel = |text: &str| -> Result<f32, MtlError> {
        text.parse::<f32>().map_err(|_| MtlError::BadLine {
            line,
            reason: format!("Kd expects numbers, got {text:?}"),
        })
    };
    Ok([
        channel(words[0])?.clamp(0.0, 1.0),
        channel(words[1])?.clamp(0.0, 1.0),
        channel(words[2])?.clamp(0.0, 1.0),
    ])
}

/// The file a `map_Kd` line points at.
///
/// Some exporters write options before the path (`map_Kd -s 1 1 -bm 0.2
/// brick.png`), and Windows exporters quote paths that contain spaces. A quoted
/// span wins; otherwise the last word is the path, which is right whether or not
/// options came before it.
fn map_path(line: &str, words: &[&str]) -> Option<String> {
    if let Some(start) = line.find('"') {
        if let Some(end) = line[start + 1..].find('"') {
            let quoted = &line[start + 1..start + 1 + end];
            if !quoted.is_empty() {
                return Some(quoted.to_owned());
            }
        }
    }
    words.last().map(|path| (*path).to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn library(text: &str) -> MaterialLibrary {
        parse_mtl(text.as_bytes()).unwrap_or_else(|err| panic!("should read: {err}"))
    }

    #[test]
    // Reading a decimal back as the number it was written is exact: same text,
    // same reader, same type. So these cases compare channels directly.
    #[allow(clippy::float_cmp)]
    fn a_block_declares_its_colour_its_opacity_and_its_map() {
        let got = library(
            "\
newmtl brass
Kd 0.81 0.65 0.22
d 0.5
map_Kd brass_albedo.png
",
        );
        let brass = got.get("brass").expect("brass was declared");
        assert_eq!(brass.diffuse, [0.81, 0.65, 0.22]);
        assert_eq!(brass.opacity, 0.5);
        assert_eq!(brass.diffuse_map.as_deref(), Some("brass_albedo.png"));
    }

    #[test]
    // Reading a decimal back as the number it was written is exact: same text,
    // same reader, same type. So these cases compare channels directly.
    #[allow(clippy::float_cmp)]
    fn the_formats_defaults_stand_until_a_block_says_otherwise() {
        let got = library("newmtl plain\n");
        let plain = got.get("plain").expect("plain was declared");
        assert_eq!(plain.diffuse, [1.0, 1.0, 1.0]);
        assert_eq!(plain.opacity, 1.0);
        assert_eq!(plain.diffuse_map, None);
    }

    #[test]
    // Reading a decimal back as the number it was written is exact: same text,
    // same reader, same type. So these cases compare channels directly.
    #[allow(clippy::float_cmp)]
    fn transmittance_is_opacity_read_the_other_way_round() {
        let got = library("newmtl glass\nTr 0.25\n");
        assert_eq!(got.first().expect("one block").opacity, 0.75);
        // Whichever of the two is written last is the one the file means.
        let both = library("newmtl glass\nTr 0.25\nd 1\n");
        assert_eq!(both.first().expect("one block").opacity, 1.0);
    }

    #[test]
    // Reading a decimal back as the number it was written is exact: same text,
    // same reader, same type. So these cases compare channels directly.
    #[allow(clippy::float_cmp)]
    fn a_channel_written_brighter_than_white_comes_back_white() {
        let got = library("newmtl blown\nKd 1.8 2.0 0.5\n");
        assert_eq!(got.first().expect("one block").diffuse, [1.0, 1.0, 0.5]);
    }

    #[test]
    fn bytes_are_the_colour_scaled_with_opacity_last() {
        let got = library("newmtl painted\nKd 0.5 0.25 1.0\nd 0.5\n");
        assert_eq!(got.first().expect("one block").diffuse_bytes(), [128, 64, 255, 128]);
    }

    #[test]
    // Reading a decimal back as the number it was written is exact: same text,
    // same reader, same type. So these cases compare channels directly.
    #[allow(clippy::float_cmp)]
    fn a_map_is_found_past_its_options_and_inside_its_quotes() {
        let plain = library("newmtl brick\nmap_Kd -bm 0.2 brick.png\n");
        assert_eq!(plain.first().expect("one block").diffuse_map.as_deref(), Some("brick.png"));
        let quoted = library("newmtl brick\nmap_Kd \"C:\\materials\\brick panel.png\"\n");
        assert_eq!(
            quoted.first().expect("one block").diffuse_map.as_deref(),
            Some("C:\\materials\\brick panel.png")
        );
    }

    #[test]
    // Reading a decimal back as the number it was written is exact: same text,
    // same reader, same type. So these cases compare channels directly.
    #[allow(clippy::float_cmp)]
    fn terms_this_renderer_does_not_apply_are_read_past_not_mistaken_for_damage() {
        let got = library(
            "\
# a comment
newmtl hull
Ka 0.1 0.1 0.1
Ks 0.5 0.5 0.5
Ns 96.0
Ni 1.450000
illum 2
PrB 0.0
map_Kd hull.png
Kd 0.4 0.4 0.45
",
        );
        let hull = got.get("hull").expect("hull was declared");
        assert_eq!(hull.diffuse, [0.4, 0.4, 0.45]);
        assert_eq!(hull.diffuse_map.as_deref(), Some("hull.png"));
        assert_eq!(got.len(), 1, "one block, however many words it carried");
    }

    #[test]
    fn a_value_before_any_block_names_its_line() {
        let err = parse_mtl(b"Kd 1 1 1\nnewmtl late\n").expect_err("a colour owns no block");
        assert!(
            matches!(&err, MtlError::BadLine { line: 1, reason } if reason.contains("newmtl")),
            "{err}"
        );
    }

    #[test]
    fn a_directive_that_carries_nothing_is_refused_by_its_own_name() {
        for (text, complaint) in [
            ("newmtl\n", "newmtl"),
            ("newmtl a\nKd\n", "Kd"),
            ("newmtl a\nKd 0.5 0.5\n", "three components"),
            ("newmtl a\nd\n", "d"),
            ("newmtl a\nd not-a-number\n", "d"),
            ("newmtl a\nmap_Kd\n", "map_Kd"),
        ] {
            let err = parse_mtl(text.as_bytes()).expect_err("the directive should be refused");
            let message = err.to_string();
            assert!(message.contains(complaint), "{text}: {message} does not name {complaint}");
        }
    }

    #[test]
    fn bytes_that_are_not_text_are_refused() {
        assert_eq!(parse_mtl(&[0xff, 0xfe, 0x00, 0x01]), Err(MtlError::NotText));
    }

    #[test]
    fn lookup_is_exact_and_an_unnamed_mesh_falls_to_the_first_block() {
        let got = library("newmtl brass\nnewmtl steel\n");
        assert!(got.get("brass").is_some());
        assert!(got.get("Brass").is_none(), "the format matches names exactly");
        assert_eq!(got.first().expect("a block").name, "brass");
        assert_eq!(got.len(), 2);
    }

    #[test]
    fn a_file_that_declares_nothing_is_readable_and_says_so() {
        let got = library("# just a note\n\rmaybe: a stray line\r\n");
        assert!(got.is_empty());
        assert!(got.first().is_none());
    }

    #[test]
    // Reading a decimal back as the number it was written is exact: same text,
    // same reader, same type. So these cases compare channels directly.
    #[allow(clippy::float_cmp)]
    fn carriage_returns_do_not_hide_a_directive() {
        let got = library("newmtl hull\r\nKd 0.2 0.3 0.4\r\n");
        assert_eq!(got.get("hull").expect("crlf block").diffuse, [0.2, 0.3, 0.4]);
    }
}
