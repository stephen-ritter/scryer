//! Wavefront `.mtl` reader.
//!
//! Reads `Kd`, `d`/`Tr`, `map_Kd`, the PBR terms `Pr`, `Pm`, `Ke` and their maps, and
//! the normal map (`norm`, or `map_Bump`/`bump`, which exporters use for normal and
//! height maps alike); other directives are skipped. A malformed value on a read
//! directive is an error. Map paths are returned unresolved.

use thiserror::Error;

/// One `newmtl` block.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    /// Block name.
    pub name: String,
    /// Diffuse colour, each channel `0..=1`; white by default.
    pub diffuse: [f32; 3],
    /// Opacity `0..=1`: `d`, or `1 - Tr`.
    pub opacity: f32,
    /// The `map_Kd` path as written.
    pub diffuse_map: Option<String>,
    /// Roughness `0..=1` (`Pr`), if declared.
    pub roughness: Option<f32>,
    /// Metalness `0..=1` (`Pm`), if declared.
    pub metallic: Option<f32>,
    /// Emitted colour (`Ke`), each channel `0..=1`; black by default.
    pub emission: [f32; 3],
    /// The `map_Pr` path: roughness in the image's green channel.
    pub roughness_map: Option<String>,
    /// The `map_Pm` path: metalness in the image's blue channel.
    pub metallic_map: Option<String>,
    /// The `map_Ke` path.
    pub emissive_map: Option<String>,
    /// The `norm` path: a tangent-space normal map.
    pub normal_map: Option<String>,
    /// The `map_Bump` or `bump` path: a normal map or a height map.
    pub bump_map: Option<String>,
}

impl Material {
    /// White, opaque, no map: the format's defaults.
    pub fn uncoloured(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            diffuse: [1.0, 1.0, 1.0],
            opacity: 1.0,
            diffuse_map: None,
            roughness: None,
            metallic: None,
            emission: [0.0; 3],
            roughness_map: None,
            metallic_map: None,
            emissive_map: None,
            normal_map: None,
            bump_map: None,
        }
    }

    /// Whether the block declares metal-roughness shading: `Pr`, `Pm` or one of their maps.
    #[must_use]
    pub const fn is_pbr(&self) -> bool {
        self.roughness.is_some()
            || self.metallic.is_some()
            || self.roughness_map.is_some()
            || self.metallic_map.is_some()
    }

    /// The diffuse colour as RGBA8 bytes.
    #[must_use]
    pub fn diffuse_bytes(&self) -> [u8; 4] {
        // Clamped first, so the cast cannot truncate.
        let byte = |channel: f32| (channel.clamp(0.0, 1.0) * 255.0).round() as u8;
        [byte(self.diffuse[0]), byte(self.diffuse[1]), byte(self.diffuse[2]), byte(self.opacity)]
    }
}

/// Every block in a material file, in file order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MaterialLibrary {
    materials: Vec<Material>,
}

impl MaterialLibrary {
    /// The block named `name`, matched exactly.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Material> {
        self.materials.iter().find(|material| material.name == name)
    }

    /// The first block, for a mesh that names none.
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
    /// A supported directive had a missing or invalid value.
    #[error("material file line {line}: {reason}")]
    BadLine {
        /// 1-based line number.
        line: usize,
        /// What went wrong.
        reason: String,
    },
}

/// Parse Wavefront `.mtl` text; a file with no `newmtl` block yields an empty library.
///
/// # Errors
///
/// [`MtlError`] if the bytes are not UTF-8, or a supported directive is missing
/// its value or has a non-numeric one. Out-of-range numbers are clamped.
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
                let colour = rgb(rest, line, "Kd")?;
                last(&mut materials, line)?.diffuse = colour;
            }
            "Ke" => {
                let colour = rgb(rest, line, "Ke")?;
                last(&mut materials, line)?.emission = colour;
            }
            "Pr" => {
                let value = unit(word(rest, line, "Pr")?, line, "Pr")?;
                last(&mut materials, line)?.roughness = Some(value);
            }
            "Pm" => {
                let value = unit(word(rest, line, "Pm")?, line, "Pm")?;
                last(&mut materials, line)?.metallic = Some(value);
            }
            "d" => {
                last(&mut materials, line)?.opacity = unit(word(rest, line, "d")?, line, "d")?;
            }
            "Tr" => {
                let transmitted = unit(word(rest, line, "Tr")?, line, "Tr")?;
                last(&mut materials, line)?.opacity = 1.0 - transmitted;
            }
            "map_Kd" | "map_Pr" | "map_Pm" | "map_Ke" | "norm" | "map_Bump" | "map_bump"
            | "bump" => {
                let path = map_path(source, rest).ok_or_else(|| MtlError::BadLine {
                    line,
                    reason: format!("{directive} names no file"),
                })?;
                let block = last(&mut materials, line)?;
                let slot = match directive {
                    "map_Kd" => &mut block.diffuse_map,
                    "map_Pr" => &mut block.roughness_map,
                    "map_Pm" => &mut block.metallic_map,
                    "map_Ke" => &mut block.emissive_map,
                    "norm" => &mut block.normal_map,
                    _ => &mut block.bump_map,
                };
                *slot = Some(path);
            }
            // Unsupported and unknown directives are skipped.
            _ => {}
        }
    }
    Ok(MaterialLibrary { materials })
}

/// The most recently declared block.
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

/// One number, clamped to `0..=1`.
fn unit(text: &str, line: usize, directive: &str) -> Result<f32, MtlError> {
    let value: f32 = text.parse().map_err(|_| MtlError::BadLine {
        line,
        reason: format!("{directive} expects a number between 0 and 1, got {text:?}"),
    })?;
    Ok(value.clamp(0.0, 1.0))
}

/// Three channels, each clamped to `0..=1`.
fn rgb(words: &[&str], line: usize, directive: &str) -> Result<[f32; 3], MtlError> {
    if words.len() < 3 {
        return Err(MtlError::BadLine {
            line,
            reason: format!("{directive} needs three components"),
        });
    }
    let channel = |text: &str| -> Result<f32, MtlError> {
        text.parse::<f32>().map_err(|_| MtlError::BadLine {
            line,
            reason: format!("{directive} expects numbers, got {text:?}"),
        })
    };
    Ok([
        channel(words[0])?.clamp(0.0, 1.0),
        channel(words[1])?.clamp(0.0, 1.0),
        channel(words[2])?.clamp(0.0, 1.0),
    ])
}

/// The path on a map line: the quoted text, else the last word.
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
    // Parsed decimals compare exactly.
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
    // Parsed decimals compare exactly.
    #[allow(clippy::float_cmp)]
    fn the_formats_defaults_stand_until_a_block_says_otherwise() {
        let got = library("newmtl plain\n");
        let plain = got.get("plain").expect("plain was declared");
        assert_eq!(plain.diffuse, [1.0, 1.0, 1.0]);
        assert_eq!(plain.opacity, 1.0);
        assert_eq!(plain.diffuse_map, None);
    }

    #[test]
    // Parsed decimals compare exactly.
    #[allow(clippy::float_cmp)]
    fn transmittance_is_opacity_read_the_other_way_round() {
        let got = library("newmtl glass\nTr 0.25\n");
        assert_eq!(got.first().expect("one block").opacity, 0.75);
        // The last of `d` and `Tr` wins.
        let both = library("newmtl glass\nTr 0.25\nd 1\n");
        assert_eq!(both.first().expect("one block").opacity, 1.0);
    }

    #[test]
    // Parsed decimals compare exactly.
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
    // Parsed decimals compare exactly.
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
    // Parsed decimals compare exactly.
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
Ps 0.0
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
    // Parsed decimals compare exactly.
    #[allow(clippy::float_cmp)]
    fn a_block_declares_metal_roughness_emission_and_their_maps() {
        let got = library(
            "\
newmtl foil
Pr 0.3
Pm 0.9
Ke 0.2 0.1 0.0
map_Pr foil_orm.png
map_Pm foil_orm.png
map_Ke foil_glow.png
norm foil_normal.png
map_Bump -bm 1.0 foil_bump.png
",
        );
        let foil = got.get("foil").expect("foil was declared");
        assert_eq!((foil.roughness, foil.metallic), (Some(0.3), Some(0.9)));
        assert_eq!(foil.emission, [0.2, 0.1, 0.0]);
        assert_eq!(foil.roughness_map.as_deref(), Some("foil_orm.png"));
        assert_eq!(foil.metallic_map.as_deref(), Some("foil_orm.png"));
        assert_eq!(foil.emissive_map.as_deref(), Some("foil_glow.png"));
        assert_eq!(foil.normal_map.as_deref(), Some("foil_normal.png"));
        assert_eq!(foil.bump_map.as_deref(), Some("foil_bump.png"));
        assert!(foil.is_pbr());
    }

    #[test]
    fn a_block_without_metal_or_roughness_is_not_pbr() {
        let got = library("newmtl paint\nKd 0.5 0.5 0.5\nKe 1 0 0\nnorm n.png\n");
        assert!(
            !got.first().expect("one block").is_pbr(),
            "emission and normals alone are not PBR"
        );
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
            ("newmtl a\nnorm\n", "norm"),
            ("newmtl a\nKe 1 1\n", "Ke needs three"),
            ("newmtl a\nPr rough\n", "Pr"),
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
    // Parsed decimals compare exactly.
    #[allow(clippy::float_cmp)]
    fn carriage_returns_do_not_hide_a_directive() {
        let got = library("newmtl hull\r\nKd 0.2 0.3 0.4\r\n");
        assert_eq!(got.get("hull").expect("crlf block").diffuse, [0.2, 0.3, 0.4]);
    }
}
