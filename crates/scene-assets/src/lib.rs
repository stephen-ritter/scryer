//! # scene-assets
//!
//! Resolution and loading of scene assets: the repository asset manifest
//! (every reused file's provenance and license), celestial body texture
//! sets, skyboxes, spacecraft meshes (`obj` with `mtl`, `glb` including
//! Draco/meshopt payloads), and the model-key registry that maps
//! `modelDictionaryKey` strings onto concrete meshes.
//!
//! This slice implements [`Catalog`]: the `--assets` directory and its
//! `MANIFEST`. A manifest directory is authoritative — every listed file
//! must exist with a matching sha256, licensed content never loads
//! silently corrupted. A directory without a manifest is accepted by
//! file name alone (an unhashed overlay of the user's own files).
//! Textures (`jpg`/`png`) resolve through [`Catalog::texture`]; `obj`
//! files ride the same index as [`Catalog::mesh_source`] overlays, the way
//! an operator hands scryer geometry it does not carry. A missing directory,
//! bad hash, or undecodable image only ever removes that one asset;
//! rendering itself never depends on them.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use tracing::warn;

/// Largest texture dimension accepted; larger files are skipped.
const MAX_TEXTURE_DIMENSION: u32 = 16_384;

/// A decoded RGBA8 texture, ready for upload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedImage {
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// Row-major RGBA8 bytes, `width * height * 4` of them.
    pub rgba: Vec<u8>,
}

/// What an assets directory offers: equirectangular textures keyed by
/// lower-case name — celestial bodies (`earth`, `mars`, ...) plus the
/// `sky` panorama.
#[derive(Clone, Debug, Default)]
pub struct Catalog {
    files: BTreeMap<String, PathBuf>,
}

impl Catalog {
    /// Index `dir`: through `MANIFEST` when present (tab-separated
    /// `name file sha256 license attribution url`, `#` comments), else
    /// by file stem. Individual problems warn and drop that entry.
    #[must_use]
    pub fn load(dir: &Path) -> Self {
        let manifest = dir.join("MANIFEST");
        if manifest.is_file() {
            Self::from_manifest(&manifest)
        } else if dir.is_dir() {
            warn!(directory = %dir.display(), "assets directory has no MANIFEST; trusting file names");
            Self::from_scan(dir)
        } else {
            warn!(
                directory = %dir.display(),
                "assets directory absent; bodies draw flat, sky stays black"
            );
            Self::default()
        }
    }

    /// The decoded texture registered under `name`, or `None` (absent,
    /// unreadable, oversized).
    #[must_use]
    pub fn texture(&self, name: &str) -> Option<DecodedImage> {
        let path = self.files.get(&name.to_ascii_lowercase())?;
        if has_extension(path, "obj") {
            return None;
        }
        crate::image(path)
    }

    /// The raw bytes of the mesh file registered under `name` (an
    /// `obj` overlay for a built-in model key, or for a custom
    /// texture), `None` when absent or unreadable. Reading a mesh is
    /// opt-in: nothing is ever fetched, only what the operator placed
    /// in the directory is used.
    #[must_use]
    pub fn mesh_source(&self, name: &str) -> Option<Vec<u8>> {
        let path = self.mesh_path(name)?;
        let bytes = std::fs::read(&path).ok()?;
        // 64 MiB of obj text is far beyond any spacecraft mesh; a file
        // past it is a mistake, not a model.
        if bytes.len() > 64 * 1024 * 1024 {
            warn!(file = %path.display(), "mesh file absurdly large; ignored");
            return None;
        }
        Some(bytes)
    }

    /// Where the mesh registered under `name` lives, when one does.
    ///
    /// A mesh's own decoration sits beside it — the `.mtl` its `mtllib` line
    /// names, and whatever that file points at — so a caller honouring paint
    /// needs the path, not just the bytes.
    #[must_use]
    pub fn mesh_path(&self, name: &str) -> Option<PathBuf> {
        let path = self.files.get(&name.to_ascii_lowercase())?;
        has_extension(path, "obj").then(|| path.clone())
    }

    /// The equirectangular background panorama, if the catalog has one.
    #[must_use]
    pub fn panorama(&self) -> Option<DecodedImage> {
        self.texture("sky")
    }

    fn from_manifest(manifest: &Path) -> Self {
        let Ok(text) = std::fs::read_to_string(manifest) else {
            warn!(file = %manifest.display(), "manifest unreadable; no assets");
            return Self::default();
        };
        let dir = manifest.parent().unwrap_or_else(|| Path::new("."));
        let mut files = BTreeMap::new();
        for line in text.lines() {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let mut fields = line.split('\t');
            let (Some(name), Some(file), Some(hash)) =
                (fields.next(), fields.next(), fields.next())
            else {
                warn!(line, "malformed manifest entry; skipped");
                continue;
            };
            if name.is_empty() || file.is_empty() || hash.is_empty() {
                warn!(line, "manifest entry lacks a field; skipped");
                continue;
            }
            let path = dir.join(file);
            if !path.is_file() {
                warn!(entry = name, file, "asset file absent; run scripts/fetch_assets.sh");
                continue;
            }
            if sha256_hex(&path).as_deref() != Some(hash) {
                warn!(entry = name, file = %path.display(), "sha256 mismatch; asset rejected");
                continue;
            }
            files.insert(name.to_ascii_lowercase(), path);
        }
        Self { files }
    }

    fn from_scan(dir: &Path) -> Self {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return Self::default();
        };
        let mut files = BTreeMap::new();
        for entry in entries.flatten() {
            let path = entry.path();
            let stem = path.file_stem().and_then(|s| s.to_str()).map(str::to_ascii_lowercase);
            let extension = path.extension().and_then(|s| s.to_str()).map(str::to_ascii_lowercase);
            let (Some(name), Some(extension)) = (stem, extension) else {
                continue;
            };
            if matches!(extension.as_str(), "jpg" | "jpeg" | "png" | "obj")
                && !files.contains_key(&name)
            {
                files.insert(name, path);
            }
        }
        Self { files }
    }
}

/// Lower-case hex sha256 of a file, `None` if it cannot be read.
fn sha256_hex(path: &Path) -> Option<String> {
    let mut file = File::open(path).ok()?;
    let mut digest = Sha256::new();
    let mut chunk = vec![0u8; 64 * 1024];
    loop {
        let read = file.read(&mut chunk).ok()?;
        if read == 0 {
            break;
        }
        digest.update(&chunk[..read]);
    }
    let code = digest.finalize();
    let mut hex = String::with_capacity(64);
    for byte in code {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Some(hex)
}

/// Decode any supported image to RGBA8; oversized or broken files give
/// `None` after a warning.
/// Whether `path` carries `wanted` as its extension, whatever case the
/// file system used.
fn has_extension(path: &Path, wanted: &str) -> bool {
    path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case(wanted))
}

/// Decode an image file for upload: RGBA bytes plus its dimensions.
///
/// Public because a mesh's paint does not always come from the catalog. The
/// catalog is what the operator placed in `--assets`; a model file may point at
/// an image beside itself, and that file is named by the world rather than
/// registered here. The dimension cap and the warnings are the same either way.
///
/// `None` when the file cannot be opened, is not an image this crate reads, or
/// exceeds [`MAX_TEXTURE_DIMENSION`].
#[must_use]
pub fn image(path: &Path) -> Option<DecodedImage> {
    let reader = image::ImageReader::open(path).ok().and_then(|reader| reader.decode().ok());
    let Some(img) = reader else {
        warn!(file = %path.display(), "image decode failed; texture skipped");
        return None;
    };
    let (width, height) = (img.width(), img.height());
    if width > MAX_TEXTURE_DIMENSION || height > MAX_TEXTURE_DIMENSION {
        warn!(
            file = %path.display(),
            width, height, "texture exceeds the dimension cap; skipped"
        );
        return None;
    }
    let rgba = img.to_rgba8();
    Some(DecodedImage { width, height, rgba: rgba.into_raw() })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch directory unique to this test process invocation.
    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "scene-assets-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("wall clock after 1970")
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    /// A tiny checkered PNG and its manifest line; returns its hex sha.
    fn write_probe_png(dir: &Path, name: &str) -> String {
        let pixels: Vec<u8> = (0..4).flat_map(|i| [10u8 + i, 20, 30, 255]).collect::<Vec<u8>>();
        let image = image::RgbaImage::from_raw(2, 2, pixels).expect("2x2");
        let path = dir.join(name);
        image.save(&path).expect("encode png");
        sha256_hex(&path).expect("file is readable")
    }

    #[test]
    fn overlay_obj_files_read_as_meshes_never_as_textures() {
        let dir = scratch("mesh-overlay");
        let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
        std::fs::write(dir.join("bsksat.obj"), obj).expect("obj");
        write_probe_png(&dir, "earth.png");
        let catalog = Catalog::load(&dir);
        assert_eq!(catalog.mesh_source("bsksat").expect("mesh bytes"), obj.as_bytes());
        assert!(catalog.mesh_source("earth").is_none(), "a png is not a mesh");
        assert!(catalog.texture("bsksat").is_none(), "an obj is not a texture");
        assert!(catalog.mesh_source("absent").is_none());
    }

    #[test]
    fn manifest_round_trip_serves_verified_bytes() {
        let dir = scratch("round-trip");
        let hash = write_probe_png(&dir, "probe.png");
        std::fs::write(
            dir.join("MANIFEST"),
            format!("# comment\nprobe\tprobe.png\t{hash}\tISC\tme\thttps://example\n"),
        )
        .expect("manifest");
        let catalog = Catalog::load(&dir);
        let texture = catalog.texture("probe").expect("verified texture");
        assert_eq!((texture.width, texture.height), (2, 2));
        assert_eq!(&texture.rgba[0..4], &[10, 20, 30, 255]);
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn a_hash_mismatch_rejects_the_file() {
        let dir = scratch("mismatch");
        write_probe_png(&dir, "probe.png");
        std::fs::write(
            dir.join("MANIFEST"),
            "probe\tprobe.png\t0000000000000000000000000000000000000000000000000000000000000000\tISC\tme\thttps://example\n",
        )
        .expect("manifest");
        let catalog = Catalog::load(&dir);
        assert!(catalog.texture("probe").is_none(), "tampered hash must not load");
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn a_manifest_names_missing_files_as_skips_not_panics() {
        let dir = scratch("absent");
        std::fs::write(
            dir.join("MANIFEST"),
            "earth\tgone.png\tdeadbeef\tISC\tme\thttps://example\n",
        )
        .expect("manifest");
        let catalog = Catalog::load(&dir);
        assert!(catalog.texture("earth").is_none());
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn without_a_manifest_files_are_found_by_name() {
        let dir = scratch("scan");
        write_probe_png(&dir, "Earth.PNG");
        let catalog = Catalog::load(&dir);
        let texture = catalog.texture("earth").expect("stem lookup is case-insensitive");
        assert_eq!((texture.width, texture.height), (2, 2));
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn a_missing_directory_is_just_an_empty_catalog() {
        let catalog = Catalog::load(Path::new("/nonexistent-scryer-assets"));
        assert!(catalog.panorama().is_none());
    }
}
