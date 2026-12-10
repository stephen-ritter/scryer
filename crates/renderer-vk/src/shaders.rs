//! WGSL shader sources, compiled to SPIR-V at renderer startup by naga.
//!
//! There is no shader build step: the `.wgsl` files under `shaders/` are
//! embedded with `include_str!` and translated in-process by the
//! `naga` crate pinned in `Cargo.lock`. That makes the toolchain part of
//! the dependency graph (no system compiler, no committed binaries, no
//! drift between source and artifact), and a plain unit test compiles
//! every embedded source so errors fail CI rather than app startup.

use ash::vk;
use thiserror::Error;

use crate::device::DeviceError;

/// The plumbing triangle (uniform-buffer color, `vs_main` + `fs_main`).
pub const TRIANGLE: &str = include_str!("../shaders/triangle.wgsl");

/// The fullscreen textured triangle (`vs_main` + `fs_main`).
pub const QUAD: &str = include_str!("../shaders/quad.wgsl");

/// The equirectangular sky (`vs_main` + `fs_main`).
pub const SKY: &str = include_str!("../shaders/sky.wgsl");

/// The lit planet mesh pipeline (`vs_main` + `fs_main`).
pub const PLANET: &str = include_str!("../shaders/planet.wgsl");

/// Errors from the WGSL -> SPIR-V toolchain or module creation.
#[derive(Debug, Error)]
pub enum ShaderError {
    /// The WGSL source failed to parse; the message is naga's
    /// span-annotated diagnostic.
    #[error("`{name}` failed to parse:\n{message}")]
    Parse {
        /// Shader name for context.
        name: String,
        /// naga's rendered diagnostic.
        message: String,
    },
    /// The parsed module failed validation.
    #[error("`{name}` failed validation:\n{message}")]
    Validate {
        /// Shader name for context.
        name: String,
        /// Validation message.
        message: String,
    },
    /// SPIR-V generation failed.
    #[error("`{name}` failed SPIR-V emission:\n{message}")]
    Emit {
        /// Shader name for context.
        name: String,
        /// Emission message.
        message: String,
    },
    /// Device-level module creation failed.
    #[error(transparent)]
    Device(#[from] DeviceError),
}

/// A compiled SPIR-V module, held as `u32` words exactly as the driver
/// wants them.
pub struct Spv(Vec<u32>);

impl std::fmt::Debug for Spv {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The words run to thousands of entries: the count is the useful part.
        f.debug_tuple("Spv").field(&self.0.len()).finish()
    }
}

/// Translate WGSL to SPIR-V with naga's default Vulkan-oriented options.
///
/// The output contains every entry point of the source (a Vulkan shader
/// module may host several; pipeline stages select one by name).
///
/// # Errors
///
/// [`ShaderError::Parse`] if the source is not valid WGSL,
/// [`ShaderError::Validate`] if it parses but fails validation, and
/// [`ShaderError::Emit`] if valid WGSL cannot be written out as SPIR-V.
pub fn compile(name: &str, source: &str) -> Result<Spv, ShaderError> {
    let module = naga::front::wgsl::parse_str(source).map_err(|err| ShaderError::Parse {
        name: name.to_string(),
        message: err.emit_to_string(source),
    })?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::default(),
        naga::valid::Capabilities::default(),
    )
    .validate(&module)
    .map_err(|err| ShaderError::Validate {
        name: name.to_string(),
        message: err.emit_to_string(source),
    })?;
    // Naga's defaults assume WGSL-authored shaders want WebGPU's Y-up
    // clip space and flip Position.y (ADJUST_COORDINATE_SPACE). Scryer
    // writes Vulkan-direct geometry (camera math targets y-down NDC),
    // so the flip must stay off; varyings like uv follow the source and
    // would otherwise disagree with the flipped positions.
    let options = naga::back::spv::Options {
        flags: naga::back::spv::WriterFlags::empty(),
        ..Default::default()
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, None)
        .map_err(|err| ShaderError::Emit { name: name.to_string(), message: err.to_string() })?;
    Ok(Spv(words))
}

/// Create a `VkShaderModule` from compiled SPIR-V words.
///
/// # Errors
///
/// [`ShaderError::Vk`] if the driver refuses the module.
///
/// # Panics
///
/// If the module needs more than `u32::MAX` words. No compiled shader does.
pub fn create_module(device: &ash::Device, code: &Spv) -> Result<vk::ShaderModule, ShaderError> {
    let info = vk::ShaderModuleCreateInfo {
        // unwrap: a shader is far below any byte-length limit.
        code_size: usize::try_from(
            u64::from(u32::try_from(code.0.len()).expect("shader word count fits u32")) * 4,
        )
        .expect("shader byte length fits usize"),
        p_code: code.0.as_ptr(),
        ..Default::default()
    };
    // SAFETY: p_code points at code_size bytes of live, 4-aligned words.
    Ok(unsafe { device.create_shader_module(&info, None) }.map_err(DeviceError::from)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every embedded shader must translate cleanly. This test needs no
    /// GPU: it is the CI gate that a `.wgsl` edit is not broken.
    #[test]
    fn every_embedded_source_compiles() {
        let sources = [("triangle", TRIANGLE), ("quad", QUAD), ("sky", SKY), ("planet", PLANET)];
        for (name, source) in sources {
            let spv = compile(name, source).unwrap_or_else(|err| panic!("{err}"));
            assert!(spv.0.len() > 5, "{name}: implausibly small SPIR-V");
            // SPIR-V magic number, little-endian.
            assert_eq!(spv.0[0], 0x0723_0203, "{name}: bad magic");
        }
    }
}
