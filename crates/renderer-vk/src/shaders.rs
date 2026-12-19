//! Embedded WGSL shader sources, compiled to SPIR-V at startup by naga.
//!
//! A unit test compiles every source, so a broken shader fails CI rather than startup.

use ash::vk;
use thiserror::Error;

use crate::device::DeviceError;

/// Solid-color test triangle.
pub const TRIANGLE: &str = include_str!("../shaders/triangle.wgsl");

/// Fullscreen textured triangle.
pub const QUAD: &str = include_str!("../shaders/quad.wgsl");

/// Equirectangular sky.
pub const SKY: &str = include_str!("../shaders/sky.wgsl");

/// Lit mesh pipeline for planets and spacecraft.
pub const PLANET: &str = include_str!("../shaders/planet.wgsl");

/// Spacecraft surface with normal, metal-roughness and emissive maps.
pub const CRAFT: &str = include_str!("../shaders/craft.wgsl");

/// Errors from the WGSL -> SPIR-V toolchain or module creation.
#[derive(Debug, Error)]
pub enum ShaderError {
    /// The WGSL source failed to parse.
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

/// Compiled SPIR-V words.
pub struct Spv(Vec<u32>);

impl std::fmt::Debug for Spv {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Spv").field(&self.0.len()).finish()
    }
}

/// Translate WGSL to SPIR-V, keeping every entry point.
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
    // No ADJUST_COORDINATE_SPACE: the camera math already targets Vulkan's y-down NDC.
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
/// [`ShaderError::Device`] if the driver refuses the module.
pub fn create_module(device: &ash::Device, code: &Spv) -> Result<vk::ShaderModule, ShaderError> {
    let info = vk::ShaderModuleCreateInfo {
        code_size: std::mem::size_of_val(code.0.as_slice()),
        p_code: code.0.as_ptr(),
        ..Default::default()
    };
    // SAFETY: p_code points at code_size bytes of live, 4-aligned words.
    Ok(unsafe { device.create_shader_module(&info, None) }.map_err(DeviceError::from)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every embedded shader translates to SPIR-V without a GPU.
    #[test]
    fn every_embedded_source_compiles() {
        let sources = [
            ("triangle", TRIANGLE),
            ("quad", QUAD),
            ("sky", SKY),
            ("planet", PLANET),
            ("craft", CRAFT),
        ];
        for (name, source) in sources {
            let spv = compile(name, source).unwrap_or_else(|err| panic!("{err}"));
            assert!(spv.0.len() > 5, "{name}: implausibly small SPIR-V");
            // SPIR-V magic number, little-endian.
            assert_eq!(spv.0[0], 0x0723_0203, "{name}: bad magic");
        }
    }
}
