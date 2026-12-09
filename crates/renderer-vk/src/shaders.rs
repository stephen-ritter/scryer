//! Frozen SPIR-V shader blobs and their module creation.
//!
//! The `.spv` files are committed next to their GLSL sources; regenerate
//! deliberately with `scripts/compile_shaders.sh` (see the crate README
//! notes). `include_bytes!` yields byte alignment, but `VkShaderModule`
//! wants `*const u32`, so every blob goes through a 4-byte-aligned
//! newtype and an alignment-checked cast before its pointer is taken.

use ash::vk;

use crate::device::{DeviceError, Gpu};

/// A byte blob guaranteed 4-byte aligned, safe to reinterpret as `u32`
/// words.
#[repr(align(4))]
pub struct AlignedSpv<const N: usize>([u8; N]);

impl<const N: usize> AlignedSpv<N> {
    /// The module code as `u32` words (SPIR-V is host-endian, and
    /// `try_cast_slice` verifies alignment rather than assuming it).
    fn words(&self) -> Result<&[u32], DeviceError> {
        bytemuck::try_cast_slice(&self.0)
            .map_err(|_| DeviceError::Vk(vk::Result::ERROR_INITIALIZATION_FAILED))
    }
}

/// The plumbing triangle's vertex stage.
pub static TRIANGLE_VERT: AlignedSpv<{ include_bytes!("../shaders/triangle.vert.spv").len() }> =
    AlignedSpv(*include_bytes!("../shaders/triangle.vert.spv"));

/// The plumbing triangle's fragment stage.
pub static TRIANGLE_FRAG: AlignedSpv<{ include_bytes!("../shaders/triangle.frag.spv").len() }> =
    AlignedSpv(*include_bytes!("../shaders/triangle.frag.spv"));

/// The fullscreen textured triangle's vertex stage.
pub static QUAD_VERT: AlignedSpv<{ include_bytes!("../shaders/quad.vert.spv").len() }> =
    AlignedSpv(*include_bytes!("../shaders/quad.vert.spv"));

/// The fullscreen textured triangle's fragment stage.
pub static QUAD_FRAG: AlignedSpv<{ include_bytes!("../shaders/quad.frag.spv").len() }> =
    AlignedSpv(*include_bytes!("../shaders/quad.frag.spv"));

/// Create a shader module from an aligned SPIR-V blob.
///
/// # Errors
///
/// [`DeviceError::Vk`] if the driver rejects the module.
pub fn create_module<const N: usize>(
    gpu: &Gpu,
    code: &AlignedSpv<N>,
) -> Result<vk::ShaderModule, DeviceError> {
    let words = code.words()?;
    let info =
        vk::ShaderModuleCreateInfo { code_size: N, p_code: words.as_ptr(), ..Default::default() };
    // SAFETY: `words` is alignment-checked, 4-byte sized, and lives for
    // the call; code_size is the blob's exact byte length.
    unsafe { gpu.device().create_shader_module(&info, None) }.map_err(Into::into)
}
