//! The single-binding uniform layout shared by every pipeline, and its descriptor pools.
//!
//! Sets are allocated per frame and released after the frame's fence signals.

use ash::vk;

use crate::descriptors::{PoolChain, PooledSet};
use crate::device::{DeviceError, Gpu, GpuBuffer};

/// Uniform descriptor sets per pool.
pub const POOL_CHUNK: u32 = 256;

/// Uniform buffer layout visible to vertex and fragment stages, plus its pools.
pub struct Env {
    layout: vk::DescriptorSetLayout,
    pub(crate) pools: PoolChain,
}

impl Env {
    /// Create the layout and the first descriptor pool.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Vk`] if either object fails to create.
    pub fn new(gpu: &Gpu) -> Result<Self, DeviceError> {
        let device = gpu.device();
        let binding = vk::DescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            ..Default::default()
        };
        // SAFETY: binding is a plain value struct.
        let layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo {
                    binding_count: 1,
                    p_bindings: std::ptr::from_ref(&binding),
                    ..Default::default()
                },
                None,
            )
        }?;
        let pools = match PoolChain::new(gpu, &[vk::DescriptorType::UNIFORM_BUFFER], POOL_CHUNK) {
            Ok(pools) => pools,
            Err(err) => {
                // SAFETY: the layout was just created and nothing uses it.
                unsafe { device.destroy_descriptor_set_layout(layout, None) };
                return Err(err);
            }
        };
        Ok(Self { layout, pools })
    }

    /// The layout pipelines bind this environment with.
    pub const fn layout(&self) -> vk::DescriptorSetLayout {
        self.layout
    }

    /// Bind `buffer` at binding 0 in a fresh set.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Vk`] if no set can be allocated.
    pub fn bind(&mut self, gpu: &Gpu, buffer: &GpuBuffer) -> Result<PooledSet, DeviceError> {
        let pooled = self.pools.allocate(gpu, self.layout)?;
        let buffer_info =
            vk::DescriptorBufferInfo { buffer: buffer.buffer, offset: 0, range: vk::WHOLE_SIZE };
        let writes = [vk::WriteDescriptorSet {
            dst_set: pooled.set,
            dst_binding: 0,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
            p_buffer_info: std::ptr::from_ref(&buffer_info),
            ..Default::default()
        }];
        // SAFETY: set and buffer are live; buffer_info lives for the call.
        unsafe { gpu.device().update_descriptor_sets(&writes, &[]) };
        Ok(pooled)
    }

    /// Return a set from [`Env::bind`] after the GPU has finished reading it.
    pub fn release(&self, gpu: &Gpu, set: PooledSet) {
        self.pools.free(gpu, set);
    }

    /// Upload `bytes` to a new uniform buffer and bind it in a fresh set.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Vk`] if the buffer or set cannot be made; nothing is left allocated.
    pub fn upload(&mut self, gpu: &Gpu, bytes: &[u8]) -> Result<Uniform, DeviceError> {
        let buffer = buffer_from_bytes(gpu, bytes)?;
        match self.bind(gpu, &buffer) {
            Ok(set) => Ok(Uniform { buffer, set }),
            Err(err) => {
                gpu.destroy_buffer(buffer);
                Err(err)
            }
        }
    }

    /// Free a [`Uniform`] after the GPU has finished reading it.
    pub fn release_uniform(&self, gpu: &Gpu, uniform: Uniform) {
        self.release(gpu, uniform.set);
        gpu.destroy_buffer(uniform.buffer);
    }

    /// Tear down layout and pools. Call while the device lives.
    pub fn destroy(&self, gpu: &Gpu) {
        self.pools.destroy(gpu);
        // SAFETY: no surviving set references the layout.
        unsafe { gpu.device().destroy_descriptor_set_layout(self.layout, None) };
    }
}

/// A uniform buffer and the set that binds it.
#[derive(Debug)]
pub struct Uniform {
    buffer: GpuBuffer,
    set: PooledSet,
}

impl Uniform {
    /// The descriptor set to bind.
    pub const fn set(&self) -> vk::DescriptorSet {
        self.set.set
    }
}

/// Host-visible uniform buffer holding `bytes`, padded to a multiple of 16.
pub fn buffer_from_bytes(gpu: &Gpu, bytes: &[u8]) -> Result<GpuBuffer, DeviceError> {
    let padded = (bytes.len() + 15) & !15;
    crate::transfer::host_buffer_with(
        gpu,
        u64::try_from(padded).unwrap_or(u64::MAX),
        vk::BufferUsageFlags::UNIFORM_BUFFER,
        bytes,
    )
}
