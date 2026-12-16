//! The single-binding uniform layout shared by every pipeline, and its descriptor pool.
//!
//! Sets are allocated per frame and released after the frame's fence signals.

use ash::vk;

use crate::device::{DeviceError, Gpu, GpuBuffer};

/// How many uniform descriptor sets the pool starts with.
const POOL_CHUNK: u32 = 256;

/// Uniform buffer layout visible to vertex and fragment stages, plus its pool.
pub struct Env {
    layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
}

impl Env {
    /// Create the layout and descriptor pool.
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
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_BUFFER,
            descriptor_count: POOL_CHUNK,
        }];
        // SAFETY: pool_sizes lives for the call.
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo {
                    // Sets are freed individually, which requires this flag.
                    flags: vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET,
                    max_sets: POOL_CHUNK,
                    pool_size_count: 1,
                    p_pool_sizes: pool_sizes.as_ptr(),
                    ..Default::default()
                },
                None,
            )
        }?;
        Ok(Self { layout, pool })
    }

    /// The layout pipelines bind this environment with.
    pub const fn layout(&self) -> vk::DescriptorSetLayout {
        self.layout
    }

    /// Bind `buffer` at binding 0 in a fresh set.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Vk`] if the pool is exhausted.
    pub fn bind(&self, gpu: &Gpu, buffer: &GpuBuffer) -> Result<vk::DescriptorSet, DeviceError> {
        let device = gpu.device();
        // SAFETY: layout is live; one set from the pool.
        let set = unsafe {
            device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo {
                descriptor_pool: self.pool,
                descriptor_set_count: 1,
                p_set_layouts: std::ptr::from_ref(&self.layout),
                ..Default::default()
            })
        }?[0];
        let buffer_info =
            vk::DescriptorBufferInfo { buffer: buffer.buffer, offset: 0, range: vk::WHOLE_SIZE };
        let writes = [vk::WriteDescriptorSet {
            dst_set: set,
            dst_binding: 0,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
            p_buffer_info: std::ptr::from_ref(&buffer_info),
            ..Default::default()
        }];
        // SAFETY: set and buffer are live; buffer_info lives for the call.
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        Ok(set)
    }

    /// Return a set from [`Env::bind`] to the pool after the GPU has finished reading it.
    pub fn release(&self, gpu: &Gpu, set: vk::DescriptorSet) {
        // SAFETY: set came from this pool and no pending work uses it.
        if let Err(err) = unsafe { gpu.device().free_descriptor_sets(self.pool, &[set]) } {
            tracing::warn!(?err, "could not return a uniform descriptor set to its pool");
        }
    }

    /// Tear down layout and pool. Call while the device lives.
    pub fn destroy(&self, gpu: &Gpu) {
        // SAFETY: no surviving set references either object.
        unsafe {
            gpu.device().destroy_descriptor_set_layout(self.layout, None);
            gpu.device().destroy_descriptor_pool(self.pool, None);
        }
    }
}

/// Host-visible uniform buffer holding `bytes`, padded to a multiple of 16.
pub fn buffer_from_bytes(gpu: &Gpu, bytes: &[u8]) -> Result<GpuBuffer, DeviceError> {
    let padded = (bytes.len() + 15) & !15;
    let buffer = gpu.create_buffer(
        u64::try_from(padded).unwrap_or(u64::MAX),
        vk::BufferUsageFlags::UNIFORM_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::HOST_CACHED,
    )?;
    // SAFETY: host-visible coherent memory; the mapped range is exactly `bytes.len()` bytes.
    unsafe {
        let mapped = gpu.device().map_memory(
            buffer.memory,
            0,
            u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            vk::MemoryMapFlags::empty(),
        )?;
        std::ptr::copy_nonoverlapping(bytes.as_ptr().cast(), mapped, bytes.len());
        gpu.device().unmap_memory(buffer.memory);
    }
    Ok(buffer)
}
