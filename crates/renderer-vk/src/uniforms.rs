//! Pipeline uniform plumbing: a single-binding uniform layout shared by
//! every pipeline, plus a pool its descriptor sets come from.
//!
//! WGSL has no push constants, so even a triangle's color arrives as a
//! uniform buffer — the same route the scene's matrices and light
//! parameters will take. Sets are short-lived: allocated per draw
//! sequence, released once the frame's fence has passed.

use ash::vk;

use crate::device::{DeviceError, Gpu, GpuBuffer};

/// How many uniform descriptor sets the pool starts with.
const POOL_CHUNK: u32 = 256;

/// The shared uniform binding: one buffer, readable from any stage, so
/// the same layout serves fragment colors and vertex matrices alike.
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
                    // One set per uniform buffer, each freed when that buffer is:
                    // the pool has to be created to allow it.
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

    /// Return a set obtained from [`Env::bind`] to the pool. Only call
    /// once the GPU is done reading it (after the frame's fence).
    pub fn release(&self, gpu: &Gpu, set: vk::DescriptorSet) {
        // SAFETY: set came from this pool and no pending work uses it;
        // a failed free only happens on device loss.
        let _ = unsafe { gpu.device().free_descriptor_sets(self.pool, &[set]) };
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

/// A host-visible uniform buffer filled from `bytes` (padded to a
/// multiple of 16 so any binding size rule is satisfied).
pub fn buffer_from_bytes(gpu: &Gpu, bytes: &[u8]) -> Result<GpuBuffer, DeviceError> {
    let padded = (bytes.len() + 15) & !15;
    let buffer = gpu.create_buffer(
        u64::try_from(padded).unwrap_or(u64::MAX),
        vk::BufferUsageFlags::UNIFORM_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::HOST_CACHED,
    )?;
    // SAFETY: memory is HOST_VISIBLE|HOST_COHERENT; the mapped range
    // covers exactly `bytes.len()` bytes of the allocation, and bytes are
    // copied from a live slice of the same length. unmap pairs the map.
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
