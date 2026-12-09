//! Sampled 2D textures: device-local RGBA8 images with an upload pass,
//! one shared linear sampler, and a per-texture descriptor set.
//!
//! Every texture gets its own `VkDescriptorSet` at creation time against
//! the crate-wide layout (`binding 0`: sampled image, `binding 1`:
//! sampler). Scene texture counts are small and long-lived, so one set
//! per texture beats per-frame set management.

use ash::vk;

use crate::device::{DeviceError, Gpu, GpuImage};

/// How many descriptor sets (and samplers) the pool starts with. When
/// the scene outgrows this the pool grows in one more chunk.
const POOL_CHUNK: u32 = 128;

/// How the shared sampler wraps horizontally. Equirectangular content
/// (skies, planet albedos/normals) must wrap across the `u = 0 / 1`
/// seam; flat decals and flags stay clamped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WrapU {
    /// `CLAMP_TO_EDGE` in every direction.
    Clamp,
    /// `REPEAT` in `u`, `CLAMP_TO_EDGE` in `v` and `w`.
    Repeat,
}

/// The texture environment shared by every texture: the two samplers,
/// descriptor set layout, and the pool sets are carved from.
pub struct Env {
    clamp_sampler: vk::Sampler,
    wrap_u_sampler: vk::Sampler,
    pub(crate) layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
}

impl Env {
    /// Create the shared samplers, layout, and a fresh descriptor pool.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Vk`] if any object fails to create.
    pub fn new(gpu: &Gpu) -> Result<Self, DeviceError> {
        let device = gpu.device();
        let clamp_sampler = Self::create_sampler(gpu, vk::SamplerAddressMode::CLAMP_TO_EDGE)?;
        let wrap_u_sampler = Self::create_sampler(gpu, vk::SamplerAddressMode::REPEAT)?;

        // naga's SPIR-V keeps WebGPU's texture/sampler split, so the
        // binding is a sampled image at 0 and a sampler at 1 rather than
        // one combined sampler.
        let bindings = [
            vk::DescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::FRAGMENT,
                ..Default::default()
            },
            vk::DescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: vk::DescriptorType::SAMPLER,
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::FRAGMENT,
                ..Default::default()
            },
        ];
        let layout_info = vk::DescriptorSetLayoutCreateInfo {
            binding_count: bindings.len() as u32,
            p_bindings: bindings.as_ptr(),
            ..Default::default()
        };
        // SAFETY: bindings live for the call.
        let layout = unsafe { device.create_descriptor_set_layout(&layout_info, None) }?;

        let pool = Self::create_pool(gpu)?;
        Ok(Self { clamp_sampler, wrap_u_sampler, layout, pool })
    }

    fn create_sampler(
        gpu: &Gpu,
        address_mode_u: vk::SamplerAddressMode,
    ) -> Result<vk::Sampler, DeviceError> {
        let info = vk::SamplerCreateInfo {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::NEAREST,
            address_mode_u,
            address_mode_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_mode_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            ..Default::default()
        };
        // SAFETY: info is a plain value struct.
        unsafe { gpu.device().create_sampler(&info, None) }.map_err(Into::into)
    }

    /// The sampler a texture of this wrap policy samples through.
    const fn sampler(&self, wrap: WrapU) -> vk::Sampler {
        match wrap {
            WrapU::Clamp => self.clamp_sampler,
            WrapU::Repeat => self.wrap_u_sampler,
        }
    }

    fn create_pool(gpu: &Gpu) -> Result<vk::DescriptorPool, DeviceError> {
        let pools = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: POOL_CHUNK,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: POOL_CHUNK,
            },
        ];
        let info = vk::DescriptorPoolCreateInfo {
            max_sets: POOL_CHUNK,
            pool_size_count: pools.len() as u32,
            p_pool_sizes: pools.as_ptr(),
            ..Default::default()
        };
        // SAFETY: pools lives for the call.
        unsafe { gpu.device().create_descriptor_pool(&info, None) }.map_err(Into::into)
    }

    /// Tear down samplers, layout, and pool. Call while the device lives.
    pub fn destroy(&self, gpu: &Gpu) {
        // SAFETY: all handles are live and used by no surviving set.
        unsafe {
            gpu.device().destroy_sampler(self.clamp_sampler, None);
            gpu.device().destroy_sampler(self.wrap_u_sampler, None);
            gpu.device().destroy_descriptor_set_layout(self.layout, None);
            gpu.device().destroy_descriptor_pool(self.pool, None);
        }
    }
}

/// One uploaded RGBA8 texture with its view and ready-bound descriptor
/// set. Tied to the [`Renderer`](crate::Renderer) that created it:
/// destroy it before that renderer dies.
pub struct Texture {
    image: GpuImage,
    view: vk::ImageView,
    pub(crate) set: vk::DescriptorSet,
    /// Texture width [px].
    pub width: u32,
    /// Texture height [px].
    pub height: u32,
}

impl std::fmt::Debug for Texture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Texture")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

/// Upload `rgba` (`width * height * 4` bytes, top row first) into a
/// device-local sampled texture: host copy into staging, layout
/// transitions and copy on the GPU, then descriptor construction.
///
/// # Errors
///
/// [`DeviceError::Vk`] on any allocation, recording, or submission
/// failure; the slice length must match the dimensions exactly.
pub fn upload(
    gpu: &Gpu,
    env: &Env,
    command_pool: vk::CommandPool,
    rgba: &[u8],
    width: u32,
    height: u32,
    wrap: WrapU,
) -> Result<Texture, DeviceError> {
    assert_eq!(
        rgba.len(),
        usize::try_from(width).unwrap() * usize::try_from(height).unwrap() * 4,
        "rgba buffer must match width * height * 4"
    );
    let device = gpu.device();
    let extent = vk::Extent3D { width, height, depth: 1 };
    let staging = fill_staging(gpu, rgba)?;
    let image = gpu.create_image(
        extent,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
    )?;
    transfer_to_shader_read_only(gpu, command_pool, &staging, &image, extent)?;
    gpu.destroy_buffer(staging);

    // SAFETY: view references the live image with a matching format.
    let view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo {
                image: image.image,
                view_type: vk::ImageViewType::TYPE_2D,
                format: vk::Format::R8G8B8A8_UNORM,
                subresource_range: color_range(),
                ..Default::default()
            },
            None,
        )
    }?;
    let set = bind_set(gpu, env, view, env.sampler(wrap))?;
    Ok(Texture { image, view, set, width, height })
}

/// Host-side copy of `rgba` into a fresh transfer-source staging buffer.
fn fill_staging(gpu: &Gpu, rgba: &[u8]) -> Result<crate::device::GpuBuffer, DeviceError> {
    let device = gpu.device();
    let byte_len = u64::try_from(rgba.len()).unwrap_or(u64::MAX);
    let staging = gpu.create_buffer(
        byte_len,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::HOST_CACHED,
    )?;
    // SAFETY: staging memory is HOST_VISIBLE|HOST_COHERENT, mapped range
    // matches the allocation, and rgba has exactly byte_len bytes.
    unsafe {
        let mapped = device.map_memory(staging.memory, 0, byte_len, vk::MemoryMapFlags::empty())?;
        std::ptr::copy_nonoverlapping(
            rgba.as_ptr().cast(),
            mapped,
            usize::try_from(byte_len).unwrap(),
        );
        device.unmap_memory(staging.memory);
    }
    Ok(staging)
}

/// One-shot GPU command: transition `UNDEFINED` -> `TRANSFER_DST`, copy
/// the staging bytes in, transition `TRANSFER_DST` -> `SHADER_READ_ONLY`,
/// and fenced-submit until the pixels have landed.
fn transfer_to_shader_read_only(
    gpu: &Gpu,
    command_pool: vk::CommandPool,
    staging: &crate::device::GpuBuffer,
    image: &GpuImage,
    extent: vk::Extent3D,
) -> Result<(), DeviceError> {
    let device = gpu.device();
    let cb = unsafe {
        device.allocate_command_buffers(&vk::CommandBufferAllocateInfo {
            command_pool,
            level: vk::CommandBufferLevel::PRIMARY,
            command_buffer_count: 1,
            ..Default::default()
        })
    }?[0];
    let region = vk::BufferImageCopy {
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
        image_extent: extent,
    };
    // SAFETY: all handles live; transitions go UNDEFINED -> TRANSFER_DST
    // -> SHADER_READ_ONLY with matching stages and accesses.
    unsafe {
        device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::default(),
            &[],
            &[],
            &[layout_barrier(
                image.image,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )],
        );
        device.cmd_copy_buffer_to_image(
            cb,
            staging.buffer,
            image.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::default(),
            &[],
            &[],
            &[layout_barrier(
                image.image,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )],
        );
        device.end_command_buffer(cb)?;
    }
    let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
    let submit = vk::SubmitInfo {
        command_buffer_count: 1,
        p_command_buffers: std::ptr::from_ref(&cb),
        ..Default::default()
    };
    // SAFETY: cb is recorded, fence live, queue owned by this device.
    unsafe { device.queue_submit(gpu.queue(), &[submit], fence) }?;
    // SAFETY: fence submitted above and used by nobody else.
    unsafe {
        device.wait_for_fences(
            &[fence],
            true,
            u64::try_from(std::time::Duration::from_secs(30).as_nanos()).unwrap_or(u64::MAX),
        )
    }?;
    // SAFETY: upload finished; fence and command buffer are unused.
    unsafe {
        device.destroy_fence(fence, None);
        device.free_command_buffers(command_pool, &[cb]);
    }
    Ok(())
}

/// A single-image layout barrier over the full color range.
fn layout_barrier(
    image: vk::Image,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier {
        src_access_mask: src_access,
        dst_access_mask: dst_access,
        old_layout,
        new_layout,
        src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        image,
        subresource_range: color_range(),
        ..Default::default()
    }
}

/// Allocate and fill this texture's descriptor set: sampled image at
/// binding 0, `sampler` at binding 1.
fn bind_set(
    gpu: &Gpu,
    env: &Env,
    view: vk::ImageView,
    sampler: vk::Sampler,
) -> Result<vk::DescriptorSet, DeviceError> {
    let device = gpu.device();
    // SAFETY: layout is live; one set from the pool.
    let set = unsafe {
        device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo {
            descriptor_pool: env.pool,
            descriptor_set_count: 1,
            p_set_layouts: std::ptr::from_ref(&env.layout),
            ..Default::default()
        })
    }?[0];
    let image_info = vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view: view,
        image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    };
    let sampler_info = vk::DescriptorImageInfo {
        sampler,
        image_view: vk::ImageView::null(),
        image_layout: vk::ImageLayout::UNDEFINED,
    };
    let writes = [
        vk::WriteDescriptorSet {
            dst_set: set,
            dst_binding: 0,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::SAMPLED_IMAGE,
            p_image_info: std::ptr::from_ref(&image_info),
            ..Default::default()
        },
        vk::WriteDescriptorSet {
            dst_set: set,
            dst_binding: 1,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::SAMPLER,
            p_image_info: std::ptr::from_ref(&sampler_info),
            ..Default::default()
        },
    ];
    // SAFETY: set, image view, and sampler are live; image info structs
    // live for the call.
    unsafe { device.update_descriptor_sets(&writes, &[]) };
    Ok(set)
}

/// Release a texture's set, view, and image. Call while the device lives.
pub fn destroy(gpu: &Gpu, env: &Env, texture: Texture) {
    let device = gpu.device();
    // SAFETY: teardown order set -> view -> image; each handle is alive
    // and used by nothing after this call. A failed free only happens on
    // device loss, where the whole renderer is going away anyway.
    unsafe {
        let _ = device.free_descriptor_sets(env.pool, &[texture.set]);
        device.destroy_image_view(texture.view, None);
    }
    gpu.destroy_image(texture.image);
}

/// The full color subresource range both view and barriers need.
const fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}
