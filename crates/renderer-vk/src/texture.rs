//! Device-local RGBA8 textures, the shared samplers, and one descriptor set per texture.

use ash::vk;

use crate::descriptors::{PoolChain, PooledSet};
use crate::device::{DeviceError, Gpu, GpuImage};
use crate::unwind::Unwind;

/// Texture descriptor sets per pool.
pub const POOL_CHUNK: u32 = 128;

/// Horizontal wrap mode; equirectangular maps repeat across the `u` seam.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WrapU {
    /// `CLAMP_TO_EDGE` in every direction.
    Clamp,
    /// `REPEAT` in `u`, `CLAMP_TO_EDGE` in `v` and `w`.
    Repeat,
}

/// Samplers, descriptor set layout and pools shared by every texture.
pub struct Env {
    clamp_sampler: vk::Sampler,
    wrap_u_sampler: vk::Sampler,
    pub(crate) layout: vk::DescriptorSetLayout,
    pub(crate) pools: PoolChain,
}

impl Env {
    /// Create the shared samplers, layout, and the first descriptor pool.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Vk`] if any object fails to create.
    pub fn new(gpu: &Gpu) -> Result<Self, DeviceError> {
        let device = gpu.device();
        let mut undo = Unwind::new();
        let clamp_sampler = Self::create_sampler(gpu, vk::SamplerAddressMode::CLAMP_TO_EDGE)?;
        // SAFETY (all undo steps here): the object was just created and nothing uses it.
        undo.push(move || unsafe { device.destroy_sampler(clamp_sampler, None) });
        let wrap_u_sampler = Self::create_sampler(gpu, vk::SamplerAddressMode::REPEAT)?;
        undo.push(move || unsafe { device.destroy_sampler(wrap_u_sampler, None) });

        // naga keeps WebGPU's separate texture and sampler bindings.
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
        undo.push(move || unsafe { device.destroy_descriptor_set_layout(layout, None) });

        let pools = PoolChain::new(
            gpu,
            &[vk::DescriptorType::SAMPLED_IMAGE, vk::DescriptorType::SAMPLER],
            POOL_CHUNK,
        )?;
        undo.disarm();
        Ok(Self { clamp_sampler, wrap_u_sampler, layout, pools })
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

    /// Tear down samplers, layout, and pools. Call while the device lives.
    pub fn destroy(&self, gpu: &Gpu) {
        self.pools.destroy(gpu);
        // SAFETY: all handles are live and used by no surviving set.
        unsafe {
            gpu.device().destroy_sampler(self.clamp_sampler, None);
            gpu.device().destroy_sampler(self.wrap_u_sampler, None);
            gpu.device().destroy_descriptor_set_layout(self.layout, None);
        }
    }
}

/// An uploaded RGBA8 texture with its view and descriptor set; destroy it before its renderer.
pub struct Texture {
    image: GpuImage,
    view: vk::ImageView,
    descriptor: PooledSet,
    /// Texture width \[px\].
    pub width: u32,
    /// Texture height \[px\].
    pub height: u32,
}

impl Texture {
    /// The descriptor set binding this texture and its sampler.
    pub(crate) const fn set(&self) -> vk::DescriptorSet {
        self.descriptor.set
    }
}

impl std::fmt::Debug for Texture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Texture")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

/// Upload `rgba` (`width * height * 4` bytes, top row first) as a sampled texture.
///
/// # Errors
///
/// [`DeviceError::Vk`] on any allocation, recording, or submission failure.
pub fn upload(
    gpu: &Gpu,
    env: &mut Env,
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
    let extent = vk::Extent3D { width, height, depth: 1 };
    let image = gpu.create_image(
        extent,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
    )?;
    match fill_and_bind(gpu, env, command_pool, rgba, &image, extent, wrap) {
        Ok((view, descriptor)) => Ok(Texture { image, view, descriptor, width, height }),
        Err(err) => {
            gpu.destroy_image(image);
            Err(err)
        }
    }
}

/// Fill `image` from `rgba`, then create its view and descriptor set; frees both on error.
fn fill_and_bind(
    gpu: &Gpu,
    env: &mut Env,
    command_pool: vk::CommandPool,
    rgba: &[u8],
    image: &GpuImage,
    extent: vk::Extent3D,
    wrap: WrapU,
) -> Result<(vk::ImageView, PooledSet), DeviceError> {
    let device = gpu.device();
    let staging = crate::transfer::fill_staging(gpu, rgba)?;
    let copied = transfer_to_shader_read_only(gpu, command_pool, &staging, image, extent);
    gpu.destroy_buffer(staging);
    copied?;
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
    let sampler = env.sampler(wrap);
    match bind_set(gpu, env, view, sampler) {
        Ok(descriptor) => Ok((view, descriptor)),
        Err(err) => {
            // SAFETY: the view was just created and nothing uses it.
            unsafe { device.destroy_image_view(view, None) };
            Err(err)
        }
    }
}

/// Copy staging bytes into `image` and leave it `SHADER_READ_ONLY`, waiting on a fence.
fn transfer_to_shader_read_only(
    gpu: &Gpu,
    command_pool: vk::CommandPool,
    staging: &crate::device::GpuBuffer,
    image: &GpuImage,
    extent: vk::Extent3D,
) -> Result<(), DeviceError> {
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
    crate::transfer::submit_once(
        gpu,
        command_pool,
        crate::transfer::UPLOAD_TIMEOUT,
        |device, cb| {
            // SAFETY: all handles are live; barrier stages and accesses match each transition.
            unsafe {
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
            }
        },
    )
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

/// Allocate the texture's descriptor set: image at binding 0, `sampler` at 1.
fn bind_set(
    gpu: &Gpu,
    env: &mut Env,
    view: vk::ImageView,
    sampler: vk::Sampler,
) -> Result<PooledSet, DeviceError> {
    let device = gpu.device();
    let descriptor = env.pools.allocate(gpu, env.layout)?;
    let set = descriptor.set;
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
    // SAFETY: set, view and sampler are live; the info structs outlive the call.
    unsafe { device.update_descriptor_sets(&writes, &[]) };
    Ok(descriptor)
}

/// Release a texture's set, view, and image. Call while the device lives.
pub fn destroy(gpu: &Gpu, env: &Env, texture: Texture) {
    env.pools.free(gpu, texture.descriptor);
    // SAFETY: the view is live and unused after this call.
    unsafe { gpu.device().destroy_image_view(texture.view, None) };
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
