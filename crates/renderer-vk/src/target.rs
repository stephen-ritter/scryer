//! The offscreen render target: one shared render pass, and a color +
//! depth pair sized per request, reused when consecutive requests agree on
//! size.
//!
//! The color attachment ends its life in `TRANSFER_SRC_OPTIMAL` so
//! readback is a bare `vkCmdCopyImageToBuffer` with no extra barriers.

use ash::vk;

use crate::device::{DeviceError, Gpu, GpuImage};

/// The workspace-wide render pass: a single subpass with one RGBA8 color
/// attachment and one `D32_SFLOAT` depth attachment.
pub struct Pass {
    pub(crate) render_pass: vk::RenderPass,
}

impl std::fmt::Debug for Pass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pass").finish_non_exhaustive()
    }
}

impl Pass {
    /// Create the render pass. Layout transitions into and out of the
    /// subpass are the render pass's job; users never barrier attachments
    /// by hand.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Vk`] if the driver rejects the pass definition.
    pub fn new(gpu: &Gpu) -> Result<Self, DeviceError> {
        let device = gpu.device();
        let attachments = [
            vk::AttachmentDescription {
                format: vk::Format::R8G8B8A8_UNORM,
                samples: vk::SampleCountFlags::TYPE_1,
                load_op: vk::AttachmentLoadOp::CLEAR,
                store_op: vk::AttachmentStoreOp::STORE,
                stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
                stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
                initial_layout: vk::ImageLayout::UNDEFINED,
                final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                ..Default::default()
            },
            vk::AttachmentDescription {
                format: vk::Format::D32_SFLOAT,
                samples: vk::SampleCountFlags::TYPE_1,
                load_op: vk::AttachmentLoadOp::CLEAR,
                store_op: vk::AttachmentStoreOp::DONT_CARE,
                stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
                stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
                initial_layout: vk::ImageLayout::UNDEFINED,
                final_layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                ..Default::default()
            },
        ];
        let color_ref = vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        };
        let depth_ref = vk::AttachmentReference {
            attachment: 1,
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        };
        let subpass = vk::SubpassDescription {
            pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
            color_attachment_count: 1,
            p_color_attachments: std::ptr::from_ref(&color_ref),
            p_depth_stencil_attachment: std::ptr::from_ref(&depth_ref),
            ..Default::default()
        };
        let dependencies = [
            // Outside work must finish before the pass writes color.
            vk::SubpassDependency {
                src_subpass: vk::SUBPASS_EXTERNAL,
                dst_subpass: 0,
                src_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                dst_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                src_access_mask: vk::AccessFlags::empty(),
                dst_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                ..Default::default()
            },
            // The readback copy reads the resolved color attachment.
            vk::SubpassDependency {
                src_subpass: 0,
                dst_subpass: vk::SUBPASS_EXTERNAL,
                src_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                dst_stage_mask: vk::PipelineStageFlags::TRANSFER,
                src_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                ..Default::default()
            },
        ];
        let info = vk::RenderPassCreateInfo {
            attachment_count: attachments.len() as u32,
            p_attachments: attachments.as_ptr(),
            subpass_count: 1,
            p_subpasses: std::ptr::from_ref(&subpass),
            dependency_count: dependencies.len() as u32,
            p_dependencies: dependencies.as_ptr(),
            ..Default::default()
        };
        // SAFETY: all referenced structs are alive for the call.
        let render_pass = unsafe { device.create_render_pass(&info, None) }?;
        Ok(Self { render_pass })
    }
}

/// An RGBA8 color image, its `D32_SFLOAT` depth image, and the framebuffer
/// binding them into the shared pass, at one fixed size.
pub struct Target {
    pub(crate) color: GpuImage,
    pub(crate) color_view: vk::ImageView,
    pub(crate) depth: GpuImage,
    pub(crate) depth_view: vk::ImageView,
    pub(crate) framebuffer: vk::Framebuffer,
    /// Width of both attachments [px].
    pub width: u32,
    /// Height of both attachments [px].
    pub height: u32,
}

impl std::fmt::Debug for Target {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Target")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

impl Target {
    /// Allocate color + depth and create the framebuffer.
    ///
    /// # Errors
    ///
    /// [`DeviceError::NoMemoryType`] if no memory backs the images,
    /// [`DeviceError::Vk`] for any other driver failure.
    pub fn new(
        gpu: &Gpu,
        pass: &vk::RenderPass,
        width: u32,
        height: u32,
    ) -> Result<Self, DeviceError> {
        let device = gpu.device();
        let extent = vk::Extent3D { width, height, depth: 1 };
        let color = gpu.create_image(
            extent,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        )?;
        let depth = gpu.create_image(
            extent,
            vk::Format::D32_SFLOAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        )?;
        // SAFETY: each view references its live image; aspect masks match
        // the formats.
        let (color_view, depth_view) = unsafe {
            let color_view = device.create_image_view(
                &vk::ImageViewCreateInfo {
                    image: color.image,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: vk::Format::R8G8B8A8_UNORM,
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    ..Default::default()
                },
                None,
            )?;
            let depth_view = device.create_image_view(
                &vk::ImageViewCreateInfo {
                    image: depth.image,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: vk::Format::D32_SFLOAT,
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    ..Default::default()
                },
                None,
            )?;
            (color_view, depth_view)
        };
        let views = [color_view, depth_view];
        let fb_info = vk::FramebufferCreateInfo {
            render_pass: *pass,
            attachment_count: views.len() as u32,
            p_attachments: views.as_ptr(),
            width,
            height,
            layers: 1,
            ..Default::default()
        };
        // SAFETY: views are live and match the render pass attachment list.
        let framebuffer = unsafe { device.create_framebuffer(&fb_info, None) }?;
        Ok(Self { color, color_view, depth, depth_view, framebuffer, width, height })
    }
}

/// Tear down a target's views and framebuffer, then its images.
///
/// Call before dropping [`Gpu`]; a small helper instead of a `Drop` impl so
/// the required ordering (framebuffer → views → images → device) is
/// explicit at the call site.
pub fn destroy_target(gpu: &Gpu, target: Target) {
    let device = gpu.device();
    // SAFETY: teardown order framebuffer → views → images → (later) device;
    // taking the target by value guarantees each handle dies exactly once.
    unsafe {
        device.destroy_framebuffer(target.framebuffer, None);
        device.destroy_image_view(target.color_view, None);
        device.destroy_image_view(target.depth_view, None);
    }
    gpu.destroy_image(target.color);
    gpu.destroy_image(target.depth);
}
