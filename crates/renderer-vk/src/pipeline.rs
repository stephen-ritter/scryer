//! Graphics pipelines. Each pipeline owns its layout and compiled
//! pipeline object; shader modules die right after creation (the driver
//! copies the SPIR-V into the pipeline), so nothing dangles.
//!
//! Every pipeline here takes exactly one descriptor set at set 0
//! (uniforms for the [`Triangle`], the sampled image + sampler for the
//! [`TexturedQuad`]). `GraphicsPipelineCreateInfo.layout` must always be
//! a real layout — see the warning inside [`build_pipeline`].

use ash::vk;
use thiserror::Error;

use crate::device::{DeviceError, Gpu};
use crate::shaders;

/// Errors from pipeline construction.
#[derive(Debug, Error)]
pub enum PipelineError {
    /// Device-level allocation failure.
    #[error(transparent)]
    Device(#[from] DeviceError),

    /// Shader compilation or module creation failed.
    #[error(transparent)]
    Shader(#[from] shaders::ShaderError),

    /// The driver rejected one of the pipeline stages or states.
    #[error("graphics pipeline creation failed: {0:?}")]
    Create(vk::Result),
}

impl From<vk::Result> for PipelineError {
    fn from(value: vk::Result) -> Self {
        Self::Device(value.into())
    }
}

/// A single shader stage referencing `module`'s entry point `name`.
pub fn stage(
    stage: vk::ShaderStageFlags,
    module: vk::ShaderModule,
    name: &std::ffi::CStr,
) -> vk::PipelineShaderStageCreateInfo<'_> {
    vk::PipelineShaderStageCreateInfo { stage, module, p_name: name.as_ptr(), ..Default::default() }
}

/// A pipeline layout binding `set_layouts` at sets `0..`.
pub fn create_layout(
    device: &ash::Device,
    set_layouts: &[vk::DescriptorSetLayout],
) -> Result<vk::PipelineLayout, PipelineError> {
    let info = vk::PipelineLayoutCreateInfo {
        set_layout_count: set_layouts.len() as u32,
        p_set_layouts: set_layouts.as_ptr(),
        ..Default::default()
    };
    // SAFETY: every element of set_layouts is a live handle for the call.
    Ok(unsafe { device.create_pipeline_layout(&info, None) }?)
}

/// A mesh's vertex input: one binding plus its attributes, as plain
/// value data the builder borrows for the duration of the call.
#[derive(Clone, Copy)]
pub struct VertexLayout {
    binding: vk::VertexInputBindingDescription,
    attributes: [vk::VertexInputAttributeDescription; 3],
}

impl VertexLayout {
    /// The mesh pipelines' shared layout: `vec4` position, normal, and
    /// uv at locations 0/1/2, stride 48 — matching
    /// `mesh::FLOATS_PER_VERTEX`.
    #[must_use]
    pub const fn interleaved_pos_normal_uv() -> Self {
        const fn attr(location: u32, offset: u32) -> vk::VertexInputAttributeDescription {
            vk::VertexInputAttributeDescription {
                location,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset,
            }
        }
        Self {
            binding: vk::VertexInputBindingDescription {
                binding: 0,
                stride: 48,
                input_rate: vk::VertexInputRate::VERTEX,
            },
            attributes: [attr(0, 0), attr(1, 16), attr(2, 32)],
        }
    }
}

/// Assemble a graphics pipeline: triangle list, no culling, dynamic
/// viewport/scissor, opaque blend. All fixed-function state is created
/// here and referenced for the duration of the call.
///
/// `GraphicsPipelineCreateInfo.layout` is explicitly set because the
/// ash default is NULL, and a null layout segfaults drivers the moment a
/// shader touches a descriptor (observed on both NVIDIA 580.196.07 and
/// lavapipe, no validation to warn first).
pub fn build_pipeline(
    device: &ash::Device,
    stages: &[vk::PipelineShaderStageCreateInfo],
    layout: vk::PipelineLayout,
    render_pass: vk::RenderPass,
    depth_test: bool,
    vertex: Option<&VertexLayout>,
) -> Result<vk::Pipeline, PipelineError> {
    let vertex_input =
        vertex.map_or_else(vk::PipelineVertexInputStateCreateInfo::default, |layout| {
            vk::PipelineVertexInputStateCreateInfo {
                vertex_binding_description_count: 1,
                p_vertex_binding_descriptions: std::ptr::from_ref(&layout.binding),
                vertex_attribute_description_count: layout.attributes.len() as u32,
                p_vertex_attribute_descriptions: layout.attributes.as_ptr(),
                ..Default::default()
            }
        });
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo {
        topology: vk::PrimitiveTopology::TRIANGLE_LIST,
        ..Default::default()
    };
    // The viewport and scissor are set per draw, so nothing here carries a
    // rectangle. The struct is still required, and with the count-carrying
    // dynamic states its own counts must be zero: the count comes with each
    // command instead.
    let viewports = vk::PipelineViewportStateCreateInfo::default();
    let rasterizer = vk::PipelineRasterizationStateCreateInfo {
        depth_clamp_enable: vk::FALSE,
        rasterizer_discard_enable: vk::FALSE,
        polygon_mode: vk::PolygonMode::FILL,
        cull_mode: vk::CullModeFlags::NONE,
        front_face: vk::FrontFace::COUNTER_CLOCKWISE,
        line_width: 1.0,
        ..Default::default()
    };
    let multisampling = vk::PipelineMultisampleStateCreateInfo {
        rasterization_samples: vk::SampleCountFlags::TYPE_1,
        ..Default::default()
    };
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo {
        depth_test_enable: u32::from(depth_test),
        depth_write_enable: u32::from(depth_test),
        depth_compare_op: vk::CompareOp::LESS_OR_EQUAL,
        ..Default::default()
    };
    let blend_attachment = vk::PipelineColorBlendAttachmentState {
        blend_enable: vk::FALSE,
        color_write_mask: vk::ColorComponentFlags::R
            | vk::ColorComponentFlags::G
            | vk::ColorComponentFlags::B
            | vk::ColorComponentFlags::A,
        ..Default::default()
    };
    let color_blend = vk::PipelineColorBlendStateCreateInfo {
        logic_op_enable: vk::FALSE,
        logic_op: vk::LogicOp::COPY,
        attachment_count: 1,
        p_attachments: std::ptr::from_ref(&blend_attachment),
        ..Default::default()
    };
    // The count-carrying forms, because those are the commands this crate
    // records: a pipeline may not be given plain `VIEWPORT` and then have
    // `vkCmdSetViewportWithCount` called against it.
    let dynamic_states =
        [vk::DynamicState::VIEWPORT_WITH_COUNT, vk::DynamicState::SCISSOR_WITH_COUNT];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo {
        dynamic_state_count: dynamic_states.len() as u32,
        p_dynamic_states: dynamic_states.as_ptr(),
        ..Default::default()
    };
    let pipe_info = vk::GraphicsPipelineCreateInfo {
        stage_count: stages.len() as u32,
        p_stages: stages.as_ptr(),
        p_vertex_input_state: std::ptr::from_ref(&vertex_input),
        p_input_assembly_state: std::ptr::from_ref(&input_assembly),
        p_viewport_state: std::ptr::from_ref(&viewports),
        p_rasterization_state: std::ptr::from_ref(&rasterizer),
        p_multisample_state: std::ptr::from_ref(&multisampling),
        p_depth_stencil_state: std::ptr::from_ref(&depth_stencil),
        p_color_blend_state: std::ptr::from_ref(&color_blend),
        p_dynamic_state: std::ptr::from_ref(&dynamic_state),
        layout,
        render_pass,
        subpass: 0,
        ..Default::default()
    };
    // SAFETY: every referenced struct lives until the call returns; the
    // render pass and layout are live.
    match unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &[pipe_info], None) }
    {
        Ok(pipelines) => {
            pipelines.first().copied().ok_or(PipelineError::Create(vk::Result::ERROR_UNKNOWN))
        }
        Err((_, err)) => Err(PipelineError::Create(err)),
    }
}

/// A viewport and matching scissor covering `width`-by-`height`.
pub const fn view_scissor(width: u32, height: u32) -> (vk::Viewport, vk::Rect2D) {
    (
        vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        },
        vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width, height } },
    )
}

/// Bind a three-vertex, no-vertex-buffer pipeline (`vertex_index`
/// shaders) plus its descriptor sets, and draw.
pub fn record_tri(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    sets: &[vk::DescriptorSet],
    width: u32,
    height: u32,
) {
    let (viewport, scissor) = view_scissor(width, height);
    // SAFETY: pipeline, layout, and sets are live and match the render
    // pass this command buffer is inside of.
    unsafe {
        device.cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, pipeline);
        device.cmd_bind_descriptor_sets(
            command_buffer,
            vk::PipelineBindPoint::GRAPHICS,
            layout,
            0,
            sets,
            &[],
        );
        device.cmd_set_viewport_with_count(command_buffer, &[viewport]);
        device.cmd_set_scissor_with_count(command_buffer, &[scissor]);
        device.cmd_draw(command_buffer, 3, 1, 0, 0);
    }
}

/// The plumbing triangle: three vertices from `vertex_index`, one
/// uniform-buffer color. Proves shaders, fixed-function state, uniform
/// descriptors, and draw submission end to end.
pub struct Triangle {
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Triangle {
    /// Compile against `render_pass`, binding the uniform set layout.
    ///
    /// # Errors
    ///
    /// [`PipelineError::Shader`] if the WGSL fails,
    /// [`PipelineError::Device`] or [`PipelineError::Create`] if the
    /// driver rejects the pipeline.
    pub fn new(
        gpu: &Gpu,
        render_pass: vk::RenderPass,
        uniform_layout: vk::DescriptorSetLayout,
    ) -> Result<Self, PipelineError> {
        let device = gpu.device();
        let spv = shaders::compile("triangle", shaders::TRIANGLE)?;
        let module = shaders::create_module(gpu.device(), &spv)?;
        let stages = [
            stage(vk::ShaderStageFlags::VERTEX, module, c"vs_main"),
            stage(vk::ShaderStageFlags::FRAGMENT, module, c"fs_main"),
        ];
        let layout = create_layout(device, &[uniform_layout])?;
        let pipeline = build_pipeline(device, &stages, layout, render_pass, true, None);
        // SAFETY: pipeline creation (success or failure) consumed the
        // module reference.
        unsafe { device.destroy_shader_module(module, None) };
        Ok(Self { layout, pipeline: pipeline? })
    }

    /// Bind and draw with the color uniform set.
    pub(crate) fn record(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        set: vk::DescriptorSet,
        width: u32,
        height: u32,
    ) {
        record_tri(device, command_buffer, self.pipeline, self.layout, &[set], width, height);
    }

    /// Destroy the pipeline and its layout. The owning `Renderer` must
    /// call this while the device is alive (its `Drop` does).
    pub(crate) fn destroy(&self, gpu: &Gpu) {
        // SAFETY: pipeline and layout are live; nothing uses them after
        // this call (called once, from Renderer::drop, device still alive).
        unsafe {
            gpu.device().destroy_pipeline(self.pipeline, None);
            gpu.device().destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// A fullscreen textured triangle sampling one bound RGBA8 texture. The
/// texture pipeline's plumbing proof: descriptors, layout binding, and
/// sampled color roundtrip through the exact same render pass.
pub struct TexturedQuad {
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl TexturedQuad {
    /// Compile against `render_pass`, with the texture descriptor set
    /// layout at set 0.
    ///
    /// # Errors
    ///
    /// [`PipelineError::Shader`] if the WGSL fails,
    /// [`PipelineError::Device`] or [`PipelineError::Create`] if the
    /// driver rejects the pipeline.
    pub fn new(
        gpu: &Gpu,
        render_pass: vk::RenderPass,
        texture_layout: vk::DescriptorSetLayout,
    ) -> Result<Self, PipelineError> {
        let device = gpu.device();
        let spv = shaders::compile("quad", shaders::QUAD)?;
        let module = shaders::create_module(gpu.device(), &spv)?;
        let stages = [
            stage(vk::ShaderStageFlags::VERTEX, module, c"vs_main"),
            stage(vk::ShaderStageFlags::FRAGMENT, module, c"fs_main"),
        ];
        let layout = create_layout(device, &[texture_layout])?;
        let pipeline = build_pipeline(device, &stages, layout, render_pass, false, None);
        // SAFETY: pipeline creation (success or failure) consumed the
        // module reference.
        unsafe { device.destroy_shader_module(module, None) };
        Ok(Self { layout, pipeline: pipeline? })
    }

    /// Bind and draw, sampling the texture bound in `set`.
    pub(crate) fn record(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        set: vk::DescriptorSet,
        width: u32,
        height: u32,
    ) {
        record_tri(device, command_buffer, self.pipeline, self.layout, &[set], width, height);
    }

    /// Destroy the pipeline and its layout while the device lives.
    pub(crate) fn destroy(&self, gpu: &Gpu) {
        // SAFETY: live handles, called once from Renderer::drop.
        unsafe {
            gpu.device().destroy_pipeline(self.pipeline, None);
            gpu.device().destroy_pipeline_layout(self.layout, None);
        }
    }
}
