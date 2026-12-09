//! Graphics pipelines. Each pipeline owns its layout and compiled pipeline
//! object; shader modules die right after creation (the driver copies the
//! SPIR-V into the pipeline), so nothing dangles.

use ash::vk;
use thiserror::Error;

use crate::device::{DeviceError, Gpu};
use crate::shaders::{self, TRIANGLE_FRAG, TRIANGLE_VERT};

/// Errors from pipeline construction.
#[derive(Debug, Error)]
pub enum PipelineError {
    /// Device-level allocation failure.
    #[error(transparent)]
    Device(#[from] DeviceError),

    /// The driver rejected one of the pipeline stages or states.
    #[error("graphics pipeline creation failed: {0:?}")]
    Create(vk::Result),
}

impl From<vk::Result> for PipelineError {
    fn from(value: vk::Result) -> Self {
        Self::Device(value.into())
    }
}

/// A fullscreen plumbing triangle: three vertices from `gl_VertexIndex`,
/// one push-constant color, dynamic viewport and scissor so one pipeline
/// serves every frame size.
pub struct Triangle {
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

/// The fragment stage's push constants: one RGBA color.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PushConstants {
    color: [f32; 4],
}

/// Create the triangle's pipeline layout: one push-constant range, no
/// descriptor sets.
fn create_layout(device: &ash::Device) -> Result<vk::PipelineLayout, PipelineError> {
    let push_range = vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::FRAGMENT,
        offset: 0,
        size: std::mem::size_of::<PushConstants>() as u32,
    };
    let layout_info = vk::PipelineLayoutCreateInfo {
        push_constant_range_count: 1,
        p_push_constant_ranges: std::ptr::from_ref(&push_range),
        ..Default::default()
    };
    // SAFETY: push_range is live for the call.
    Ok(unsafe { device.create_pipeline_layout(&layout_info, None) }?)
}

impl Triangle {
    /// Compile the triangle pipeline against `render_pass`.
    ///
    /// # Errors
    ///
    /// [`PipelineError::Device`] on module/layout creation failure,
    /// [`PipelineError::Create`] if the driver rejects the pipeline.
    pub fn new(gpu: &Gpu, render_pass: vk::RenderPass) -> Result<Self, PipelineError> {
        let device = gpu.device();
        let vertex_module = shaders::create_module(gpu, &TRIANGLE_VERT)?;
        let fragment_module = shaders::create_module(gpu, &TRIANGLE_FRAG)?;

        let stages = [
            vk::PipelineShaderStageCreateInfo {
                stage: vk::ShaderStageFlags::VERTEX,
                module: vertex_module,
                p_name: c"main".as_ptr(),
                ..Default::default()
            },
            vk::PipelineShaderStageCreateInfo {
                stage: vk::ShaderStageFlags::FRAGMENT,
                module: fragment_module,
                p_name: c"main".as_ptr(),
                ..Default::default()
            },
        ];
        let layout = create_layout(device)?;

        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo {
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            ..Default::default()
        };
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
            depth_test_enable: vk::TRUE,
            depth_write_enable: vk::TRUE,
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
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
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
            p_rasterization_state: std::ptr::from_ref(&rasterizer),
            p_multisample_state: std::ptr::from_ref(&multisampling),
            p_depth_stencil_state: std::ptr::from_ref(&depth_stencil),
            p_color_blend_state: std::ptr::from_ref(&color_blend),
            p_dynamic_state: std::ptr::from_ref(&dynamic_state),
            // Never leave this default-null: a shader touching any
            // descriptor makes drivers dereference the layout, and a null
            // one segfaults them (observed on both NVIDIA and lavapipe,
            // with no validation to warn first). Shaders using only push
            // constants sail past it, which is how this hid.
            layout,
            render_pass,
            subpass: 0,
            ..Default::default()
        };
        // SAFETY: every referenced struct (including the blend attachment
        // temporary) lives until the call returns; the render pass is live.
        let created = unsafe {
            device.create_graphics_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
        };

        // Shader modules may die as soon as the pipeline exists.
        // SAFETY: the pipeline creation above copied the SPIR-V.
        unsafe {
            device.destroy_shader_module(vertex_module, None);
            device.destroy_shader_module(fragment_module, None);
        }

        match created {
            Ok(pipelines) => {
                let pipeline = pipelines
                    .first()
                    .copied()
                    .ok_or(PipelineError::Create(vk::Result::ERROR_UNKNOWN))?;
                Ok(Self { layout, pipeline })
            }
            Err((_, err)) => Err(PipelineError::Create(err)),
        }
    }

    /// Bind and draw the triangle over a `width`-by-`height` viewport.
    pub(crate) fn record(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        width: u32,
        height: u32,
        color: [f32; 4],
    ) {
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        };
        let constants = PushConstants { color };
        // SAFETY: pipeline and layout are live and were recorded against
        // the render pass this command buffer is inside of.
        unsafe {
            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline,
            );
            device.cmd_set_viewport_with_count(command_buffer, &[viewport]);
            device.cmd_set_scissor_with_count(command_buffer, &[scissor]);
            device.cmd_push_constants(
                command_buffer,
                self.layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&constants),
            );
            device.cmd_draw(command_buffer, 3, 1, 0, 0);
        }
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
    /// [`PipelineError::Device`] on module/layout creation failure,
    /// [`PipelineError::Create`] if the driver rejects the pipeline.
    pub fn new(
        gpu: &Gpu,
        render_pass: vk::RenderPass,
        texture_layout: vk::DescriptorSetLayout,
    ) -> Result<Self, PipelineError> {
        let device = gpu.device();
        let vertex_module = shaders::create_module(gpu, &shaders::QUAD_VERT)?;
        let fragment_module = shaders::create_module(gpu, &shaders::QUAD_FRAG)?;

        let stages = [
            vk::PipelineShaderStageCreateInfo {
                stage: vk::ShaderStageFlags::VERTEX,
                module: vertex_module,
                p_name: c"main".as_ptr(),
                ..Default::default()
            },
            vk::PipelineShaderStageCreateInfo {
                stage: vk::ShaderStageFlags::FRAGMENT,
                module: fragment_module,
                p_name: c"main".as_ptr(),
                ..Default::default()
            },
        ];
        let layout_info = vk::PipelineLayoutCreateInfo {
            set_layout_count: 1,
            p_set_layouts: std::ptr::from_ref(&texture_layout),
            ..Default::default()
        };
        // SAFETY: texture_layout is a live handle for the call.
        let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }?;

        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo {
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            ..Default::default()
        };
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
        // The quad writes neither depth nor blends; it covers everything.
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo {
            depth_test_enable: vk::FALSE,
            depth_write_enable: vk::FALSE,
            depth_compare_op: vk::CompareOp::ALWAYS,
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
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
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
        // SAFETY: every referenced struct lives until the call returns;
        // the render pass is live.
        let created = unsafe {
            device.create_graphics_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
        };
        // SAFETY: pipeline creation copied the SPIR-V.
        unsafe {
            device.destroy_shader_module(vertex_module, None);
            device.destroy_shader_module(fragment_module, None);
        }
        match created {
            Ok(pipelines) => {
                let pipeline = pipelines
                    .first()
                    .copied()
                    .ok_or(PipelineError::Create(vk::Result::ERROR_UNKNOWN))?;
                Ok(Self { layout, pipeline })
            }
            Err((_, err)) => Err(PipelineError::Create(err)),
        }
    }

    /// Bind and draw, sampling the texture bound in `set`.
    pub(crate) fn record(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        width: u32,
        height: u32,
        set: vk::DescriptorSet,
    ) {
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        };
        // SAFETY: pipeline, layout, and descriptor set are live and match
        // this render pass.
        unsafe {
            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline,
            );
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[set],
                &[],
            );
            device.cmd_set_viewport_with_count(command_buffer, &[viewport]);
            device.cmd_set_scissor_with_count(command_buffer, &[scissor]);
            device.cmd_draw(command_buffer, 3, 1, 0, 0);
        }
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
