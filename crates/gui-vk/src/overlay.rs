//! The interface layer: egui's triangles, drawn over a rendered frame.
//!
//! egui is a triangle generator. Each frame it hands over the textures it
//! allocated and a list of clipped, textured, coloured triangles in screen
//! points; a painter's whole job is to blend those onto whatever is underneath.
//! This module is that painter and nothing else — one pipeline
//! (`shaders/overlay.wgsl`), the textures egui asked for, and the frame's size.
//! It does not know what the frame shows and it never reads a pixel.
//!
//! Three rules carry the layer, and each is where an interface that "mostly
//! works" is won or lost:
//!
//! - **Premultiply last.** egui's vertex colours are straight alpha and it asks
//!   to blend with `(ONE, ONE_MINUS_SRC_ALPHA)`, so the shader multiplies
//!   texture by colour and only then folds alpha into the result. Getting that
//!   order wrong makes windows too dark or too bright, on text first.
//! - **One space.** egui's positions and its clip rectangles are both top-left
//!   origin, in points. The vertex shader maps points to clip space itself and
//!   the viewport is left unflipped, so a scissor rectangle cuts the geometry
//!   it was drawn against instead of its mirror image.
//! - **Write while idle.** Vertices, indices, uniforms and textures reach the
//!   device by memory copy into host-visible buffers, which is sound only while
//!   the GPU cannot be reading them. [`Overlay::draw`] therefore states that
//!   the device must be idle; [`Window`][crate::Window] idles it once per frame
//!   and every other writer goes through [`exec::run`][crate::exec::run].

use std::collections::HashMap;

use ash::vk;
use egui::epaint::{ClippedPrimitive, ImageData, ImageDelta, Primitive, TextureId};
use egui::TexturesDelta;

use renderer_vk::shaders;
use renderer_vk::{GpuBuffer, GpuImage, Handles};

use crate::error::GuiError;
use crate::exec;

/// The interface shader, compiled by naga at startup like every other shader
/// here.
const OVERLAY: &str = include_str!("../shaders/overlay.wgsl");

/// Size of `egui::epaint::Vertex` in bytes: position, texture coordinate, and a
/// `u8x4` colour, `repr(C)`.
const VERTEX_BYTES: u64 = 20;

/// Descriptor sets one frame starts with room for; the pool is rebuilt larger
/// when egui tessellates more textures than that.
const FIRST_SETS: u32 = 16;

/// Bytes one host buffer starts with, for the same reason.
const FIRST_BUFFER: u64 = 64 * 1024;

/// Bytes in the screen-size uniform.
const SCREEN_BYTES: u64 = 8;

/// A texture egui allocated, kept on the CPU as well as on the device so a
/// partial update can be merged into the whole and re-uploaded.
struct Slot {
    /// RGBA8 texels, row-major, `width * height * 4` bytes.
    rgba: Vec<u8>,
    width: usize,
    height: usize,
    image: GpuImage,
    view: vk::ImageView,
}

/// egui's triangles on a `VkCommandBuffer`.
///
/// The overlay owns the render pass it draws in, because the pass is part of
/// what an interface is: one color attachment, loaded rather than cleared (the
/// frame underneath is the point), ending present-ready. The window builds its
/// framebuffers from [`Overlay::render_pass`].
pub struct Overlay {
    render_pass: vk::RenderPass,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    sampler: vk::Sampler,
    pool: vk::DescriptorPool,
    /// Sets the current `pool` can hand out.
    capacity: u32,
    /// Private pool for texture uploads.
    command_pool: vk::CommandPool,
    /// The screen size in points, written before each frame is recorded.
    screen: GpuBuffer,
    screen_ptr: *mut core::ffi::c_void,
    vertices: GpuBuffer,
    vertices_ptr: *mut core::ffi::c_void,
    vertex_capacity: u64,
    indices: GpuBuffer,
    indices_ptr: *mut core::ffi::c_void,
    index_capacity: u64,
    slots: HashMap<TextureId, Slot>,
    /// Descriptor sets made this frame, one per texture used.
    sets: HashMap<TextureId, vk::DescriptorSet>,
}

impl Overlay {
    /// Build the pass, the pipeline, and the buffers the overlay writes into.
    ///
    /// `format` is the format of the image being drawn on: a pipeline records
    /// its color attachment format, so a window that changes format needs a new
    /// overlay.
    ///
    /// # Errors
    ///
    /// A [`GuiError::Shader`] if the interface shader fails to compile, or a
    /// [`GuiError::Device`] or [`GuiError::Vk`] for a driver refusal.
    pub fn new(h: &Handles<'_>, format: vk::Format) -> Result<Self, GuiError> {
        let device = h.device;
        let render_pass = create_render_pass(device, format)?;
        let sampler = make_sampler(device)?;
        let set_layout = create_set_layout(device)?;
        // SAFETY: `set_layout` is live.
        let layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo {
                    set_layout_count: 1,
                    p_set_layouts: std::ptr::from_ref(&set_layout),
                    ..Default::default()
                },
                None,
            )
        }?;
        let pipeline = build_pipeline(device, &layout, render_pass)?;
        let command_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo {
                    queue_family_index: h.queue_family,
                    flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    ..Default::default()
                },
                None,
            )
        }?;
        let capacity = FIRST_SETS;
        let pool = create_pool(device, capacity)?;

        let screen =
            exec::host_buffer(h, SCREEN_BYTES.max(16), vk::BufferUsageFlags::UNIFORM_BUFFER)?;
        let vertices = exec::host_buffer(h, FIRST_BUFFER, vk::BufferUsageFlags::VERTEX_BUFFER)?;
        let indices = exec::host_buffer(h, FIRST_BUFFER, vk::BufferUsageFlags::INDEX_BUFFER)?;
        // SAFETY: all three are HOST_VISIBLE and HOST_COHERENT, each mapping
        // covers the whole allocation, and each is unmapped before its buffer
        // is freed.
        let (screen_ptr, vertices_ptr, indices_ptr) = unsafe {
            (
                device.map_memory(
                    screen.memory(),
                    0,
                    SCREEN_BYTES.max(16),
                    vk::MemoryMapFlags::empty(),
                )?,
                device.map_memory(
                    vertices.memory(),
                    0,
                    FIRST_BUFFER,
                    vk::MemoryMapFlags::empty(),
                )?,
                device.map_memory(
                    indices.memory(),
                    0,
                    FIRST_BUFFER,
                    vk::MemoryMapFlags::empty(),
                )?,
            )
        };
        Ok(Self {
            render_pass,
            pipeline,
            layout,
            set_layout,
            sampler,
            pool,
            capacity,
            command_pool,
            screen,
            screen_ptr,
            vertices,
            vertices_ptr,
            vertex_capacity: FIRST_BUFFER,
            indices,
            indices_ptr,
            index_capacity: FIRST_BUFFER,
            slots: HashMap::new(),
            sets: HashMap::new(),
        })
    }

    /// The render pass an interface is drawn in: one attachment of `format`,
    /// loaded and stored, ending present-ready.
    #[must_use]
    pub const fn render_pass(&self) -> vk::RenderPass {
        self.render_pass
    }

    /// Apply egui's texture changes. Call before [`draw`](Self::draw): the font
    /// atlas must exist before the first glyph is sampled from it.
    ///
    /// A partial update is merged into the CPU copy and the whole texture is
    /// re-uploaded. That is more bytes than strictly necessary and much less
    /// that can go wrong, and it happens only on the frames where a glyph
    /// appears for the first time.
    ///
    /// Every texture here samples with linear filtering and edge clamping,
    /// whatever `egui` asked for per texture: this interface draws text and flat
    /// shapes, and no widget asks for anything else.
    ///
    /// # Errors
    ///
    /// A [`GuiError::Device`] or [`GuiError::Vk`] if an image or an upload
    /// cannot be made.
    pub fn apply(&mut self, h: &Handles<'_>, delta: &mut TexturesDelta) -> Result<(), GuiError> {
        // Taken rather than borrowed so a caller cannot apply the same delta
        // twice, and so nothing is left outstanding when it is dropped.
        let sets = std::mem::take(&mut delta.set);
        let frees = std::mem::take(&mut delta.free);
        for (id, queued) in sets {
            // Several deltas can queue for one id in a frame, and they apply in
            // the order egui queued them.
            for one in queued {
                self.set_texture(h, id, &one)?;
            }
        }
        for id in frees {
            if let Some(slot) = self.slots.remove(&id) {
                destroy_slot(h, slot);
            }
        }
        Ok(())
    }

    /// Record egui's triangles into `cmd`, which is inside a render pass over a
    /// `pixels`-sized image.
    ///
    /// `points` is that same size in egui's logical points — what the vertex
    /// shader maps from — and `scale` converts points to pixels for the clip
    /// rectangles.
    ///
    /// The device must be idle: the vertex, index and uniform writes are memory
    /// copies into buffers this call binds.
    ///
    /// [`Primitive::Callback`] is skipped. A callback is how a widget draws with
    /// someone else's pipeline; nothing in this interface asks for one, and
    /// ignoring it means a third-party widget cannot fail a frame.
    ///
    /// # Errors
    ///
    /// A [`GuiError::Device`] if a buffer has to grow and cannot, or
    /// [`GuiError::Vk`] if descriptor sets run out or a texture was never set.
    pub fn draw(
        &mut self,
        h: &Handles<'_>,
        cmd: vk::CommandBuffer,
        primitives: &[ClippedPrimitive],
        points: [f32; 2],
        pixels: [u32; 2],
        scale: f32,
    ) -> Result<(), GuiError> {
        let device = h.device;
        let (vertex_bytes, index_bytes, draws) = totals(primitives);
        // The pool is reset each frame, so no set outlives the frame it was
        // made for. That is what keeps this cache honest.
        // SAFETY: the device is idle, per the contract of this method.
        unsafe { device.reset_descriptor_pool(self.pool, vk::DescriptorPoolResetFlags::empty())? };
        self.sets.clear();
        self.grow(h, vertex_bytes, index_bytes, draws)?;

        let mut screen = [0_u8; 8];
        screen[..4].copy_from_slice(&points[0].to_le_bytes());
        screen[4..].copy_from_slice(&points[1].to_le_bytes());
        // SAFETY: `screen_ptr` addresses an 8-byte payload in a 16-byte
        // allocation and the device is idle.
        unsafe { std::ptr::copy_nonoverlapping(screen.as_ptr(), self.screen_ptr.cast::<u8>(), 8) };

        // SAFETY: `cmd` is inside the render pass this pipeline was built for.
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport(pixels)));
            device.cmd_bind_index_buffer(cmd, self.indices.buffer(), 0, vk::IndexType::UINT32);
        }
        let mut bound: Option<TextureId> = None;
        let mut vertex_bytes_written = 0_u64;
        let mut index_bytes_written = 0_u64;
        for primitive in primitives {
            match &primitive.primitive {
                Primitive::Mesh(mesh) => {
                    let indices = mesh.indices.len();
                    if indices == 0 || mesh.vertices.is_empty() {
                        continue;
                    }
                    if bound != Some(mesh.texture_id) {
                        let set = self.set_for(h, mesh.texture_id)?;
                        // SAFETY: the pipeline layout expects one set and `set`
                        // was made from its layout.
                        unsafe {
                            device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                self.layout,
                                0,
                                &[set],
                                &[],
                            );
                        }
                        bound = Some(mesh.texture_id);
                    }
                    // egui does not wind consistently, so culling is off and
                    // the clip rectangle is the only thing that keeps a widget
                    // inside its own bounds.
                    set_scissor(device, cmd, primitive.clip_rect, scale, pixels);
                    let vertices = bytemuck::cast_slice(&mesh.vertices);
                    let index_bytes = bytemuck::cast_slice(&mesh.indices);
                    // SAFETY: `grow` sized both buffers for the totals counted
                    // above, the offsets advance by exactly what is copied, and
                    // the device is idle.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            vertices.as_ptr(),
                            self.vertices_ptr.cast::<u8>().wrapping_add(
                                usize::try_from(vertex_bytes_written).unwrap_or(usize::MAX),
                            ),
                            vertices.len(),
                        );
                        std::ptr::copy_nonoverlapping(
                            index_bytes.as_ptr(),
                            self.indices_ptr.cast::<u8>().wrapping_add(
                                usize::try_from(index_bytes_written).unwrap_or(usize::MAX),
                            ),
                            index_bytes.len(),
                        );
                        device.cmd_bind_vertex_buffers(
                            cmd,
                            0,
                            &[self.vertices.buffer()],
                            &[vertex_bytes_written],
                        );
                        device.cmd_draw_indexed(
                            cmd,
                            u32::try_from(indices).unwrap_or(u32::MAX),
                            1,
                            0,
                            0,
                            0,
                        );
                    }
                    vertex_bytes_written += u64::try_from(vertices.len()).unwrap_or(u64::MAX);
                    index_bytes_written += u64::try_from(index_bytes.len()).unwrap_or(u64::MAX);
                }
                // egui uses this to punch a transparent hole where a window
                // should show the frame behind it. Blending cannot do that —
                // the frame is already in the attachment — so it is a clear of
                // that rectangle.
                Primitive::Clear(rect) => clear_rect(device, cmd, *rect, scale, pixels),
                Primitive::Callback(_) => {}
            }
        }
        Ok(())
    }

    /// Free everything. Call while the device is alive and before it goes away.
    pub fn destroy(mut self, h: &Handles<'_>) {
        let device = h.device;
        let _ = h.gpu().wait_idle();
        for (_, slot) in self.slots.drain() {
            destroy_slot(h, slot);
        }
        self.sets.clear();
        // SAFETY: the device is idle, so no submission can still be reading the
        // mapped ranges.
        unsafe {
            device.unmap_memory(self.screen.memory());
            device.unmap_memory(self.vertices.memory());
            device.unmap_memory(self.indices.memory());
        }
        h.gpu().destroy_buffer(self.screen);
        h.gpu().destroy_buffer(self.vertices);
        h.gpu().destroy_buffer(self.indices);
        // SAFETY: the device is idle and no command buffer references any of
        // these. They die in the order the driver asks for: pool, pipeline,
        // then the layout and set layout the pipeline was built from.
        unsafe {
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_command_pool(self.command_pool, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_sampler(self.sampler, None);
            device.destroy_render_pass(self.render_pass, None);
        }
    }

    /// Put one texture's texels on the device, replacing whatever was there.
    fn set_texture(
        &mut self,
        h: &Handles<'_>,
        id: TextureId,
        delta: &ImageDelta,
    ) -> Result<(), GuiError> {
        let device = h.device;
        let (patch, [patch_w, patch_h]) = decoded(&delta.image);
        let (rgba, width, height) = match delta.pos {
            Some([x, y]) => {
                let Some(slot) = self.slots.get(&id) else {
                    // A patch for a texture that was never allocated whole:
                    // there is nothing to patch, and inventing a texture from a
                    // fragment would show a wrong image rather than none.
                    return Ok(());
                };
                let mut whole = slot.rgba.clone();
                stamp(&mut whole, [x, y], slot.width, &patch, [patch_w, patch_h]);
                (whole, slot.width, slot.height)
            }
            None => (patch, patch_w, patch_h),
        };
        if width == 0 || height == 0 {
            return Ok(());
        }
        let bytes = u64::try_from(rgba.len()).unwrap_or(u64::MAX);
        let staging = exec::host_buffer(h, bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
        // SAFETY: HOST_VISIBLE memory sized to the texels, the device is idle,
        // and the slice is exactly the allocation's length.
        unsafe {
            let mapped =
                device.map_memory(staging.memory(), 0, bytes, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(rgba.as_ptr(), mapped.cast::<u8>(), rgba.len());
            device.unmap_memory(staging.memory());
        }
        // unwrap: a texture is far below the extent any driver can refuse.
        let extent = vk::Extent3D {
            width: u32::try_from(width).expect("texture width fits u32"),
            height: u32::try_from(height).expect("texture height fits u32"),
            depth: 1,
        };
        let image = h.gpu().create_image(
            extent,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
        )?;
        // SAFETY: the view references the live image and matches its format.
        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo {
                    image: image.image(),
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: vk::Format::R8G8B8A8_UNORM,
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        level_count: 1,
                        layer_count: 1,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                None,
            )
        }?;
        exec::run(h, self.command_pool, |device, cmd| {
            exec::image_barrier(
                device,
                cmd,
                image.image(),
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            // SAFETY: the region matches the image extent and the staging buffer
            // holds `width * height * 4` bytes.
            unsafe {
                device.cmd_copy_buffer_to_image(
                    cmd,
                    staging.buffer(),
                    image.image(),
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::BufferImageCopy {
                        image_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            layer_count: 1,
                            ..Default::default()
                        },
                        image_extent: extent,
                        ..Default::default()
                    }],
                );
            }
            exec::image_barrier(
                device,
                cmd,
                image.image(),
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        })?;
        h.gpu().destroy_buffer(staging);
        let replaced = self.slots.insert(id, Slot { rgba, width, height, image, view });
        self.sets.remove(&id);
        if let Some(old) = replaced {
            destroy_slot(h, old);
        }
        Ok(())
    }

    /// Make the host buffers and the descriptor pool large enough for a frame.
    ///
    /// Growing frees the old object, so it is only ever called with the device
    /// idle — the same contract [`draw`](Self::draw) states.
    fn grow(
        &mut self,
        h: &Handles<'_>,
        vertex_bytes: u64,
        index_bytes: u64,
        sets: u32,
    ) -> Result<(), GuiError> {
        let device = h.device;
        if vertex_bytes > self.vertex_capacity {
            let capacity = vertex_bytes.next_power_of_two().max(FIRST_BUFFER);
            let old = std::mem::replace(
                &mut self.vertices,
                exec::host_buffer(h, capacity, vk::BufferUsageFlags::VERTEX_BUFFER)?,
            );
            // SAFETY: the device is idle, so nothing is reading the old mapping.
            unsafe {
                device.unmap_memory(old.memory());
                self.vertices_ptr = device.map_memory(
                    self.vertices.memory(),
                    0,
                    capacity,
                    vk::MemoryMapFlags::empty(),
                )?;
            }
            h.gpu().destroy_buffer(old);
            self.vertex_capacity = capacity;
        }
        if index_bytes > self.index_capacity {
            let capacity = index_bytes.next_power_of_two().max(FIRST_BUFFER);
            let old = std::mem::replace(
                &mut self.indices,
                exec::host_buffer(h, capacity, vk::BufferUsageFlags::INDEX_BUFFER)?,
            );
            // SAFETY: the device is idle, so nothing is reading the old mapping.
            unsafe {
                device.unmap_memory(old.memory());
                self.indices_ptr = device.map_memory(
                    self.indices.memory(),
                    0,
                    capacity,
                    vk::MemoryMapFlags::empty(),
                )?;
            }
            h.gpu().destroy_buffer(old);
            self.index_capacity = capacity;
        }
        if sets > self.capacity {
            let capacity = sets.next_power_of_two().max(FIRST_SETS);
            let pool = create_pool(device, capacity)?;
            // SAFETY: the device is idle and no bound set is in use.
            unsafe { device.destroy_descriptor_pool(self.pool, None) };
            self.pool = pool;
            self.capacity = capacity;
            self.sets.clear();
        }
        Ok(())
    }

    /// The set binding `id`'s texture, made once per frame per texture.
    fn set_for(&mut self, h: &Handles<'_>, id: TextureId) -> Result<vk::DescriptorSet, GuiError> {
        let device = h.device;
        if let Some(set) = self.sets.get(&id) {
            return Ok(*set);
        }
        let slot = self.slots.get(&id).ok_or(GuiError::Vk(vk::Result::ERROR_UNKNOWN))?;
        // SAFETY: the pool is live and `grow` reserved room for this set.
        let sets = unsafe {
            device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo {
                descriptor_pool: self.pool,
                descriptor_set_count: 1,
                p_set_layouts: std::ptr::from_ref(&self.set_layout),
                ..Default::default()
            })?
        };
        let set =
            sets.into_iter().next().ok_or(GuiError::Vk(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        let image = vk::DescriptorImageInfo {
            // A combined image sampler is the pair together: the view and the
            // sampler it is read with, in one descriptor. naga merges the source's
            // separate texture and sampler into one because the shader samples
            // them in a single call.
            sampler: self.sampler,
            image_view: slot.view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        let sampler = vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        };
        let buffer = vk::DescriptorBufferInfo {
            buffer: self.screen.buffer(),
            offset: 0,
            range: SCREEN_BYTES.max(16),
        };
        let writes = [
            vk::WriteDescriptorSet {
                dst_set: set,
                dst_binding: 0,
                descriptor_count: 1,
                descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                p_image_info: std::ptr::from_ref(&image),
                ..Default::default()
            },
            vk::WriteDescriptorSet {
                dst_set: set,
                dst_binding: 1,
                descriptor_count: 1,
                descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
                p_buffer_info: std::ptr::from_ref(&buffer),
                ..Default::default()
            },
            vk::WriteDescriptorSet {
                dst_set: set,
                dst_binding: 2,
                descriptor_count: 1,
                descriptor_type: vk::DescriptorType::SAMPLER,
                p_image_info: std::ptr::from_ref(&sampler),
                ..Default::default()
            },
        ];
        // SAFETY: every handle referenced is live and the three structs outlive
        // the call.
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        self.sets.insert(id, set);
        Ok(set)
    }
}

/// What a frame of primitives needs: bytes of vertices, bytes of indices, and
/// how many descriptor sets to have room for.
///
/// Counted before anything is written so the buffers and the pool are sized
/// once, rather than grown between meshes — a grow mid-frame would mean either
/// a device wait or a second set of buffers.
fn totals(primitives: &[ClippedPrimitive]) -> (u64, u64, u32) {
    let mut vertex_bytes = 0_u64;
    let mut index_bytes = 0_u64;
    // One set for whatever the frame binds before its first mesh, so the count
    // never comes back zero for an empty frame.
    let mut sets = 1_u32;
    for primitive in primitives {
        if let Primitive::Mesh(mesh) = &primitive.primitive {
            vertex_bytes += u64::try_from(mesh.vertices.len()).unwrap_or(u64::MAX) * VERTEX_BYTES;
            index_bytes += u64::try_from(mesh.indices.len()).unwrap_or(u64::MAX) * 4;
            sets += 1;
        }
    }
    (vertex_bytes, index_bytes, sets)
}

/// Paint a transparent rectangle over what is already in the attachment: the
/// way egui asks for a hole.
fn clear_rect(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    rect: egui::Rect,
    scale: f32,
    pixels: [u32; 2],
) {
    let area = clip_to_rect(rect, scale, pixels);
    if area.extent.width == 0 || area.extent.height == 0 {
        return;
    }
    // SAFETY: `cmd` is inside a render pass whose first attachment is the image
    // being cleared, and `area` lies inside it.
    unsafe {
        device.cmd_clear_attachments(
            cmd,
            &[vk::ClearAttachment {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                color_attachment: 0,
                clear_value: vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } },
            }],
            &[vk::ClearRect { rect: area, layer_count: 1, ..Default::default() }],
        );
    }
}

/// A viewport covering a `pixels`-sized image, depth 0 to 1.
const fn viewport(pixels: [u32; 2]) -> vk::Viewport {
    vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: pixels[0] as f32,
        height: pixels[1] as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    }
}

/// egui's textures are RGBA8 already; the bytes go up unchanged.
fn decoded(image: &ImageData) -> (Vec<u8>, [usize; 2]) {
    // `ImageData` carries only one kind of image today, so this is the whole
    // story: the colour image's texels, viewed as bytes.
    let ImageData::Color(color) = image;
    let [width, height] = image.resolution();
    (color.as_raw().to_vec(), [width.max(1), height.max(1)])
}

/// Copy a `size`-sized patch into `whole`, an image `wide` texels across, at
/// `at`. Rows that fall off the edge are skipped rather than wrapping.
fn stamp(whole: &mut [u8], at: [usize; 2], wide: usize, patch: &[u8], size: [usize; 2]) {
    let stride = wide.max(1) * 4;
    // Texels of this row that still lie inside the atlas. A patch row longer
    // than that is cut, not wrapped: spilling into the next row would corrupt
    // glyphs that have nothing to do with this update.
    let room = wide.saturating_sub(at[0]).saturating_mul(4);
    for (n, chunk) in patch.chunks_exact(size[0].max(1) * 4).enumerate() {
        let Some(begin) = (at[1] + n)
            .checked_mul(stride)
            .and_then(|start| start.checked_add(at[0].checked_mul(4)?))
        else {
            continue;
        };
        let end = begin.saturating_add(chunk.len().min(room));
        if let Some(target) = whole.get_mut(begin..end) {
            target.copy_from_slice(&chunk[..target.len()]);
        }
    }
}

/// One set, three bindings: the texture, the screen size, the sampler.
///
/// The sampler is an ordinary binding rather than an immutable one baked into the
/// layout, so no rule about which sets may be written depends on which sampler a
/// set happened to be created with.
fn create_set_layout(device: &ash::Device) -> Result<vk::DescriptorSetLayout, GuiError> {
    const fn binding(
        number: u32,
        kind: vk::DescriptorType,
        stage: vk::ShaderStageFlags,
    ) -> vk::DescriptorSetLayoutBinding<'static> {
        vk::DescriptorSetLayoutBinding {
            binding: number,
            descriptor_type: kind,
            descriptor_count: 1,
            stage_flags: stage,
            // No immutable sampler: the set carries its own, so a set written
            // with one sampler and a set written with another are the same set
            // layout as far as the driver is concerned.
            p_immutable_samplers: std::ptr::null(),
            _marker: std::marker::PhantomData,
        }
    }
    let bindings = [
        binding(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, vk::ShaderStageFlags::FRAGMENT),
        binding(1, vk::DescriptorType::UNIFORM_BUFFER, vk::ShaderStageFlags::VERTEX),
        binding(2, vk::DescriptorType::SAMPLER, vk::ShaderStageFlags::FRAGMENT),
    ];
    // SAFETY: `bindings` lives for the call.
    Ok(unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo {
                binding_count: u32::try_from(bindings.len()).unwrap_or(u32::MAX),
                p_bindings: bindings.as_ptr(),
                ..Default::default()
            },
            None,
        )
    }?)
}

/// The sampler for interface textures: bilinear, clamped, one level.
///
/// Fonts want the filter that keeps a glyph smooth at a fractional scale, and
/// there are no mip levels to choose between: egui authors its atlases at the
/// size they are drawn at.
fn make_sampler(device: &ash::Device) -> Result<vk::Sampler, GuiError> {
    // SAFETY: the device is live.
    Ok(unsafe {
        device.create_sampler(
            &vk::SamplerCreateInfo {
                mag_filter: vk::Filter::LINEAR,
                min_filter: vk::Filter::LINEAR,
                mipmap_mode: vk::SamplerMipmapMode::NEAREST,
                address_mode_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                address_mode_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                address_mode_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                min_lod: 0.0,
                max_lod: 0.0,
                ..Default::default()
            },
            None,
        )
    }?)
}

/// The interface pass: one attachment, loaded (what is underneath stays),
/// stored, ending present-ready. The dependency orders it after the copy that
/// put the frame there.
fn create_render_pass(
    device: &ash::Device,
    format: vk::Format,
) -> Result<vk::RenderPass, GuiError> {
    let attachments = [vk::AttachmentDescription {
        format,
        samples: vk::SampleCountFlags::TYPE_1,
        load_op: vk::AttachmentLoadOp::LOAD,
        store_op: vk::AttachmentStoreOp::STORE,
        stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
        stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
        initial_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        final_layout: vk::ImageLayout::PRESENT_SRC_KHR,
        ..Default::default()
    }];
    let color = vk::AttachmentReference {
        attachment: 0,
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    };
    let subpass = vk::SubpassDescription {
        pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
        color_attachment_count: 1,
        p_color_attachments: std::ptr::from_ref(&color),
        ..Default::default()
    };
    let dependencies = [vk::SubpassDependency {
        src_subpass: vk::SUBPASS_EXTERNAL,
        dst_subpass: 0,
        src_stage_mask: vk::PipelineStageFlags::TRANSFER,
        dst_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
        dst_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_READ
            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        ..Default::default()
    }];
    let info = vk::RenderPassCreateInfo {
        attachment_count: attachments.len() as u32,
        p_attachments: attachments.as_ptr(),
        subpass_count: 1,
        p_subpasses: std::ptr::from_ref(&subpass),
        dependency_count: dependencies.len() as u32,
        p_dependencies: dependencies.as_ptr(),
        ..Default::default()
    };
    // SAFETY: every referenced struct lives for the call.
    Ok(unsafe { device.create_render_pass(&info, None) }?)
}

/// A pool able to hand out `sets` sets of the interface layout. All three
/// binding types are reserved even though the sampler is the same object every
/// time: a pool must cover the layouts its sets come from.
fn create_pool(device: &ash::Device, sets: u32) -> Result<vk::DescriptorPool, GuiError> {
    let sizes = [
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: sets,
        },
        vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: sets },
        vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: sets },
    ];
    // SAFETY: `sizes` lives for the call.
    Ok(unsafe {
        device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo {
                // No `FREE_DESCRIPTOR_SET`: the whole pool is reset once per
                // frame, which is what makes the per-frame set cache in
                // `Overlay::sets` safe to hold raw sets.
                flags: vk::DescriptorPoolCreateFlags::empty(),
                max_sets: sets,
                pool_size_count: sizes.len() as u32,
                p_pool_sizes: sizes.as_ptr(),
                ..Default::default()
            },
            None,
        )
    }?)
}

/// The mesh the interface draws: one binding, three attributes.
///
/// Held as owned value data so the `VkPipelineVertexInputStateCreateInfo` that
/// borrows it can be made at the call, the same shape the scene's pipelines use.
struct VertexInput {
    binding: vk::VertexInputBindingDescription,
    attributes: [vk::VertexInputAttributeDescription; 3],
}

impl VertexInput {
    /// `egui::epaint::Vertex`: position, uv, and colour.
    fn egui() -> Self {
        const fn attr(
            location: u32,
            offset: u32,
            format: vk::Format,
        ) -> vk::VertexInputAttributeDescription {
            vk::VertexInputAttributeDescription { location, binding: 0, format, offset }
        }
        Self {
            binding: vk::VertexInputBindingDescription {
                binding: 0,
                stride: u32::try_from(VERTEX_BYTES).unwrap_or(u32::MAX),
                input_rate: vk::VertexInputRate::VERTEX,
            },
            // An 8-bit unorm colour arrives as 0..1 exactly as egui authored it,
            // because the shader reads it flat-interpolated.
            attributes: [
                attr(0, 0, vk::Format::R32G32_SFLOAT),
                attr(1, 8, vk::Format::R32G32_SFLOAT),
                attr(2, 16, vk::Format::R8G8B8A8_UNORM),
            ],
        }
    }

    /// The description Vulkan asks for, borrowing this.
    fn info(&self) -> vk::PipelineVertexInputStateCreateInfo<'_> {
        vk::PipelineVertexInputStateCreateInfo {
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: std::ptr::from_ref(&self.binding),
            vertex_attribute_description_count: u32::try_from(self.attributes.len())
                .unwrap_or(u32::MAX),
            p_vertex_attribute_descriptions: self.attributes.as_ptr(),
            ..Default::default()
        }
    }
}

/// The interface pipeline: no depth at all, `ONE`/`ONE_MINUS_SRC_ALPHA`
/// blending, no culling (egui does not keep a winding), viewport and scissor
/// dynamic.
fn build_pipeline(
    device: &ash::Device,
    layout: &vk::PipelineLayout,
    render_pass: vk::RenderPass,
) -> Result<vk::Pipeline, GuiError> {
    let spv = shaders::compile("overlay", OVERLAY)?;
    let module = shaders::create_module(device, &spv)?;
    let stages = [
        vk::PipelineShaderStageCreateInfo {
            stage: vk::ShaderStageFlags::VERTEX,
            module,
            p_name: c"vs_main".as_ptr(),
            ..Default::default()
        },
        vk::PipelineShaderStageCreateInfo {
            stage: vk::ShaderStageFlags::FRAGMENT,
            module,
            p_name: c"fs_main".as_ptr(),
            ..Default::default()
        },
    ];
    let vertex_input = VertexInput::egui();
    let info = vertex_input.info();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo {
        topology: vk::PrimitiveTopology::TRIANGLE_LIST,
        ..Default::default()
    };
    let viewports = vk::PipelineViewportStateCreateInfo {
        viewport_count: 1,
        scissor_count: 1,
        ..Default::default()
    };
    let rasterizer = vk::PipelineRasterizationStateCreateInfo {
        depth_clamp_enable: vk::FALSE,
        rasterizer_discard_enable: vk::FALSE,
        polygon_mode: vk::PolygonMode::FILL,
        // egui does not keep one winding order, so nothing may be culled: the
        // clip rectangle is the only culling an interface gets.
        front_face: vk::FrontFace::COUNTER_CLOCKWISE,
        cull_mode: vk::CullModeFlags::NONE,
        line_width: 1.0,
        ..Default::default()
    };
    let multisampling = vk::PipelineMultisampleStateCreateInfo {
        rasterization_samples: vk::SampleCountFlags::TYPE_1,
        ..Default::default()
    };
    // No depth, tested or written. An interface is always in front, and an
    // overlay that consulted the scene's depth buffer would be clipped by the
    // spacecraft it is meant to sit on top of.
    let depth = vk::PipelineDepthStencilStateCreateInfo {
        depth_test_enable: vk::FALSE,
        depth_write_enable: vk::FALSE,
        depth_compare_op: vk::CompareOp::ALWAYS,
        ..Default::default()
    };
    let blend = vk::PipelineColorBlendAttachmentState {
        blend_enable: vk::TRUE,
        src_color_blend_factor: vk::BlendFactor::ONE,
        dst_color_blend_factor: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        color_blend_op: vk::BlendOp::ADD,
        src_alpha_blend_factor: vk::BlendFactor::ONE,
        dst_alpha_blend_factor: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        alpha_blend_op: vk::BlendOp::ADD,
        color_write_mask: vk::ColorComponentFlags::R
            | vk::ColorComponentFlags::G
            | vk::ColorComponentFlags::B
            | vk::ColorComponentFlags::A,
    };
    let blending = vk::PipelineColorBlendStateCreateInfo {
        logic_op_enable: vk::FALSE,
        logic_op: vk::LogicOp::COPY,
        attachment_count: 1,
        p_attachments: std::ptr::from_ref(&blend),
        ..Default::default()
    };
    let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo {
        dynamic_state_count: dynamic.len() as u32,
        p_dynamic_states: dynamic.as_ptr(),
        ..Default::default()
    };
    let info = vk::GraphicsPipelineCreateInfo {
        stage_count: stages.len() as u32,
        p_stages: stages.as_ptr(),
        p_vertex_input_state: std::ptr::from_ref(&info),
        p_input_assembly_state: std::ptr::from_ref(&input_assembly),
        p_viewport_state: std::ptr::from_ref(&viewports),
        p_rasterization_state: std::ptr::from_ref(&rasterizer),
        p_multisample_state: std::ptr::from_ref(&multisampling),
        p_depth_stencil_state: std::ptr::from_ref(&depth),
        p_color_blend_state: std::ptr::from_ref(&blending),
        p_dynamic_state: std::ptr::from_ref(&dynamic_state),
        layout: *layout,
        render_pass,
        subpass: 0,
        ..Default::default()
    };
    // SAFETY: every state struct and both shader stages live for the call, and
    // `render_pass` and `layout` are the ones this pipeline was built against.
    let pipeline =
        unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) }
            .map_err(|(_, err)| GuiError::Vk(err))?
            .into_iter()
            .next()
            .ok_or(GuiError::Vk(vk::Result::ERROR_UNKNOWN))?;
    // SAFETY: the driver copied the SPIR-V into the pipeline at creation.
    unsafe { device.destroy_shader_module(module, None) };
    Ok(pipeline)
}

/// egui's clip rectangle, in points and allowed to extend past the window, as a
/// scissor rectangle in pixels clamped to the image.
fn clip_to_rect(rect: egui::Rect, scale: f32, pixels: [u32; 2]) -> vk::Rect2D {
    // A window is far below the size where `f32` stops holding whole pixels, and
    // the value is clamped into range before it becomes an integer, so the cast
    // cannot round out of bounds or wrap.
    let edge = |value: f32, limit: f32, outward: bool| -> u32 {
        let scaled = value * scale;
        let rounded = if outward { scaled.ceil() } else { scaled.floor() };
        rounded.clamp(0.0, limit) as u32
    };
    // Rounding the near edge down and the far edge up keeps a clip boundary that
    // falls between two pixel boundaries from cutting away a row of geometry
    // egui meant to show.
    let (wide, high) = (pixels[0] as f32, pixels[1] as f32);
    let left = edge(rect.min.x, wide, false);
    let right = edge(rect.max.x, wide, true);
    let top = edge(rect.min.y, high, false);
    let bottom = edge(rect.max.y, high, true);
    vk::Rect2D {
        offset: vk::Offset2D {
            x: i32::try_from(left).unwrap_or(0),
            y: i32::try_from(top).unwrap_or(0),
        },
        extent: vk::Extent2D {
            width: right.saturating_sub(left),
            height: bottom.saturating_sub(top),
        },
    }
}

/// Set the scissor to egui's clip rectangle.
fn set_scissor(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    rect: egui::Rect,
    scale: f32,
    pixels: [u32; 2],
) {
    let area = clip_to_rect(rect, scale, pixels);
    // SAFETY: `first_scissor` 0 is the only scissor this pipeline declares.
    unsafe { device.cmd_set_scissor(cmd, 0, &[area]) };
}

/// Free one texture: the view first, since it references the image.
fn destroy_slot(h: &Handles<'_>, slot: Slot) {
    // SAFETY: nothing samples the view once the device is idle, which is the
    // state every caller of this is in.
    unsafe { h.device.destroy_image_view(slot.view, None) };
    h.gpu().destroy_image(slot.image);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The interface shader translating cleanly is the gate a `.wgsl` edit
    /// has to pass; it needs no GPU.
    #[test]
    fn the_interface_shader_compiles() {
        shaders::compile("overlay", OVERLAY).unwrap_or_else(|err| panic!("{err}"));
    }

    #[test]
    fn egui_vertex_is_twenty_bytes() {
        assert_eq!(
            std::mem::size_of::<egui::epaint::Vertex>() as u64,
            VERTEX_BYTES,
            "the pipeline's attribute offsets assume this layout"
        );
    }

    #[test]
    fn a_patch_lands_where_egui_put_it() {
        // A 4x2 atlas, all transparent, with a 2x1 patch stamped at column 2,
        // row 1.
        let mut atlas = vec![0_u8; 4 * 2 * 4];
        let patch = vec![9_u8, 9, 9, 9, 8, 8, 8, 8];
        stamp(&mut atlas, [2, 1], 4, &patch, [2, 1]);
        let row = 4 * 4; // one row of a four-texel-wide atlas, in bytes
        assert_eq!(&atlas[row + 2 * 4..row + 4 * 4], &[9, 9, 9, 9, 8, 8, 8, 8]);
    }

    #[test]
    fn a_patch_hanging_off_the_edge_is_cut_at_that_edge() {
        // A four-texel-wide, two-row atlas. A three-texel patch stamped at
        // column 2 of the first row has room for two texels.
        let mut atlas = vec![0_u8; 4 * 2 * 4];
        let patch = vec![7_u8; 3 * 4];
        stamp(&mut atlas, [2, 0], 4, &patch, [3, 1]);
        let row = 4 * 4;
        assert_eq!(&atlas[0..2 * 4], &[0; 8], "the untouched part of the row");
        assert_eq!(&atlas[2 * 4..row], &[7; 8], "the two texels with room");
        // The third texel is dropped rather than wrapped: row 1 is still empty.
        assert_eq!(&atlas[row..], &[0; 16], "the next row must not be written");
    }

    #[test]
    fn a_patch_wholely_outside_the_atlas_writes_nothing() {
        // The guard a caller cannot see: egui normally keeps patches inside the
        // texture, and a patch that does not belong to this atlas must leave it
        // exactly as it was rather than write past its end.
        let mut atlas = vec![0_u8; 4 * 2 * 4];
        let patch = vec![9_u8; 2 * 4];
        stamp(&mut atlas, [6, 4], 4, &patch, [2, 1]);
        assert!(atlas.iter().all(|&texel| texel == 0), "a stray patch painted");
    }

    #[test]
    fn a_clip_outside_the_window_cuts_nothing() {
        let outside = egui::Rect::from_min_max(egui::pos2(500.0, 500.0), egui::pos2(600.0, 600.0));
        let area = clip_to_rect(outside, 1.0, [100, 60]);
        assert_eq!((area.extent.width, area.extent.height), (0, 0));
    }

    #[test]
    fn a_clip_beyond_the_window_clamps_to_it() {
        let whole = egui::Rect::from_min_max(egui::pos2(-10.0, -4.0), egui::pos2(1000.0, 1000.0));
        let area = clip_to_rect(whole, 2.0, [100, 60]);
        assert_eq!((area.offset.x, area.offset.y), (0, 0));
        assert_eq!((area.extent.width, area.extent.height), (100, 60));
    }
}
