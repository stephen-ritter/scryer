//! Surface, swapchain and presentation for a window on the renderer's device.
//!
//! Each new frame is uploaded once to a device image and blitted (scaled if
//! needed) to the acquired swapchain image, then egui is drawn over it. One frame
//! is in flight at a time, which lets the overlay rewrite its host buffers in place.

use std::ffi::{CStr, CString};
use std::time::Duration;

use ash::vk;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::event::WindowEvent;
use winit::event_loop::ActiveEventLoop;
use winit::window::Window as WinitWindow;

use renderer_vk::{Frame, GpuBuffer, GpuImage, Handles, Renderer, Unwind};

use crate::error::GuiError;
use crate::exec;
use crate::overlay::Overlay;

/// Longest a swapchain image may take to become available.
const ACQUIRE_BUDGET: Duration = Duration::from_secs(1);

/// Longest the window's recorded work may take.
const FRAME_BUDGET: Duration = Duration::from_secs(30);

/// The byte order of a [`Frame`].
const FRAME_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

/// The surface instance extensions the Vulkan loader offers.
///
/// # Errors
///
/// [`GuiError::Surface`] if the loader offers no surface extension.
pub fn instance_extensions() -> Result<Vec<CString>, GuiError> {
    // SAFETY: dlopen'ing the system Vulkan loader; nothing outlives this call.
    let entry = unsafe { ash::Entry::load() }.map_err(|err| GuiError::Device(err.into()))?;
    // SAFETY: each `extension_name` is a NUL-terminated inline array.
    let offered: Vec<CString> = unsafe {
        entry
            .enumerate_instance_extension_properties(None)
            .unwrap_or_default()
            .iter()
            .map(|props| CStr::from_ptr(props.extension_name.as_ptr()).to_owned())
            .collect()
    };
    let wanted = [
        ash::khr::surface::NAME,
        ash::khr::xlib_surface::NAME,
        ash::khr::xcb_surface::NAME,
        ash::khr::wayland_surface::NAME,
        ash::khr::win32_surface::NAME,
    ];
    let chosen: Vec<CString> = wanted
        .iter()
        .filter(|name| offered.iter().any(|offered| offered == *name))
        .map(|name| (*name).to_owned())
        .collect();
    if !chosen.iter().any(|name| name == ash::khr::surface::NAME) {
        return Err(GuiError::Surface(vk::Result::ERROR_EXTENSION_NOT_PRESENT));
    }
    Ok(chosen)
}

/// The device extensions a window needs.
#[must_use]
pub const fn device_extensions() -> &'static [&'static CStr] {
    &[ash::khr::swapchain::NAME]
}

/// Open a renderer with the instance and device extensions a window needs.
///
/// # Errors
///
/// [`GuiError::Surface`] if no surface extension is offered, or
/// [`GuiError::Renderer`] if the renderer cannot be opened.
pub fn open_renderer() -> Result<Renderer, GuiError> {
    let instance = instance_extensions()?;
    let names: Vec<&CStr> = instance.iter().map(std::convert::AsRef::as_ref).collect();
    Renderer::windowed(&names, device_extensions()).map_err(GuiError::Renderer)
}

/// The swapchain, its images, and what was built on them.
struct Chain {
    handle: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    frames: Vec<vk::Framebuffer>,
    extent: vk::Extent2D,
    format: vk::SurfaceFormatKHR,
}

/// The current frame uploaded to a device image.
struct Staged {
    image: GpuImage,
    width: u32,
    height: u32,
    format: vk::Format,
}

/// A window showing the renderer's frames, with egui over them.
pub struct Window {
    surface: vk::SurfaceKHR,
    chain: Chain,
    overlay: Overlay,
    /// Command buffer pool for the per-frame work.
    pool: vk::CommandPool,
    /// Signalled when an acquired image is available.
    acquire_fence: vk::Fence,
    /// Signalled when the recorded frame has run.
    work_fence: vk::Fence,
    /// What the window shows.
    frame: Option<Frame>,
    /// Bumped by every [`set_frame`](Self::set_frame).
    frame_id: u64,
    /// Which frame the device-side copy holds.
    staged_id: u64,
    staged: Option<Staged>,
    /// Host-side landing place for a frame's bytes.
    upload: Option<GpuBuffer>,
    upload_len: u64,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    /// egui asked for the window to close.
    close: bool,
    /// The last acquire reported a suboptimal swapchain; the next draw rebuilds it.
    suboptimal: bool,
}

impl std::fmt::Debug for Window {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Window")
            .field("extent", &self.extent())
            .field("has_frame", &self.frame.is_some())
            .field("close_requested", &self.close)
            .field("suboptimal", &self.suboptimal)
            .finish_non_exhaustive()
    }
}

/// What showing one frame reported.
#[derive(Debug)]
pub struct Drawn {
    /// Nothing was presented: the window is minimized or the swapchain was rebuilt.
    pub skipped: bool,
    /// How long until egui wants another frame; `None` when idle.
    pub repaint_after: Option<Duration>,
}

impl Window {
    /// Open a window on the renderer's device.
    ///
    /// # Errors
    ///
    /// [`GuiError::Surface`] if no surface can be created (including a missing
    /// platform extension), [`GuiError::NoPresentation`], [`GuiError::NoFormat`],
    /// or [`GuiError::Swapchain`].
    pub fn new(h: &Handles<'_>, window: &WinitWindow) -> Result<Self, GuiError> {
        let display = window.display_handle()?;
        let needed = ash_window::enumerate_required_extensions(display.as_raw())
            .map_err(GuiError::Surface)?;
        let enabled = h.instance_extensions();
        for name in needed {
            // SAFETY: `needed` holds NUL-terminated static strings.
            let name = unsafe { CStr::from_ptr(*name) };
            if !enabled.iter().any(|open| open == name) {
                return Err(GuiError::Surface(vk::Result::ERROR_EXTENSION_NOT_PRESENT));
            }
        }
        let handle = window.window_handle()?;
        // SAFETY: the platform surface extension is enabled (checked above) and the window is live.
        let surface = unsafe {
            ash_window::create_surface(h.entry, h.instance, display.as_raw(), handle.as_raw(), None)
        }?;
        let surface_ext = ash::khr::surface::Instance::new(h.entry, h.instance);
        match Self::on_surface(h, window, &surface_ext, surface) {
            Ok(window) => Ok(window),
            Err(err) => {
                // SAFETY: nothing built on the surface survived.
                unsafe { surface_ext.destroy_surface(surface, None) };
                Err(err)
            }
        }
    }

    /// Everything [`new`](Self::new) builds on `surface`; the caller destroys the surface on error.
    fn on_surface(
        h: &Handles<'_>,
        window: &WinitWindow,
        surface_ext: &ash::khr::surface::Instance,
        surface: vk::SurfaceKHR,
    ) -> Result<Self, GuiError> {
        // SAFETY: the surface, physical device and queue family are live and related.
        let presents = unsafe {
            surface_ext.get_physical_device_surface_support(h.physical, h.queue_family, surface)
        }
        .map_err(|_| GuiError::NoPresentation)?;
        if !presents {
            return Err(GuiError::NoPresentation);
        }
        let format = choose_format(surface_ext, h, surface)?;
        let overlay = Overlay::new(h, format.format)?;
        let chain = match create_chain(h, surface, extent_of(window), &overlay, format) {
            Ok(chain) => chain,
            Err(err) => {
                overlay.destroy(h);
                return Err(err);
            }
        };
        let (pool, acquire_fence, work_fence) = match pool_and_fences(h) {
            Ok(made) => made,
            Err(err) => {
                destroy_chain(h, chain);
                overlay.destroy(h);
                return Err(err);
            }
        };
        let egui_ctx = egui::Context::default();
        egui_ctx.set_visuals(visuals());
        // Cap egui's atlas at the device's image size limit.
        // SAFETY: the physical device is live.
        let limit = unsafe { h.instance.get_physical_device_properties(h.physical) }
            .limits
            .max_image_dimension2_d;
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window,
            Some(scale_of(window)),
            None,
            Some(usize::try_from(limit).unwrap_or(8192)),
        );
        Ok(Self {
            surface,
            chain,
            overlay,
            pool,
            acquire_fence,
            work_fence,
            frame: None,
            frame_id: 0,
            staged_id: u64::MAX,
            staged: None,
            upload: None,
            upload_len: 0,
            egui_ctx,
            egui_state,
            close: false,
            suboptimal: false,
        })
    }

    /// The swapchain size in physical pixels.
    #[must_use]
    pub const fn extent(&self) -> (u32, u32) {
        (self.chain.extent.width, self.chain.extent.height)
    }

    /// The egui context this window draws its interface with.
    #[must_use]
    pub const fn egui(&self) -> &egui::Context {
        &self.egui_ctx
    }

    /// Whether a frame has been set.
    #[must_use]
    pub const fn has_frame(&self) -> bool {
        self.frame.is_some()
    }

    /// The frame last passed to [`set_frame`](Self::set_frame).
    #[must_use]
    pub const fn frame(&self) -> Option<&Frame> {
        self.frame.as_ref()
    }

    /// Whether egui has asked for this window to close.
    #[must_use]
    pub const fn close_requested(&self) -> bool {
        self.close
    }

    /// Set the frame to show; the next [`draw`](Self::draw) uploads it.
    pub fn set_frame(&mut self, frame: Frame) {
        self.frame = Some(frame);
        self.frame_id = self.frame_id.wrapping_add(1);
    }

    /// Feed a window event to egui; the response says whether egui consumed it.
    pub fn on_window_event(
        &mut self,
        window: &WinitWindow,
        event: &WindowEvent,
    ) -> egui_winit::EventResponse {
        self.egui_state.on_window_event(window, event)
    }

    /// Run the egui pass `show`, draw the frame under it, and present.
    ///
    /// # Errors
    ///
    /// [`GuiError::Timeout`] if the compositor or GPU stops responding, or the
    /// errors of [`new`](Self::new) if a swapchain rebuild fails.
    pub fn draw(
        &mut self,
        h: &Handles<'_>,
        el: &ActiveEventLoop,
        window: &WinitWindow,
        show: impl FnMut(&egui::Context),
    ) -> Result<Drawn, GuiError> {
        let device = h.device;
        h.gpu().wait_idle()?;
        let swapchain = ash::khr::swapchain::Device::new(h.instance, device);

        let wanted = extent_of(window);
        if wanted.width == 0 || wanted.height == 0 {
            return Ok(Drawn { skipped: true, repaint_after: None });
        }
        if wanted != self.chain.extent {
            self.rebuild(h, wanted)?;
            return Ok(Drawn { skipped: true, repaint_after: None });
        }
        if self.suboptimal {
            self.suboptimal = false;
            self.rebuild(h, wanted)?;
            return Ok(Drawn { skipped: true, repaint_after: None });
        }

        let input = self.egui_state.take_egui_input(window);
        let mut output = self.egui_ctx.run_pass(input, show);
        let scale = output.pixels_per_point.max(f32::EPSILON);
        let points = [
            f64::from(self.chain.extent.width) as f32 / scale,
            f64::from(self.chain.extent.height) as f32 / scale,
        ];
        let primitives = self.egui_ctx.tessellate(output.shapes, scale);
        self.overlay.apply(h, &mut output.textures_delta)?;
        let mut repaint_after = None;
        for (id, viewport) in output.viewport_output {
            if id != egui::ViewportId::ROOT {
                continue;
            }
            if viewport.repaint_delay < Duration::MAX {
                repaint_after = Some(viewport.repaint_delay);
            }
            apply_viewport_commands(window, &viewport.commands, &mut self.close);
        }
        self.egui_state.handle_platform_output_with_event_loop(window, el, output.platform_output);
        self.stage_new_frame(h)?;
        let index = self.acquire(&swapchain, device)?;
        let cmd = self.begin(h)?;
        // SAFETY: `cmd` was just allocated and nothing else records into it.
        unsafe {
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo {
                    flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
                    ..Default::default()
                },
            )?;
        }
        if let Some(staged) = &self.staged {
            self.blit(h, cmd, staged.image.image(), index);
        }
        self.overlay_pass(h, cmd, index, &primitives, points, scale);
        // SAFETY: `cmd` was begun by this window and nothing else touches it.
        unsafe { device.end_command_buffer(cmd)? };
        // SAFETY: the fence is private and the command buffer was just recorded.
        unsafe {
            device.reset_fences(std::slice::from_ref(&self.work_fence))?;
            device.queue_submit(
                h.queue,
                &[vk::SubmitInfo {
                    command_buffer_count: 1,
                    p_command_buffers: std::ptr::from_ref(&cmd),
                    ..Default::default()
                }],
                self.work_fence,
            )?;
        }
        // SAFETY: the fence was submitted on this device alone.
        let done = unsafe {
            device.wait_for_fences(
                std::slice::from_ref(&self.work_fence),
                true,
                u64::try_from(FRAME_BUDGET.as_nanos()).unwrap_or(u64::MAX),
            )
        };
        // SAFETY: the work has finished or never started.
        unsafe { device.free_command_buffers(self.pool, &[cmd]) };
        match done {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT) => return Err(GuiError::Timeout(FRAME_BUDGET)),
            Err(other) => return Err(GuiError::Device(other.into())),
        }
        // SAFETY: the image has been drawn and its work has completed.
        unsafe {
            swapchain.queue_present(
                h.queue,
                &vk::PresentInfoKHR {
                    swapchain_count: 1,
                    p_swapchains: std::ptr::from_ref(&self.chain.handle),
                    p_image_indices: std::ptr::from_ref(&index),
                    ..Default::default()
                },
            )?;
        }
        Ok(Drawn { skipped: false, repaint_after })
    }

    /// Free the window's Vulkan objects. Call before the renderer is dropped.
    pub fn destroy(self, h: &Handles<'_>) {
        let device = h.device;
        let _ = h.gpu().wait_idle();
        let surface_ext = ash::khr::surface::Instance::new(h.entry, h.instance);
        if let Some(staged) = self.staged {
            h.gpu().destroy_image(staged.image);
        }
        if let Some(upload) = self.upload {
            h.gpu().destroy_buffer(upload);
        }
        destroy_chain(h, self.chain);
        // SAFETY: the device is idle and the swapchain is destroyed.
        unsafe {
            device.destroy_fence(self.acquire_fence, None);
            device.destroy_fence(self.work_fence, None);
            device.destroy_command_pool(self.pool, None);
            surface_ext.destroy_surface(self.surface, None);
        }
        self.overlay.destroy(h);
    }

    /// Wait for and take the next swapchain image.
    fn acquire(
        &mut self,
        swapchain: &ash::khr::swapchain::Device,
        device: &ash::Device,
    ) -> Result<u32, GuiError> {
        // SAFETY: the fence is private and idle.
        unsafe {
            device.reset_fences(std::slice::from_ref(&self.acquire_fence))?;
        }
        // SAFETY: the swapchain is live and only this window acquires from it.
        let (index, suboptimal) = unsafe {
            swapchain.acquire_next_image2(&vk::AcquireNextImageInfoKHR {
                swapchain: self.chain.handle,
                fence: self.acquire_fence,
                // A zero mask is invalid.
                device_mask: 1,
                ..Default::default()
            })
        }?;
        if suboptimal {
            tracing::debug!("the swapchain reports itself suboptimal; rebuilding once");
            self.suboptimal = true;
        }
        // SAFETY: the fence was handed to the acquire above.
        let waited = unsafe {
            device.wait_for_fences(
                std::slice::from_ref(&self.acquire_fence),
                true,
                u64::try_from(ACQUIRE_BUDGET.as_nanos()).unwrap_or(u64::MAX),
            )
        };
        match waited {
            Ok(()) => Ok(index),
            Err(vk::Result::TIMEOUT) => Err(GuiError::Timeout(ACQUIRE_BUDGET)),
            Err(other) => Err(GuiError::Vk(other)),
        }
    }

    /// A fresh command buffer from the window's pool.
    fn begin(&self, h: &Handles<'_>) -> Result<vk::CommandBuffer, GuiError> {
        exec::command(h, self.pool)
    }

    /// Blit the staged frame into swapchain image `index`, leaving it as a colour attachment.
    fn blit(&self, h: &Handles<'_>, cmd: vk::CommandBuffer, from: vk::Image, index: u32) {
        let device = h.device;
        let to = self.chain.images[usize::try_from(index).unwrap_or(usize::MAX)];
        let wide = i32::try_from(self.chain.extent.width).unwrap_or(i32::MAX);
        let high = i32::try_from(self.chain.extent.height).unwrap_or(i32::MAX);
        exec::image_barrier(
            device,
            cmd,
            to,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let region = vk::ImageBlit {
            src_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                layer_count: 1,
                ..Default::default()
            },
            src_offsets: [vk::Offset3D::default(), vk::Offset3D { x: wide, y: high, z: 1 }],
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                layer_count: 1,
                ..Default::default()
            },
            dst_offsets: [vk::Offset3D::default(), vk::Offset3D { x: wide, y: high, z: 1 }],
        };
        // SAFETY: both images are live and in the layouts named.
        unsafe {
            device.cmd_blit_image(
                cmd,
                from,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                to,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
                // Equal sizes copy exactly; only a scale change resamples.
                vk::Filter::LINEAR,
            );
        }
        exec::image_barrier(
            device,
            cmd,
            to,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        );
    }

    /// Upload the frame if it changed since the last upload.
    fn stage_new_frame(&mut self, h: &Handles<'_>) -> Result<(), GuiError> {
        if self.frame_id == self.staged_id {
            return Ok(());
        }
        let Some(frame) = self.frame.as_ref() else { return Ok(()) };
        stage(
            h,
            self.pool,
            frame,
            self.chain.format.format,
            &mut self.upload,
            &mut self.upload_len,
            &mut self.staged,
        )?;
        self.staged_id = self.frame_id;
        Ok(())
    }

    /// Draw egui over the blitted frame and leave the image ready to present.
    fn overlay_pass(
        &mut self,
        h: &Handles<'_>,
        cmd: vk::CommandBuffer,
        index: u32,
        primitives: &[egui::epaint::ClippedPrimitive],
        points: [f32; 2],
        scale: f32,
    ) {
        let device = h.device;
        let framebuffer = self.chain.frames[usize::try_from(index).unwrap_or(usize::MAX)];
        // SAFETY: the framebuffer matches the render pass and the image layout.
        unsafe {
            device.cmd_begin_render_pass(
                cmd,
                &vk::RenderPassBeginInfo {
                    render_pass: self.overlay.render_pass(),
                    framebuffer,
                    render_area: vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent: self.chain.extent,
                    },
                    ..Default::default()
                },
                vk::SubpassContents::INLINE,
            );
        }
        let pixels = [self.chain.extent.width, self.chain.extent.height];
        if let Err(err) = self.overlay.draw(h, cmd, primitives, points, pixels, scale) {
            tracing::warn!(%err, "the interface could not be drawn; the frame is shown without it");
        }
        // SAFETY: the pass begun above.
        unsafe { device.cmd_end_render_pass(cmd) };
    }

    /// Throw away the current swapchain and build one for `extent`.
    fn rebuild(&mut self, h: &Handles<'_>, extent: vk::Extent2D) -> Result<(), GuiError> {
        let format = self.chain.format;
        destroy_chain(h, std::mem::replace(&mut self.chain, Chain::empty()));
        self.chain = create_chain(h, self.surface, extent, &self.overlay, format)?;
        // Force a fresh upload into the new swapchain's format.
        self.staged_id = u64::MAX;
        Ok(())
    }
}

/// The window's command pool and its acquire and work fences.
fn pool_and_fences(h: &Handles<'_>) -> Result<(vk::CommandPool, vk::Fence, vk::Fence), GuiError> {
    let device = h.device;
    let mut undo = Unwind::new();
    // SAFETY: the device and queue family are live.
    let pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo {
                queue_family_index: h.queue_family,
                flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                ..Default::default()
            },
            None,
        )
    }?;
    // SAFETY (both undo steps): the object was just created and nothing uses it.
    undo.push(move || unsafe { device.destroy_command_pool(pool, None) });
    // SAFETY: private fences, each waited on and reset by this window alone.
    let acquire_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
    undo.push(move || unsafe { device.destroy_fence(acquire_fence, None) });
    // SAFETY: as above.
    let work_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
    undo.disarm();
    Ok((pool, acquire_fence, work_fence))
}

/// Upload `frame` into a device image of its size, reusing buffers where possible.
fn stage(
    h: &Handles<'_>,
    pool: vk::CommandPool,
    frame: &Frame,
    format: vk::Format,
    upload_slot: &mut Option<GpuBuffer>,
    upload_len: &mut u64,
    staged_slot: &mut Option<Staged>,
) -> Result<(), GuiError> {
    let device = h.device;
    let bytes = u64::try_from(frame.pixels.len()).unwrap_or(u64::MAX);
    if *upload_len < bytes {
        if let Some(old) = upload_slot.take() {
            h.gpu().destroy_buffer(old);
        }
        *upload_len = 0;
    }
    if upload_slot.is_none() {
        *upload_slot = Some(exec::host_buffer(h, bytes, vk::BufferUsageFlags::TRANSFER_SRC)?);
        *upload_len = bytes;
    }
    let Some(upload) = upload_slot.as_ref() else {
        return Err(GuiError::NoHandle("upload buffer"));
    };
    // SAFETY: host-coherent memory at least `bytes` long, and the device is idle.
    unsafe {
        let mapped = device.map_memory(upload.memory(), 0, bytes, vk::MemoryMapFlags::empty())?;
        let target = std::slice::from_raw_parts_mut(mapped.cast::<u8>(), frame.pixels.len());
        place(target, &frame.pixels, swaps_red_blue(format));
        device.unmap_memory(upload.memory());
    }
    let (width, height) = (frame.width.max(1), frame.height.max(1));
    let staged = match staged_slot.take() {
        Some(staged)
            if staged.width == width && staged.height == height && staged.format == format =>
        {
            staged
        }
        stale => {
            if let Some(old) = stale {
                h.gpu().destroy_image(old.image);
            }
            Staged {
                image: h.gpu().create_image(
                    vk::Extent3D { width, height, depth: 1 },
                    format,
                    vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
                )?,
                width,
                height,
                format,
            }
        }
    };
    let image = staged.image.image();
    let copied = exec::run(h, pool, |device, cmd| {
        exec::image_barrier(
            device,
            cmd,
            image,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
            // Every texel is overwritten, so the old contents are discarded.
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        // SAFETY: the upload buffer holds the whole image.
        unsafe {
            device.cmd_copy_buffer_to_image(
                cmd,
                upload.buffer(),
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::BufferImageCopy {
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        layer_count: 1,
                        ..Default::default()
                    },
                    image_extent: vk::Extent3D { width, height, depth: 1 },
                    ..Default::default()
                }],
            );
        }
        exec::image_barrier(
            device,
            cmd,
            image,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::TRANSFER_READ,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
    });
    if let Err(err) = copied {
        h.gpu().destroy_image(staged.image);
        return Err(err);
    }
    *staged_slot = Some(staged);
    Ok(())
}

/// The window's scale factor as `f32`.
fn scale_of(window: &WinitWindow) -> f32 {
    window.scale_factor() as f32
}

/// The window's inner size, at least 1x1.
fn extent_of(window: &WinitWindow) -> vk::Extent2D {
    let size = window.inner_size();
    vk::Extent2D { width: size.width.max(1), height: size.height.max(1) }
}

/// Dark theme with translucent panels.
fn visuals() -> egui::Visuals {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = egui::Color32::from_black_alpha(200);
    visuals.panel_fill = egui::Color32::from_black_alpha(200);
    visuals.extreme_bg_color = egui::Color32::from_black_alpha(255);
    visuals
}

/// Apply egui's title, resize and close commands; others are ignored.
fn apply_viewport_commands(
    window: &WinitWindow,
    commands: &[egui::ViewportCommand],
    close: &mut bool,
) {
    for command in commands {
        match command {
            egui::ViewportCommand::Title(title) => window.set_title(title),
            egui::ViewportCommand::InnerSize(size) => {
                // The actual size arrives later as a resize event.
                if window.request_inner_size(winit::dpi::LogicalSize::new(size.x, size.y)).is_none()
                {
                    tracing::debug!(%size, "the window could not be resized as asked");
                }
            }
            egui::ViewportCommand::Close => *close = true,
            _ => {}
        }
    }
}

/// Pick the image format to show frames in.
fn choose_format(
    surface_ext: &ash::khr::surface::Instance,
    h: &Handles<'_>,
    surface: vk::SurfaceKHR,
) -> Result<vk::SurfaceFormatKHR, GuiError> {
    // SAFETY: the surface and physical device are live and related.
    let offered = unsafe { surface_ext.get_physical_device_surface_formats(h.physical, surface) }?;
    // X11 surfaces usually offer only the blue-first format.
    for wanted in [FRAME_FORMAT, BLUE_FIRST] {
        if let Some(format) = offered.iter().find(|format| format.format == wanted) {
            return Ok(*format);
        }
    }
    let names: Vec<String> = offered
        .iter()
        .map(|offered| match offered.format {
            FRAME_FORMAT => "R8G8B8A8_UNORM".to_owned(),
            BLUE_FIRST => "B8G8R8A8_UNORM".to_owned(),
            other => format!("format {}", other.as_raw()),
        })
        .collect();
    tracing::debug!(?names, "the window's surface offers no format a frame can be shown in");
    Err(GuiError::NoFormat)
}

/// Blue-first swapchain format, common on X11.
const BLUE_FIRST: vk::Format = vk::Format::B8G8R8A8_UNORM;

/// Whether frames must be converted to blue-first order for `format`.
fn swaps_red_blue(format: vk::Format) -> bool {
    format == BLUE_FIRST
}

/// Copy frame bytes into `target`, swapping red and blue if asked.
fn place(target: &mut [u8], source: &[u8], swap_red_blue: bool) {
    if !swap_red_blue {
        let room = target.len().min(source.len());
        target[..room].copy_from_slice(&source[..room]);
        return;
    }
    for (here, pixel) in target.chunks_exact_mut(4).zip(source.chunks_exact(4)) {
        here.copy_from_slice(&[pixel[2], pixel[1], pixel[0], pixel[3]]);
    }
}

/// Build a swapchain for `extent` and the framebuffers the overlay draws into.
fn create_chain(
    h: &Handles<'_>,
    surface: vk::SurfaceKHR,
    extent: vk::Extent2D,
    overlay: &Overlay,
    format: vk::SurfaceFormatKHR,
) -> Result<Chain, GuiError> {
    let surface_ext = ash::khr::surface::Instance::new(h.entry, h.instance);
    let swapchain_ext = ash::khr::swapchain::Device::new(h.instance, h.device);
    // SAFETY: surface, physical device, and queue family are live and related.
    let caps =
        unsafe { surface_ext.get_physical_device_surface_capabilities(h.physical, surface) }?;
    let usage = caps.supported_usage_flags
        & (vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST);
    if !usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        || !usage.contains(vk::ImageUsageFlags::TRANSFER_DST)
    {
        return Err(GuiError::Swapchain(vk::Result::ERROR_INCOMPATIBLE_DRIVER));
    }
    // `u32::MAX` means the surface size follows the swapchain.
    let extent = if caps.current_extent.width == u32::MAX {
        vk::Extent2D {
            width: extent.width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: extent.height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        }
    } else {
        caps.current_extent
    };
    // A `max_image_count` of zero means no upper limit.
    let minimum = caps.min_image_count.max(2);
    let count = match caps.max_image_count {
        0 => minimum,
        max => minimum.min(max),
    };
    let info = vk::SwapchainCreateInfoKHR {
        surface,
        min_image_count: count,
        image_format: format.format,
        image_color_space: format.color_space,
        image_extent: extent,
        image_array_layers: 1,
        image_usage: usage,
        pre_transform: caps.current_transform,
        composite_alpha: choose_composite_alpha(caps.supported_composite_alpha)?,
        // `present_mode` defaults to FIFO (vsync), which every driver supports.
        clipped: vk::TRUE,
        ..Default::default()
    };
    // SAFETY: the format and extent came from the surface's own capabilities.
    let handle =
        unsafe { swapchain_ext.create_swapchain(&info, None) }.map_err(GuiError::Swapchain)?;
    let mut chain =
        Chain { handle, images: Vec::new(), views: Vec::new(), frames: Vec::new(), extent, format };
    match fill_chain(h, &swapchain_ext, &mut chain, overlay.render_pass()) {
        Ok(()) => Ok(chain),
        Err(err) => {
            destroy_chain(h, chain);
            Err(err)
        }
    }
}

/// Fetch the swapchain's images and build a view and framebuffer for each.
///
/// On error `chain` holds whatever was built, for [`destroy_chain`].
fn fill_chain(
    h: &Handles<'_>,
    swapchain_ext: &ash::khr::swapchain::Device,
    chain: &mut Chain,
    render_pass: vk::RenderPass,
) -> Result<(), GuiError> {
    // SAFETY: the swapchain was just created and is live.
    chain.images = unsafe { swapchain_ext.get_swapchain_images(chain.handle)? };
    for image in &chain.images {
        chain.views.push(create_view(h, *image, chain.format.format)?);
    }
    for view in &chain.views {
        chain.frames.push(create_framebuffer(h, *view, render_pass, chain.extent)?);
    }
    Ok(())
}

/// Pick a supported composite alpha mode, preferring opaque.
fn choose_composite_alpha(
    supported: vk::CompositeAlphaFlagsKHR,
) -> Result<vk::CompositeAlphaFlagsKHR, GuiError> {
    for wanted in [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::INHERIT,
    ] {
        if supported.contains(wanted) {
            return Ok(wanted);
        }
    }
    tracing::debug!(?supported, "the window's surface supports no way of compositing a frame");
    Err(GuiError::Swapchain(vk::Result::ERROR_INCOMPATIBLE_DRIVER))
}

/// A colour view of one swapchain image.
fn create_view(
    h: &Handles<'_>,
    image: vk::Image,
    format: vk::Format,
) -> Result<vk::ImageView, GuiError> {
    // SAFETY: the image is a live swapchain image of this format.
    let view = unsafe {
        h.device.create_image_view(
            &vk::ImageViewCreateInfo {
                image,
                view_type: vk::ImageViewType::TYPE_2D,
                format,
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
    Ok(view)
}

/// A framebuffer on `view` for the overlay's pass.
fn create_framebuffer(
    h: &Handles<'_>,
    view: vk::ImageView,
    render_pass: vk::RenderPass,
    extent: vk::Extent2D,
) -> Result<vk::Framebuffer, GuiError> {
    let attachments = [view];
    // SAFETY: the view is live and matches the pass's single attachment.
    let frame = unsafe {
        h.device.create_framebuffer(
            &vk::FramebufferCreateInfo {
                render_pass,
                attachment_count: attachments.len() as u32,
                p_attachments: attachments.as_ptr(),
                width: extent.width,
                height: extent.height,
                layers: 1,
                ..Default::default()
            },
            None,
        )
    }?;
    Ok(frame)
}

/// Destroy a swapchain and its views and framebuffers; the device must be idle.
fn destroy_chain(h: &Handles<'_>, chain: Chain) {
    let swapchain_ext = ash::khr::swapchain::Device::new(h.instance, h.device);
    // SAFETY: the device is idle; views go before the swapchain that owns their images.
    unsafe {
        for frame in chain.frames {
            h.device.destroy_framebuffer(frame, None);
        }
        for view in chain.views {
            h.device.destroy_image_view(view, None);
        }
        swapchain_ext.destroy_swapchain(chain.handle, None);
    }
}

impl Chain {
    /// A placeholder chain used during a rebuild.
    const fn empty() -> Self {
        Self {
            handle: vk::SwapchainKHR::null(),
            images: Vec::new(),
            views: Vec::new(),
            frames: Vec::new(),
            extent: vk::Extent2D { width: 1, height: 1 },
            format: vk::SurfaceFormatKHR {
                format: FRAME_FORMAT,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{choose_composite_alpha, place, swaps_red_blue, BLUE_FIRST, FRAME_FORMAT};
    use ash::vk;

    #[test]
    fn a_surface_is_asked_for_compositing_it_offers() {
        let opaque_only = vk::CompositeAlphaFlagsKHR::OPAQUE;
        assert_eq!(
            choose_composite_alpha(opaque_only).expect("opaque is offered"),
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            "a surface offering only opaque was asked to inherit"
        );
        let compositor =
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED | vk::CompositeAlphaFlagsKHR::INHERIT;
        assert_eq!(
            choose_composite_alpha(compositor).expect("a premultiplied surface is offered"),
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            "an opaque frame was put behind a compositor without multiplying it"
        );
        assert_eq!(
            choose_composite_alpha(vk::CompositeAlphaFlagsKHR::INHERIT)
                .expect("inherit is the one form some surfaces offer"),
            vk::CompositeAlphaFlagsKHR::INHERIT,
            "the one form some surfaces offer was refused"
        );
        assert!(
            choose_composite_alpha(vk::CompositeAlphaFlagsKHR::empty()).is_err(),
            "a surface that supports nothing was accepted anyway"
        );
    }

    #[test]
    fn a_frame_lands_in_the_order_the_window_shows_it() {
        let source = [210u8, 40, 20, 255, 7, 8, 9, 128];
        let both_ways = |swap: bool| {
            let mut target = [0u8; 8];
            place(&mut target, &source, swap);
            target
        };
        assert_eq!(
            both_ways(swaps_red_blue(FRAME_FORMAT)),
            source,
            "a red-first window was given its channels exchanged"
        );
        assert_eq!(
            both_ways(swaps_red_blue(BLUE_FIRST)),
            [20, 40, 210, 255, 9, 8, 7, 128],
            "a blue-first window was given red where it reads blue"
        );
    }

    #[test]
    fn a_short_frame_does_not_write_past_the_buffer() {
        // The upload buffer is often longer than the frame.
        let mut target = [5u8; 8];
        place(&mut target, &[1, 2, 3, 4], false);
        assert_eq!(target, [1, 2, 3, 4, 5, 5, 5, 5], "the tail was overwritten");
    }
}
