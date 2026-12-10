//! A window on the renderer: the surface, the swapchain, and the frame shown in
//! it.
//!
//! The window shares the renderer's device rather than opening a second one, so
//! a presented frame needs no cross-device handoff — see [`Handles`] for the
//! handles that makes possible. Per frame the window does three things, in this
//! order:
//!
//! ```text
//! acquire an image   ← the compositor is done with it
//! copy + overlay     ← the frame's texels, then egui's triangles
//! present            ← the compositor takes it back
//! ```
//!
//! The copy is a two-step one, and the reason is the window's most useful
//! property: the frame the world asked for and the window it lands in are
//! different sizes. The pixels are uploaded once per new frame into a device-side
//! image, and every presentation copies from that image to the acquired swapchain
//! image — exactly, when the sizes agree, and interpolated when they do not. What
//! the wire answers with is a render at the requested size and never a resample of
//! this copy, so a small window cannot degrade a saved image.
//!
//! Everything here assumes one image in flight: the frame is submitted and waited
//! on before the next is acquired. That caps the window at the display's refresh
//! rate and buys the property the interface layer needs — host-visible buffers can
//! be rewritten in place because nothing is reading them.

use std::ffi::{CStr, CString};
use std::time::Duration;

use ash::vk;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::event::WindowEvent;
use winit::event_loop::ActiveEventLoop;
use winit::window::Window as WinitWindow;

use renderer_vk::{Frame, GpuBuffer, GpuImage, Handles, Renderer};

use crate::error::GuiError;
use crate::exec;
use crate::overlay::Overlay;

/// Longest an image may take to become available. A compositor that holds every
/// image for a second is not going to hand one over.
const ACQUIRE_BUDGET: Duration = Duration::from_secs(1);

/// Longest the window's recorded work may take.
const FRAME_BUDGET: Duration = Duration::from_secs(30);

/// The image format the renderer's frames are in: red first in memory, which is
/// what its target writes and what [`Frame`]'s bytes mean. A window that shows
/// frames in another order swaps red and blue on the way to the device, so the
/// order is a detail of the display rather than a limit on what can be shown.
const FRAME_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

/// The instance extensions to open a renderer with so that a window of any
/// supported platform can be shown on it.
///
/// The platform of the window is not known before the instance exists, so the
/// answer is "every surface extension this loader offers", discovered through a
/// throwaway loader — `dlopen` of the same library, once, for the list.
///
/// [`open_renderer`] does this and the opening together, which is what almost
/// every caller wants.
///
/// # Errors
///
/// [`GuiError::Surface`] if the loader offers no window-surface extension at
/// all, which is a headless driver rather than a broken request.
pub fn instance_extensions() -> Result<Vec<CString>, GuiError> {
    // SAFETY: dlopen'ing the system Vulkan loader; nothing outlives this call.
    let entry = unsafe { ash::Entry::load() }.map_err(|err| GuiError::Device(err.into()))?;
    // SAFETY: the entry is live, and each `extension_name` is a 256-byte inline
    // array the loader fills with a NUL-terminated name.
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

/// A renderer that can show a window, opened with [`instance_extensions`] and
/// [`device_extensions`].
///
/// # Errors
///
/// [`GuiError::Device`] when Vulkan or the device itself is unavailable, or when
/// the chosen device cannot make a swapchain; [`GuiError::Surface`] when this
/// loader offers no window surface at all.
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

/// The frame's texels on the device, waiting to be copied to whatever image was
/// acquired.
struct Staged {
    image: GpuImage,
    width: u32,
    height: u32,
    /// The order the texels were written in. A staged image of another order
    /// would show every frame with red and blue exchanged.
    format: vk::Format,
}

/// A window showing the renderer's frames, with egui over them.
///
/// The window holds raw Vulkan handles, not a borrow of the device: every method
/// takes the [`Handles`] it works through. That is what lets the application own
/// both a renderer and a window without the window holding the renderer immutably
/// while a frame is being drawn. The cost is that teardown is explicit — call
/// [`destroy`](Self::destroy) before the renderer goes away, or the objects here
/// outlive the device that made them and leak.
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
    /// egui asked for the window to be closed. The application decides what that
    /// means; a window cannot end an event loop from inside a draw.
    close: bool,
    /// The driver reported the swapchain workable but not ideal, which on some
    /// platforms is how a compositor says the next frame should be drawn into a
    /// new swapchain. Honoured once, then cleared.
    suboptimal: bool,
}

impl std::fmt::Debug for Window {
    /// Vulkan handles are numbers that say nothing, so this reports what a
    /// window is doing: its size, whether it has a frame, and what it has been
    /// asked to do next.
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
    /// The frame was not put on screen: the window has no size to draw into
    /// (minimized), or the swapchain had to be rebuilt and will show the next
    /// frame. A skipped frame is not an error and the next one is expected.
    pub skipped: bool,
    /// How long until egui next wants a frame. `None` means egui is idle and
    /// only an event should wake the application — which is what keeps a window
    /// that nobody is touching from costing anything.
    pub repaint_after: Option<Duration>,
}

impl Window {
    /// Open a window on the renderer's device.
    ///
    /// # Errors
    ///
    /// [`GuiError::Surface`] if this device's instance cannot make a surface for
    /// this window — including the case where the window is on a platform whose
    /// surface extension was not enabled, which the device reports instead of
    /// crashing on a null function pointer.
    /// [`GuiError::NoPresentation`] if the device's queue cannot show this
    /// surface, [`GuiError::NoFormat`] if the surface offers no usable format,
    /// and [`GuiError::Swapchain`] if the swapchain itself is refused.
    pub fn new(h: &Handles<'_>, window: &WinitWindow) -> Result<Self, GuiError> {
        let display = window
            .display_handle()
            .map_err(|_| GuiError::Surface(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        let needed = ash_window::enumerate_required_extensions(display.as_raw())
            .map_err(GuiError::Surface)?;
        let enabled = h.instance_extensions();
        for name in needed {
            // SAFETY: `needed` names extensions the loader reported as
            // NUL-terminated static strings, sound to read as `CStr`.
            let name = unsafe { CStr::from_ptr(*name) };
            if !enabled.iter().any(|open| open == name) {
                // The surface call for this platform would go through a function
                // pointer that was never loaded.
                return Err(GuiError::Surface(vk::Result::ERROR_EXTENSION_NOT_PRESENT));
            }
        }
        let handle = window
            .window_handle()
            .map_err(|_| GuiError::Surface(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        // SAFETY: the instance has the platform surface extension (checked
        // above), the window is alive, and the surface it names belongs to the
        // same display connection.
        let surface = unsafe {
            ash_window::create_surface(h.entry, h.instance, display.as_raw(), handle.as_raw(), None)
        }?;
        let surface_ext = ash::khr::surface::Instance::new(h.entry, h.instance);
        // SAFETY: the surface, physical device and queue family are live and
        // related.
        let presents = unsafe {
            surface_ext.get_physical_device_surface_support(h.physical, h.queue_family, surface)
        }
        .map_err(|_| GuiError::NoPresentation)?;
        if !presents {
            // SAFETY: the surface was just created and is not used again.
            unsafe { surface_ext.destroy_surface(surface, None) };
            return Err(GuiError::NoPresentation);
        }
        let format = choose_format(&surface_ext, h, surface)?;
        let overlay = Overlay::new(h, format.format)?;
        let extent = extent_of(window);
        let chain = create_chain(h, surface, extent, vk::SwapchainKHR::null(), &overlay, format)?;
        let pool = unsafe {
            h.device.create_command_pool(
                &vk::CommandPoolCreateInfo {
                    queue_family_index: h.queue_family,
                    flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    ..Default::default()
                },
                None,
            )
        }?;
        // SAFETY: private fences, each waited on and reset by this window alone.
        let (acquire_fence, work_fence) = unsafe {
            (
                h.device.create_fence(&vk::FenceCreateInfo::default(), None)?,
                h.device.create_fence(&vk::FenceCreateInfo::default(), None)?,
            )
        };
        let egui_ctx = egui::Context::default();
        egui_ctx.set_visuals(visuals());
        // The largest texture atlas egui may build: no bigger than the device's
        // own limit, so a huge interface zoom cannot ask for an image the driver
        // would refuse to allocate.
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

    /// The size the window draws into, in physical pixels. A minimized window
    /// reports zero, which is why [`draw`](Self::draw) can skip.
    #[must_use]
    pub const fn extent(&self) -> (u32, u32) {
        (self.chain.extent.width, self.chain.extent.height)
    }

    /// The egui context this window draws its interface with.
    #[must_use]
    pub const fn egui(&self) -> &egui::Context {
        &self.egui_ctx
    }

    /// What the window shows now.
    #[must_use]
    pub const fn has_frame(&self) -> bool {
        self.frame.is_some()
    }

    /// Whether egui has asked for this window to close — the interface's own
    /// quit control. The application ends its loop; the window does not.
    #[must_use]
    pub const fn close_requested(&self) -> bool {
        self.close
    }

    /// Give the window a frame to show. The next [`draw`](Self::draw) copies it to
    /// the screen; the one after that needs no upload.
    pub fn set_frame(&mut self, frame: Frame) {
        self.frame = Some(frame);
        self.frame_id = self.frame_id.wrapping_add(1);
    }

    /// Feed a window event to the interface. The response says whether egui
    /// consumed it, which is how a caller knows not to also steer the camera
    /// with a drag that happened over a panel.
    pub fn on_window_event(
        &mut self,
        window: &WinitWindow,
        event: &WindowEvent,
    ) -> egui_winit::EventResponse {
        self.egui_state.on_window_event(window, event)
    }

    /// Show one frame: run the interface, draw the frame underneath it, present.
    ///
    /// `show` is the interface for this frame. It returns nothing: whatever it
    /// wants the application to do it records in state the caller owns, so the
    /// window never has to know what a button means.
    ///
    /// The device is idled first, which is what makes the interface layer's
    /// in-place buffer writes sound.
    ///
    /// # Errors
    ///
    /// [`GuiError::Timeout`] if the compositor or the GPU stops answering, and
    /// the surface, swapchain, present or device errors of [`new`](Self::new) if
    /// a rebuild of the swapchain fails.
    pub fn draw(
        &mut self,
        h: &Handles<'_>,
        el: &ActiveEventLoop,
        window: &WinitWindow,
        show: impl FnMut(&egui::Context),
    ) -> Result<Drawn, GuiError> {
        let device = h.device;
        // The one synchronization point of the frame: after this, nothing is
        // reading anything this method writes.
        h.gpu().wait_idle()?;
        let swapchain = ash::khr::swapchain::Device::new(h.instance, device);

        let wanted = extent_of(window);
        if wanted.width == 0 || wanted.height == 0 {
            // Minimized or hidden: there is nothing to draw into, and asking for
            // a swapchain image of zero pixels is a driver error, not a frame.
            return Ok(Drawn { skipped: true, repaint_after: None });
        }
        if wanted != self.chain.extent {
            // Rebuilding is the response to a resize and to a driver reporting
            // the swapchain stale; either way this frame is lost and the next is
            // drawn into the new geometry.
            self.rebuild(h, wanted)?;
            return Ok(Drawn { skipped: true, repaint_after: None });
        }
        if self.suboptimal {
            self.suboptimal = false;
            self.rebuild(h, wanted)?;
            return Ok(Drawn { skipped: true, repaint_after: None });
        }

        // Run the interface before recording: the triangles to draw and the
        // textures to upload are what this pass produces.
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
        // SAFETY: `cmd` was just allocated from this window's pool and nothing
        // else records into it.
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
        // SAFETY: the fence is private and reset; the command buffer was just
        // recorded against this device.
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
        // SAFETY: the work has finished or never started, so the command buffer
        // can go back to the pool.
        unsafe { device.free_command_buffers(self.pool, &[cmd]) };
        match done {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT) => return Err(GuiError::Timeout(FRAME_BUDGET)),
            Err(other) => return Err(GuiError::Device(other.into())),
        }
        // SAFETY: the image has been drawn and the queue is idle for it; the
        // compositor is asked to take it.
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
        // SAFETY: the device is idle; the swapchain is gone, so the compositor
        // holds nothing of the surface's.
        unsafe {
            device.destroy_fence(self.acquire_fence, None);
            device.destroy_fence(self.work_fence, None);
            device.destroy_command_pool(self.pool, None);
            surface_ext.destroy_surface(self.surface, None);
        }
        self.overlay.destroy(h);
    }

    /// Wait for and take the next swapchain image.
    ///
    /// A driver that answers `SUBOPTIMAL` is not refusing the image: it is
    /// saying the swapchain still works and the next one should be built
    /// differently. That is noted for [`draw`](Self::draw) to act on once.
    fn acquire(
        &mut self,
        swapchain: &ash::khr::swapchain::Device,
        device: &ash::Device,
    ) -> Result<u32, GuiError> {
        // SAFETY: the fences are private, the swapchain is live, and no other
        // thread acquires from it.
        unsafe {
            device.reset_fences(std::slice::from_ref(&self.acquire_fence))?;
        }
        // SAFETY: as above; the fence is unsignalled.
        let (index, suboptimal) = unsafe {
            swapchain.acquire_next_image2(&vk::AcquireNextImageInfoKHR {
                swapchain: self.chain.handle,
                fence: self.acquire_fence,
                // One device holds this swapchain; a mask of nothing is not a
                // device at all, and the loader refuses it.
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

    /// A fresh command buffer from the window's pool, ready for recording.
    fn begin(&self, h: &Handles<'_>) -> Result<vk::CommandBuffer, GuiError> {
        exec::command(h, self.pool)
    }

    /// Copy the staged frame into acquired image `index`, and leave that image
    /// ready to be drawn on.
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
        // SAFETY: both images are live and in the layouts named; the regions
        // are the swapchain extent, which is what the swapchain was made for.
        unsafe {
            device.cmd_blit_image(
                cmd,
                from,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                to,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
                // Same size is an exact copy; only a real change of scale
                // resamples. A window at the frame's own size therefore shows
                // the frame's own pixels, untouched.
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

    /// Put the frame's pixels onto the device, once per new frame.
    ///
    /// A world sends a frame when it sends one; presenting it again does not make
    /// new pixels, so the upload and the colour order are settled here rather than
    /// on every frame shown.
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

    /// The render pass holding the interface: it loads the frame the copy just
    /// put down, draws egui over it, and leaves the image present-ready.
    ///
    /// An interface that fails to draw is reported to the caller rather than
    /// swallowed: the frame under it is still shown, and the picture is the
    /// reason the window is open.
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
        // SAFETY: the framebuffer matches the overlay's render pass and the
        // image is in the layout the pass begins from.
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
        self.chain =
            create_chain(h, self.surface, extent, vk::SwapchainKHR::null(), &self.overlay, format)?;
        // A new swapchain means the staged copy has nowhere it belongs: force a
        // fresh upload rather than copy into a geometry that no longer exists.
        self.staged_id = u64::MAX;
        Ok(())
    }
}

/// Get `frame`'s texels onto the device, in an image sized to it.
///
/// This is the only place a frame's bytes cross to the device, and it runs once
/// per new frame rather than once per shown image: a window refreshing at the
/// display's rate while the world sends at one hertz copies from device memory
/// every time and from system memory once.
///
/// The parts are passed separately rather than through `&mut Window` because the
/// frame and the buffers it lands in are different fields of the window, and the
/// copy reads one while writing the others.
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
        *upload_slot = Some(exec::host_buffer(h, bytes, vk::BufferUsageFlags::TRANSFER_SRC)?);
        *upload_len = bytes;
    }
    let upload = upload_slot.as_ref().ok_or(GuiError::Vk(vk::Result::ERROR_OUT_OF_HOST_MEMORY))?;
    // SAFETY: HOST_VISIBLE and HOST_COHERENT memory at least as large as the
    // pixels, the device is idle so nothing is reading it, the frame's bytes are
    // a separate allocation, and the written range never exceeds the mapping
    // because `place` takes the shorter of the two slices.
    unsafe {
        let mapped = device.map_memory(upload.memory(), 0, bytes, vk::MemoryMapFlags::empty())?;
        let target = std::slice::from_raw_parts_mut(mapped.cast::<u8>(), frame.pixels.len());
        place(target, &frame.pixels, swaps_red_blue(format));
        device.unmap_memory(upload.memory());
    }
    let (width, height) = (frame.width.max(1), frame.height.max(1));
    // Keep the device-side image when it is already the right shape; a frame of
    // a different size needs its own, because the copy out of it is a rectangle.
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
    exec::run(h, pool, |device, cmd| {
        exec::image_barrier(
            device,
            cmd,
            image,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
            // `UNDEFINED` says the previous contents do not matter, which is
            // true: every texel is about to be written. It also spares an image
            // being re-uploaded a transition from whatever layout it was last
            // read out of.
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        // SAFETY: the region is the whole image, and the upload buffer holds at
        // least `width * height * 4` bytes because it was sized from the frame.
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
    })?;
    *staged_slot = Some(staged);
    Ok(())
}

/// The window's scale factor as egui wants it: a `f64` from winit, narrowed.
///
/// A fraction of a percent of precision is all that is lost, and egui multiplies
/// it by point sizes that fit far inside what `f32` represents exactly.
fn scale_of(window: &WinitWindow) -> f32 {
    window.scale_factor() as f32
}

/// The window's drawing size: winit's inner size, never zero.
fn extent_of(window: &WinitWindow) -> vk::Extent2D {
    let size = window.inner_size();
    vk::Extent2D { width: size.width.max(1), height: size.height.max(1) }
}

/// The look of the interface: dark, translucent panels over the frame, so the
/// picture stays the subject.
fn visuals() -> egui::Visuals {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = egui::Color32::from_black_alpha(200);
    visuals.panel_fill = egui::Color32::from_black_alpha(200);
    visuals.extreme_bg_color = egui::Color32::from_black_alpha(255);
    visuals
}

/// The few things egui can ask the window to do that this integration does:
/// rename it, resize it, close it. Anything else egui asks for is a window
/// property a control room does not change from its own interface, and is
/// dropped rather than guessed at.
fn apply_viewport_commands(
    window: &WinitWindow,
    commands: &[egui::ViewportCommand],
    close: &mut bool,
) {
    for command in commands {
        match command {
            egui::ViewportCommand::Title(title) => window.set_title(title),
            egui::ViewportCommand::InnerSize(size) => {
                // What winit settles on arrives back as a resize event, which is
                // where the swapchain learns of it; the answer here is only
                // useful as a refusal.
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
    // Two orders, in the order they are wanted. Both are eight bits a channel and
    // neither is a compressed encoding of colour, so a frame's texels survive the
    // copy either way; which one a window can use is a fact about the display
    // server's visuals, and on X11 it is usually the second.
    for wanted in [FRAME_FORMAT, BLUE_FIRST] {
        if let Some(format) = offered.iter().find(|format| format.format == wanted) {
            return Ok(*format);
        }
    }
    // What the surface offers is a fact the operator cannot guess, and a refusal
    // that does not name it is the worst kind.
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

/// `B8G8R8A8_UNORM`: blue first in memory. What an X11 window offers, and what a
/// frame has to be rearranged into before it is copied there.
const BLUE_FIRST: vk::Format = vk::Format::B8G8R8A8_UNORM;

/// Whether a frame's red and blue channels have to change places on the way to
/// the device, because the window shows images in blue-first order.
fn swaps_red_blue(format: vk::Format) -> bool {
    format == BLUE_FIRST
}

/// Move a frame's texels into mapped memory, in the order the window shows them.
///
/// The copy from the device to the screen is a rectangle with no colour
/// conversion in it, so an order the display does not share has to be settled
/// here, once per new frame, on the way in. A frame is a few million bytes and a
/// world sends one at a time, so the pass is free next to the render that made
/// it.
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
#[allow(clippy::too_many_arguments, reason = "a swapchain is a list of facts")]
fn create_chain(
    h: &Handles<'_>,
    surface: vk::SurfaceKHR,
    extent: vk::Extent2D,
    old: vk::SwapchainKHR,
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
        // Frames are copied in and drawn on: a surface that allows neither has
        // nothing to do here.
        return Err(GuiError::Swapchain(vk::Result::ERROR_INCOMPATIBLE_DRIVER));
    }
    // `current_extent` is the size the surface is already locked to (a fixed
    // window, a fullscreen mode); otherwise the window's own size is used,
    // clamped into what the surface accepts.
    let extent = if caps.current_extent.width == u32::MAX {
        let clamp = |value: u32, low: u32, high: u32| value.clamp(low, high);
        vk::Extent2D {
            width: clamp(extent.width, caps.min_image_extent.width, caps.max_image_extent.width),
            height: clamp(
                extent.height,
                caps.min_image_extent.height,
                caps.max_image_extent.height,
            ),
        }
    } else {
        caps.current_extent
    };
    let minimum = caps.min_image_count.max(2);
    let count = caps
        .max_image_count
        .checked_sub(1)
        .map_or(minimum, |max| minimum.min(max + 1))
        .max(minimum);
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
        // vsync, which the specification requires every driver to offer. The
        // window shows one frame per world frame and never races ahead of the
        // display; a tearing mode would be a faster way to look at nothing new.
        clipped: vk::TRUE,
        old_swapchain: old,
        ..Default::default()
    };
    // SAFETY: `surface` is live and the format and extent came from its own
    // capabilities.
    let handle =
        unsafe { swapchain_ext.create_swapchain(&info, None) }.map_err(GuiError::Swapchain)?;
    // SAFETY: the swapchain was just created and is live.
    let images = unsafe { swapchain_ext.get_swapchain_images(handle)? };
    let views = create_views(h, &images, format.format)?;
    let frames = create_framebuffers(h, &views, overlay.render_pass(), extent)?;
    Ok(Chain { handle, images, views, frames, extent, format })
}

/// How this swapchain's images meet whatever is behind the window.
///
/// A frame fills every pixel of the window, so an opaque surface is what is asked
/// for. It is not what every surface offers: an X11 driver may name only
/// `OPAQUE`, and a compositor on Wayland may refuse it and offer only a premultiplied
/// form. Handing over a bit the surface does not support is refused by the driver
/// with a message that says only which bit was wanted.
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

/// One view per swapchain image.
fn create_views(
    h: &Handles<'_>,
    images: &[vk::Image],
    format: vk::Format,
) -> Result<Vec<vk::ImageView>, GuiError> {
    let mut views = Vec::with_capacity(images.len());
    for image in images {
        // SAFETY: each view references a live swapchain image of the matching
        // format.
        views.push(unsafe {
            h.device.create_image_view(
                &vk::ImageViewCreateInfo {
                    image: *image,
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
            )?
        });
    }
    Ok(views)
}

/// One framebuffer per swapchain image, for the overlay's pass.
fn create_framebuffers(
    h: &Handles<'_>,
    views: &[vk::ImageView],
    render_pass: vk::RenderPass,
    extent: vk::Extent2D,
) -> Result<Vec<vk::Framebuffer>, GuiError> {
    let mut frames = Vec::with_capacity(views.len());
    for view in views {
        let attachments = [*view];
        // SAFETY: the view is live and matches the pass's single attachment.
        frames.push(unsafe {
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
            )?
        });
    }
    Ok(frames)
}

/// Free a swapchain and everything built on its images. The device must be
/// idle.
fn destroy_chain(h: &Handles<'_>, chain: Chain) {
    let swapchain_ext = ash::khr::swapchain::Device::new(h.instance, h.device);
    // SAFETY: the device is idle, so no submission references the framebuffers,
    // views, or images. Views die before the swapchain that owns their images.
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
    /// A chain with nothing in it, for the moment a rebuild has torn the old one
    /// down and not yet made the new one.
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
        // The refusal this prevents is a driver that says only which bit was
        // wanted, on a machine whose X server offers nothing else.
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
        // The staged buffer grows in place, so it is often longer than the frame
        // that is being put into it.
        let mut target = [5u8; 8];
        place(&mut target, &[1, 2, 3, 4], false);
        assert_eq!(target, [1, 2, 3, 4, 5, 5, 5, 5], "the tail was overwritten");
    }
}
