//! Vulkan device ownership: instance, physical device selection, the one
//! logical device and queue, and the raw allocation helpers built on them.
//!
//! scryer renders headless: no surface extensions, no swapchain. Everything
//! runs on a single graphics queue (which is also transfer-capable on the
//! target hardware), submitted one batch at a time with a fence — the world
//! is lockstep, so pipelining across requests buys nothing.

use std::ffi::CStr;

use ash::vk;
use ash::{Entry, Instance};
use thiserror::Error;

/// Errors from device bring-up and allocation.
#[derive(Debug, Error)]
pub enum DeviceError {
    /// The Vulkan loader could not be loaded or is too old.
    #[error("failed to load the Vulkan loader: {0}")]
    Load(#[from] ash::LoadingError),

    /// No physical device with a graphics queue was found.
    #[error("no Vulkan device with a graphics queue")]
    NoDevice,

    /// No memory type satisfies the requested property combination.
    #[error("no device memory type matches the requested properties")]
    NoMemoryType,

    /// The loader or the chosen device does not offer an extension that was
    /// asked for. A window asks on behalf of a platform, so this is the
    /// ordinary way to be told the machine will not show one.
    #[error("this machine does not offer {0}")]
    ExtensionMissing(String),

    /// A Vulkan call returned an unexpected result.
    #[error("Vulkan call failed: {0:?}")]
    Vk(vk::Result),
}

impl From<vk::Result> for DeviceError {
    fn from(value: vk::Result) -> Self {
        Self::Vk(value)
    }
}

/// A buffer with its backing memory, ready for host mapping or transfer.
#[derive(Debug)]
pub struct GpuBuffer {
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
}

impl GpuBuffer {
    /// The raw buffer, for a `vkCmdCopy*` or a bind. Owned here: it is freed
    /// with [`Gpu::destroy_buffer`].
    #[must_use]
    pub const fn buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// The memory behind the buffer, for `map_memory`. Mapping is sound because
    /// `create_buffer` only hands back memory whose properties were asked for;
    /// the range and the device-idle state are the caller's to keep.
    #[must_use]
    pub const fn memory(&self) -> vk::DeviceMemory {
        self.memory
    }
}

/// An image with its backing memory.
#[derive(Debug)]
pub struct GpuImage {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
}

impl GpuImage {
    /// The raw image. Owned here: it is freed with [`Gpu::destroy_image`],
    /// after any view over it.
    #[must_use]
    pub const fn image(&self) -> vk::Image {
        self.image
    }

    /// The memory behind the image.
    #[must_use]
    pub const fn memory(&self) -> vk::DeviceMemory {
        self.memory
    }
}

/// The raw handles a windowing layer builds on: loader entry, instance, chosen
/// physical device, logical device, and the one queue everything shares.
///
/// A window's swapchain belongs to the same device as the scene shown in it, so
/// a windowing crate takes these rather than opening a second device: one
/// device means one set of memory, one queue, and no cross-device sharing to
/// get wrong when a rendered image moves from the scene path to the screen. The
/// lifetime ties every borrowed handle to the [`Gpu`] that owns and destroys it.
#[derive(Clone, Copy)]
pub struct Handles<'a> {
    /// The owner of everything below, which is what allocates on this device.
    gpu: &'a Gpu,
    /// The loader, needed by surface creation.
    pub entry: &'a Entry,
    /// The instance, which must have the window surface extension enabled for
    /// a surface to exist.
    pub instance: &'a Instance,
    /// The chosen GPU.
    pub physical: vk::PhysicalDevice,
    /// The logical device every handle below was made from.
    pub device: &'a ash::Device,
    /// The single graphics-and-transfer queue.
    pub queue: vk::Queue,
    /// The family `queue` belongs to; command pools name it.
    pub queue_family: u32,
    /// Which instance extensions the device was opened with. A window checks
    /// its own platform's surface extension against this before it asks for a
    /// surface: the call that fails on an instance without the extension is a
    /// null function pointer, not an error.
    instance_extensions: &'a [std::ffi::CString],
}

impl<'a> Handles<'a> {
    /// The instance extensions this device was opened with.
    #[must_use]
    pub const fn instance_extensions(&self) -> &'a [std::ffi::CString] {
        self.instance_extensions
    }

    /// The device owner these handles came from. A window allocates its
    /// staging buffers and images through [`Gpu::create_buffer`] and
    /// [`Gpu::create_image`] rather than a second allocator, so a presented
    /// frame is backed by the same memory-type choice as the scene it shows.
    #[must_use]
    pub const fn gpu(&self) -> &'a Gpu {
        self.gpu
    }
}

impl std::fmt::Debug for Handles<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Handles").field("queue_family", &self.queue_family).finish_non_exhaustive()
    }
}

/// The loader entry, the instance, the chosen GPU, and the logical device.
///
/// Drop order matters and is enforced by field order and the explicit
/// `Drop`: device before instance before entry.
pub struct Gpu {
    /// Which instance extensions [`open`](Self::open) was asked for. A window
    /// needs to know which of them are in play; see [`Handles`].
    instance_extensions: Vec<std::ffi::CString>,
    device: ash::Device,
    instance: Instance,
    // The loader must outlive every handle derived from it, so it is owned
    // here and dropped last.
    entry: Entry,
    physical: vk::PhysicalDevice,
    queue: vk::Queue,
    queue_family: u32,
}

impl Gpu {
    /// Load the loader, create an instance, pick a GPU (preferring a
    /// discrete device), and open a logical device with one graphics queue.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Load`] when the Vulkan loader is absent,
    /// [`DeviceError::NoDevice`] when no physical device exposes a graphics
    /// queue, [`DeviceError::Vk`] for any driver failure.
    pub fn new(app_name: &CStr) -> Result<Self, DeviceError> {
        Self::open(app_name, &[], &[])
    }

    /// [`new`](Self::new) with extensions requested on the instance and on the
    /// logical device, which is how a window gets a device it can present to:
    /// the platform's window-surface extension has to be on the *instance*
    /// before any surface can exist, and `VK_KHR_swapchain` has to be on the
    /// *device* before any image can be shown.
    ///
    /// Nothing is enabled quietly: an extension the loader or the chosen device
    /// does not offer is refused by name. A device that silently lacked a surface
    /// extension would fail at the first window with a message about a null
    /// function pointer, which names nothing.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new), plus [`DeviceError::ExtensionMissing`] naming the
    /// first extension the loader or the chosen device does not offer.
    pub fn open(
        app_name: &CStr,
        instance_extensions: &[&std::ffi::CStr],
        device_extensions: &[&std::ffi::CStr],
    ) -> Result<Self, DeviceError> {
        // SAFETY: dlopen'ing the system Vulkan loader; the entry outlives
        // every handle created below (Drop order and the borrow graph hold).
        let entry = unsafe { Entry::load()? };

        // SAFETY: the entry is live, so the enumeration is a valid call; and
        // each `extension_name` is a fixed 256-byte inline array the loader
        // fills with a NUL-terminated name, sound to read up to that terminator.
        let offered: Vec<std::ffi::CString> = unsafe {
            entry
                .enumerate_instance_extension_properties(None)
                .unwrap_or_default()
                .iter()
                .map(|props| std::ffi::CStr::from_ptr(props.extension_name.as_ptr()).to_owned())
                .collect()
        };
        for name in instance_extensions {
            if !offered.iter().any(|offered| offered == *name) {
                return Err(DeviceError::ExtensionMissing(name.to_string_lossy().into_owned()));
            }
        }

        // The loader reads an array of C-string pointers. A `&CStr` is a fat
        // reference — pointer and length — so handing over the slice's own memory
        // would make the loader read a length as a pointer and die in `strcmp`.
        let instance_names: Vec<*const std::os::raw::c_char> =
            instance_extensions.iter().map(|name| name.as_ptr()).collect();
        let app_info = vk::ApplicationInfo {
            p_application_name: app_name.as_ptr(),
            application_version: vk::make_api_version(0, 0, 1, 0),
            engine_version: vk::make_api_version(0, 0, 1, 0),
            api_version: vk::make_api_version(0, 1, 3, 0),
            ..Default::default()
        };
        let create_info = vk::InstanceCreateInfo {
            p_application_info: std::ptr::from_ref(&app_info),
            enabled_extension_count: u32::try_from(instance_names.len()).unwrap_or(u32::MAX),
            pp_enabled_extension_names: instance_names.as_ptr(),
            ..Default::default()
        };
        // SAFETY: create_info references live app data — `app_info` and
        // `instance_names`, both alive for the call, each element a pointer into
        // a `CStr` owned by the caller — and no layers are enabled.
        let instance = unsafe { entry.create_instance(&create_info, None) }?;
        let instance_extensions =
            instance_extensions.iter().map(|name| (*name).to_owned()).collect();

        let chosen = pick_physical(&instance)?;
        let (physical, queue_family) = chosen;

        // SAFETY: the instance and physical device are live, and each
        // `extension_name` is a NUL-terminated inline array as above.
        let offered: Vec<std::ffi::CString> = unsafe {
            instance
                .enumerate_device_extension_properties(physical)
                .unwrap_or_default()
                .iter()
                .map(|props| std::ffi::CStr::from_ptr(props.extension_name.as_ptr()).to_owned())
                .collect()
        };
        for name in device_extensions {
            if !offered.iter().any(|offered| offered == *name) {
                return Err(DeviceError::ExtensionMissing(name.to_string_lossy().into_owned()));
            }
        }

        let device_names: Vec<*const std::os::raw::c_char> =
            device_extensions.iter().map(|name| name.as_ptr()).collect();
        let priorities = [1.0_f32];
        let queue_info = vk::DeviceQueueCreateInfo {
            queue_family_index: queue_family,
            queue_count: priorities.len() as u32,
            p_queue_priorities: priorities.as_ptr(),
            ..Default::default()
        };
        let device_info = vk::DeviceCreateInfo {
            queue_create_info_count: 1,
            p_queue_create_infos: std::ptr::from_ref(&queue_info),
            enabled_extension_count: u32::try_from(device_names.len()).unwrap_or(u32::MAX),
            pp_enabled_extension_names: device_names.as_ptr(),
            ..Default::default()
        };
        // SAFETY: queue_info, its priorities, and `device_names` all outlive the
        // call; the queue family was verified graphics-capable in `pick_physical`
        // and every named extension was verified offered above.
        let device = unsafe { instance.create_device(physical, &device_info, None) }?;
        // SAFETY: queue_family was verified graphics-capable and the device
        // exposes at least one queue in it.
        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        Ok(Self { instance_extensions, device, instance, entry, physical, queue, queue_family })
    }

    /// Everything a windowing layer needs to build a surface and a swapchain on
    /// this same device.
    #[must_use]
    pub fn handles(&self) -> Handles<'_> {
        Handles {
            gpu: self,
            entry: &self.entry,
            instance: &self.instance,
            physical: self.physical,
            device: &self.device,
            queue: self.queue,
            queue_family: self.queue_family,
            instance_extensions: &self.instance_extensions,
        }
    }

    pub(crate) const fn device(&self) -> &ash::Device {
        &self.device
    }

    pub(crate) const fn queue(&self) -> vk::Queue {
        self.queue
    }

    pub(crate) const fn queue_family(&self) -> u32 {
        self.queue_family
    }

    /// Index of the first memory type that has all of `required` set,
    /// preferring one that also has `preferred`.
    fn memory_type(
        &self,
        bits: u32,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Result<u32, DeviceError> {
        // SAFETY: the instance and physical device handles are live.
        let props = unsafe { self.instance.get_physical_device_memory_properties(self.physical) };
        let count = usize::try_from(props.memory_type_count).unwrap_or(usize::MAX);
        let mut fallback = None;
        for (index, ty) in
            props.memory_types[..count.min(props.memory_types.len())].iter().enumerate()
        {
            let candidate = u32::try_from(index).is_ok_and(|i| (bits >> i) & 1 == 1);
            if candidate && ty.property_flags.contains(required) {
                if ty.property_flags.contains(preferred) {
                    return Ok(u32::try_from(index).unwrap_or(u32::MAX));
                }
                if fallback.is_none() {
                    fallback = Some(u32::try_from(index).unwrap_or(u32::MAX));
                }
            }
        }
        fallback.ok_or(DeviceError::NoMemoryType)
    }

    /// Create a buffer of `size` bytes with the given usage, backed by
    /// memory with `required` (+ `preferred`) properties.
    ///
    /// Public because a window allocates on this same device: see
    /// [`Handles::gpu`]. Free it with [`destroy_buffer`](Self::destroy_buffer)
    /// before the device goes away.
    ///
    /// # Errors
    ///
    /// [`DeviceError::NoMemoryType`] if no memory type satisfies `required`,
    /// [`DeviceError::Vk`] if the driver refuses the buffer.
    pub fn create_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Result<GpuBuffer, DeviceError> {
        let buffer_info = vk::BufferCreateInfo {
            size,
            usage,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            ..Default::default()
        };
        // SAFETY: buffer_info is valid and lives for the call.
        let buffer = unsafe { self.device.create_buffer(&buffer_info, None) }?;
        let requirements = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let memory_type = self.memory_type(requirements.memory_type_bits, required, preferred)?;
        // SAFETY: memory_type was derived from the buffer's requirements.
        let memory = unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: requirements.size,
                    memory_type_index: memory_type,
                    ..Default::default()
                },
                None,
            )
        }?;
        // SAFETY: buffer and memory are both live and compatible.
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }?;
        Ok(GpuBuffer { buffer, memory })
    }

    /// Free a buffer and its memory.
    pub fn destroy_buffer(&self, GpuBuffer { buffer, memory }: GpuBuffer) {
        // SAFETY: every GpuBuffer is destroyed at most once, before the
        // device is destroyed (field Drop order).
        unsafe {
            self.device.destroy_buffer(buffer, None);
            self.device.free_memory(memory, None);
        }
    }

    /// Create an image and back it with device memory.
    ///
    /// Public for windowing integrations (see [`Handles::gpu`]): the frame a
    /// window shows is uploaded through exactly this call. The image starts in
    /// `UNDEFINED` layout and the caller barriers it; free it with
    /// [`destroy_image`](Self::destroy_image) after any view over it.
    ///
    /// # Errors
    ///
    /// [`DeviceError::NoMemoryType`] if nothing can back the image,
    /// [`DeviceError::Vk`] if the driver refuses it.
    pub fn create_image(
        &self,
        extent: vk::Extent3D,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<GpuImage, DeviceError> {
        let image_info = vk::ImageCreateInfo {
            image_type: vk::ImageType::TYPE_2D,
            format,
            extent,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            tiling: vk::ImageTiling::OPTIMAL,
            usage,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            initial_layout: vk::ImageLayout::UNDEFINED,
            ..Default::default()
        };
        // SAFETY: image_info is valid and lives for the call.
        let image = unsafe { self.device.create_image(&image_info, None) }?;
        let requirements = unsafe { self.device.get_image_memory_requirements(image) };
        // Prefer device-local; fall back to whatever satisfies the image.
        let memory_type = self.memory_type(
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::empty(),
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        // SAFETY: memory_type was derived from the image's requirements.
        let memory = unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: requirements.size,
                    memory_type_index: memory_type,
                    ..Default::default()
                },
                None,
            )
        }?;
        // SAFETY: image and memory are both live and compatible.
        unsafe { self.device.bind_image_memory(image, memory, 0) }?;
        Ok(GpuImage { image, memory })
    }

    /// Free an image and its memory.
    pub fn destroy_image(&self, GpuImage { image, memory }: GpuImage) {
        // SAFETY: every GpuImage is destroyed at most once, before the
        // device (Drop order); the caller must also drop views that
        // reference it first.
        unsafe {
            self.device.destroy_image(image, None);
            self.device.free_memory(memory, None);
        }
    }

    /// Block until all submitted work has completed.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Vk`] on a driver error (device lost).
    pub fn wait_idle(&self) -> Result<(), DeviceError> {
        // SAFETY: the device is live.
        unsafe { self.device.device_wait_idle() }?;
        Ok(())
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: wait_idle first so in-flight work cannot touch resources
        // about to vanish; the logical device must die before its instance;
        // the Entry outlives both as an owned field dropped after this impl.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Pick the physical device with a graphics queue, preferring discrete GPUs.
fn pick_physical(instance: &Instance) -> Result<(vk::PhysicalDevice, u32), DeviceError> {
    // SAFETY: the instance is live.
    let devices = unsafe { instance.enumerate_physical_devices() }?;
    let mut fallback: Option<(vk::PhysicalDevice, u32)> = None;
    for device in devices {
        // SAFETY: device is a live handle from the enumeration above.
        let families = unsafe { instance.get_physical_device_queue_family_properties(device) };
        let family = families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS));
        if let Some(index) = family {
            // SAFETY: device handle is live.
            let props = unsafe { instance.get_physical_device_properties(device) };
            if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                // unwrap: index came from position() above.
                return Ok((device, u32::try_from(index).unwrap_or(u32::MAX)));
            }
            if fallback.is_none() {
                fallback = Some((device, u32::try_from(index).unwrap_or(u32::MAX)));
            }
        }
    }
    fallback.ok_or(DeviceError::NoDevice)
}

impl std::fmt::Debug for Gpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gpu").finish_non_exhaustive()
    }
}
