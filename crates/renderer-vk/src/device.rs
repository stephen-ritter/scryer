//! Vulkan instance, physical device selection, the logical device and its single queue,
//! and buffer/image allocation helpers.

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

    /// The loader or the chosen device does not offer a requested extension.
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
    /// The raw buffer; free it with [`Gpu::destroy_buffer`].
    #[must_use]
    pub const fn buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// The memory behind the buffer, for `map_memory`.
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
    /// The raw image; free it with [`Gpu::destroy_image`] after its views.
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

/// Raw handles a window needs to build a surface and swapchain on this device.
#[derive(Clone, Copy)]
pub struct Handles<'a> {
    /// The owning [`Gpu`], for allocation.
    gpu: &'a Gpu,
    /// The Vulkan loader.
    pub entry: &'a Entry,
    /// The instance.
    pub instance: &'a Instance,
    /// The chosen GPU.
    pub physical: vk::PhysicalDevice,
    /// The logical device.
    pub device: &'a ash::Device,
    /// The single graphics-and-transfer queue.
    pub queue: vk::Queue,
    /// The queue family of `queue`.
    pub queue_family: u32,
    /// Instance extensions the device was opened with.
    instance_extensions: &'a [std::ffi::CString],
}

impl<'a> Handles<'a> {
    /// The instance extensions this device was opened with.
    #[must_use]
    pub const fn instance_extensions(&self) -> &'a [std::ffi::CString] {
        self.instance_extensions
    }

    /// The [`Gpu`] these handles came from.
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
pub struct Gpu {
    instance_extensions: Vec<std::ffi::CString>,
    device: ash::Device,
    instance: Instance,
    // Owned so the loader outlives the instance and device.
    entry: Entry,
    physical: vk::PhysicalDevice,
    queue: vk::Queue,
    queue_family: u32,
}

impl Gpu {
    /// Open a headless device on the first graphics-capable GPU, preferring a discrete one.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Load`] when the Vulkan loader is absent,
    /// [`DeviceError::NoDevice`] when no physical device exposes a graphics
    /// queue, [`DeviceError::Vk`] for any driver failure.
    pub fn new(app_name: &CStr) -> Result<Self, DeviceError> {
        Self::open(app_name, &[], &[])
    }

    /// [`new`](Self::new) with extra instance and device extensions, for presenting to a window.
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
        // SAFETY: the entry outlives every handle created from it (field drop order).
        let entry = unsafe { Entry::load()? };

        // SAFETY: the entry is live and each `extension_name` is NUL-terminated.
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

        // Vulkan wants thin C-string pointers, not `&CStr` fat references.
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
        // SAFETY: `app_info` and `instance_names` outlive the call.
        let instance = unsafe { entry.create_instance(&create_info, None) }?;
        let instance_extensions =
            instance_extensions.iter().map(|name| (*name).to_owned()).collect();

        let (physical, queue_family, device) = match open_device(&instance, device_extensions) {
            Ok(opened) => opened,
            Err(err) => {
                // SAFETY: no object was created from the instance.
                unsafe { instance.destroy_instance(None) };
                return Err(err);
            }
        };
        // SAFETY: the device was created with one queue in `queue_family`.
        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        Ok(Self { instance_extensions, device, instance, entry, physical, queue, queue_family })
    }

    /// Raw handles for building a window surface and swapchain on this device.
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

    /// First memory type with all of `required`, preferring one that also has `preferred`.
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

    /// Allocate memory for `requirements` and `bind` it; the memory is freed if binding fails.
    fn bound_memory(
        &self,
        requirements: vk::MemoryRequirements,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
        bind: impl FnOnce(vk::DeviceMemory) -> Result<(), vk::Result>,
    ) -> Result<vk::DeviceMemory, DeviceError> {
        let memory_type = self.memory_type(requirements.memory_type_bits, required, preferred)?;
        // SAFETY: memory_type was derived from the object's requirements.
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
        if let Err(err) = bind(memory) {
            // SAFETY: the allocation is unbound and unused.
            unsafe { self.device.free_memory(memory, None) };
            return Err(err.into());
        }
        Ok(memory)
    }

    /// How many descriptor sets one pipeline may bind on this device.
    #[must_use]
    pub fn max_bound_descriptor_sets(&self) -> u32 {
        // SAFETY: the instance and physical device handles are live.
        let props = unsafe { self.instance.get_physical_device_properties(self.physical) };
        props.limits.max_bound_descriptor_sets
    }

    /// Create a buffer backed by memory with `required` (and ideally `preferred`) properties.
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
        // SAFETY: the buffer is live.
        let requirements = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let memory = self.bound_memory(requirements, required, preferred, |memory| {
            // SAFETY: buffer and memory are both live and compatible.
            unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }
        });
        let memory = match memory {
            Ok(memory) => memory,
            Err(err) => {
                // SAFETY: the buffer was just created and nothing uses it.
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(err);
            }
        };
        Ok(GpuBuffer { buffer, memory })
    }

    /// Free a buffer and its memory.
    pub fn destroy_buffer(&self, GpuBuffer { buffer, memory }: GpuBuffer) {
        // SAFETY: `GpuBuffer` is consumed, so it is destroyed at most once.
        unsafe {
            self.device.destroy_buffer(buffer, None);
            self.device.free_memory(memory, None);
        }
    }

    /// Create an image in `UNDEFINED` layout, backed by device memory.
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
        // SAFETY: the image is live.
        let requirements = unsafe { self.device.get_image_memory_requirements(image) };
        // Prefer device-local; fall back to whatever satisfies the image.
        let memory = self.bound_memory(
            requirements,
            vk::MemoryPropertyFlags::empty(),
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            |memory| {
                // SAFETY: image and memory are both live and compatible.
                unsafe { self.device.bind_image_memory(image, memory, 0) }
            },
        );
        let memory = match memory {
            Ok(memory) => memory,
            Err(err) => {
                // SAFETY: the image was just created and nothing uses it.
                unsafe { self.device.destroy_image(image, None) };
                return Err(err);
            }
        };
        Ok(GpuImage { image, memory })
    }

    /// Free an image and its memory.
    pub fn destroy_image(&self, GpuImage { image, memory }: GpuImage) {
        // SAFETY: `GpuImage` is consumed; callers destroy its views first.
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
        // SAFETY: idle first; the device is destroyed before its instance.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Pick a physical device and open a logical device on it with `device_extensions`.
fn open_device(
    instance: &Instance,
    device_extensions: &[&CStr],
) -> Result<(vk::PhysicalDevice, u32, ash::Device), DeviceError> {
    let (physical, queue_family) = pick_physical(instance)?;

    // SAFETY: the instance and physical device are live; names are NUL-terminated.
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
    // SAFETY: `queue_info`, its priorities and `device_names` outlive the call.
    let device = unsafe { instance.create_device(physical, &device_info, None) }?;
    Ok((physical, queue_family, device))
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
