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
pub struct GpuBuffer {
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
}

/// An image with its backing memory.
pub struct GpuImage {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
}

/// The loader entry, the instance, the chosen GPU, and the logical device.
///
/// Drop order matters and is enforced by field order and the explicit
/// `Drop`: device before instance before entry.
pub struct Gpu {
    device: ash::Device,
    instance: Instance,
    // The loader must outlive every handle derived from it; it is never
    // read, only dropped last.
    #[expect(dead_code, reason = "drop-order carrier for the loader")]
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
        // SAFETY: dlopen'ing the system Vulkan loader; the entry outlives
        // every handle created below (Drop order and the borrow graph hold).
        let entry = unsafe { Entry::load()? };

        let app_info = vk::ApplicationInfo {
            p_application_name: app_name.as_ptr(),
            application_version: vk::make_api_version(0, 0, 1, 0),
            engine_version: vk::make_api_version(0, 0, 1, 0),
            api_version: vk::make_api_version(0, 1, 3, 0),
            ..Default::default()
        };
        let create_info = vk::InstanceCreateInfo {
            p_application_info: std::ptr::from_ref(&app_info),
            ..Default::default()
        };
        // SAFETY: create_info references live app data; no extensions or
        // layers are enabled, so there is nothing external to keep alive.
        let instance = unsafe { entry.create_instance(&create_info, None) }?;

        let chosen = pick_physical(&instance)?;
        let (physical, queue_family) = chosen;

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
            ..Default::default()
        };
        // SAFETY: queue_info and its priorities outlive the call; the
        // queue family was verified graphics-capable in pick_physical.
        let device = unsafe { instance.create_device(physical, &device_info, None) }?;
        // SAFETY: queue_family was verified graphics-capable and the device
        // exposes at least one queue in it.
        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        Ok(Self { device, instance, entry, physical, queue, queue_family })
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
    pub(crate) fn create_buffer(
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
    pub(crate) fn destroy_buffer(&self, GpuBuffer { buffer, memory }: GpuBuffer) {
        // SAFETY: every GpuBuffer is destroyed at most once, before the
        // device is destroyed (field Drop order).
        unsafe {
            self.device.destroy_buffer(buffer, None);
            self.device.free_memory(memory, None);
        }
    }

    /// Create an image and back it with device memory.
    pub(crate) fn create_image(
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
    pub(crate) fn destroy_image(&self, GpuImage { image, memory }: GpuImage) {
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
    pub(crate) fn wait_idle(&self) -> Result<(), DeviceError> {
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
