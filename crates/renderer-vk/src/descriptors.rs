//! Descriptor pools that grow one fixed-size chunk at a time.
//!
//! Each set remembers the pool it came from, since it must be freed back to that pool.

use ash::vk;

use crate::device::{DeviceError, Gpu};

/// A descriptor set and the pool that owns it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PooledSet {
    pub(crate) set: vk::DescriptorSet,
    pool: vk::DescriptorPool,
}

/// Pools of `chunk` sets each, every set holding one descriptor of each of `kinds`.
pub struct PoolChain {
    kinds: Vec<vk::DescriptorType>,
    chunk: u32,
    pools: Vec<vk::DescriptorPool>,
}

impl PoolChain {
    /// One pool, with more added as sets run out.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Vk`] if the first pool cannot be created.
    pub fn new(gpu: &Gpu, kinds: &[vk::DescriptorType], chunk: u32) -> Result<Self, DeviceError> {
        let mut chain = Self { kinds: kinds.to_vec(), chunk, pools: Vec::new() };
        chain.add_pool(gpu)?;
        Ok(chain)
    }

    /// How many pools have been created.
    #[cfg(test)]
    pub const fn pool_count(&self) -> usize {
        self.pools.len()
    }

    fn add_pool(&mut self, gpu: &Gpu) -> Result<vk::DescriptorPool, DeviceError> {
        let sizes: Vec<vk::DescriptorPoolSize> = self
            .kinds
            .iter()
            .map(|&ty| vk::DescriptorPoolSize { ty, descriptor_count: self.chunk })
            .collect();
        let info = vk::DescriptorPoolCreateInfo {
            // Sets are freed individually.
            flags: vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET,
            max_sets: self.chunk,
            pool_size_count: sizes.len() as u32,
            p_pool_sizes: sizes.as_ptr(),
            ..Default::default()
        };
        // SAFETY: `sizes` lives for the call.
        let pool = unsafe { gpu.device().create_descriptor_pool(&info, None) }?;
        self.pools.push(pool);
        Ok(pool)
    }

    /// Allocate one set of `layout`, adding a pool when every existing one is full.
    ///
    /// # Errors
    ///
    /// [`DeviceError::Vk`] for any failure other than a full pool.
    pub fn allocate(
        &mut self,
        gpu: &Gpu,
        layout: vk::DescriptorSetLayout,
    ) -> Result<PooledSet, DeviceError> {
        for &pool in self.pools.iter().rev() {
            match allocate_from(gpu, pool, layout) {
                Ok(set) => return Ok(PooledSet { set, pool }),
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) => {}
                Err(other) => return Err(other.into()),
            }
        }
        let pool = self.add_pool(gpu)?;
        tracing::debug!(pools = self.pools.len(), "descriptor pools full; added another");
        Ok(PooledSet { set: allocate_from(gpu, pool, layout)?, pool })
    }

    /// Return `set` to its pool after the GPU has finished reading it; failures are logged.
    pub fn free(&self, gpu: &Gpu, set: PooledSet) {
        debug_assert!(self.pools.contains(&set.pool), "set freed to a chain it did not come from");
        // SAFETY: the set came from `set.pool`, a pool of this chain, and no pending work uses it.
        if let Err(err) = unsafe { gpu.device().free_descriptor_sets(set.pool, &[set.set]) } {
            tracing::warn!(?err, "could not return a descriptor set to its pool");
        }
    }

    /// Destroy every pool and with it every set still allocated. Call while the device lives.
    pub fn destroy(&self, gpu: &Gpu) {
        for &pool in &self.pools {
            // SAFETY: no pending work uses a set from this pool.
            unsafe { gpu.device().destroy_descriptor_pool(pool, None) };
        }
    }
}

fn allocate_from(
    gpu: &Gpu,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
) -> Result<vk::DescriptorSet, vk::Result> {
    // SAFETY: pool and layout are live; ash returns exactly the one set requested.
    let sets = unsafe {
        gpu.device().allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo {
            descriptor_pool: pool,
            descriptor_set_count: 1,
            p_set_layouts: std::ptr::from_ref(&layout),
            ..Default::default()
        })
    }?;
    Ok(sets[0])
}
