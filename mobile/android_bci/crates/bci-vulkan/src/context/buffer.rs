use super::*;
use std::{
    ptr::NonNull,
    sync::{atomic::Ordering, Mutex},
};

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Memory {
    Host,
    Device,
    Weights,
}

fn memory_preference(
    flags: vk::MemoryPropertyFlags,
    usage: Memory,
    unified: bool,
) -> (bool, bool, bool, bool) {
    use vk::MemoryPropertyFlags as F;
    let local = flags.contains(F::DEVICE_LOCAL);
    let host = flags.contains(F::HOST_VISIBLE);
    let cached = flags.contains(F::HOST_CACHED);
    let coherent = flags.contains(F::HOST_COHERENT);
    if usage == Memory::Host {
        (cached, coherent, local, false)
    } else {
        // Mali can expose only host-visible local types. Keep GPU scratch
        // off the CPU-cached heap even when the cached type is coherent.
        (local, host == unified, !cached, coherent)
    }
}

// Only primitives with no padding or invalid bit patterns cross the mapping.
mod plain {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
    impl Sealed for i32 {}
    impl Sealed for f32 {}
}
pub(crate) trait Plain: plain::Sealed + Copy + Default {}
impl<T: plain::Sealed + Copy + Default> Plain for T {}
pub(super) fn bytes<T: Plain>(v: &[T]) -> &[u8] {
    // SAFETY: Plain is sealed to the padding-free primitives above.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

struct Mapping(NonNull<u8>);
// SAFETY: the persistent mapping is owned by Storage, serialized under its
// mutex and never exposed to callers. It may move with its owning engine.
unsafe impl Send for Mapping {}

pub(super) struct Storage {
    // Rust drops fields in declaration order. Destroy the bound buffer
    // before returning its allocation, after unmapping it in Drop.
    pub buffer: Owned<vk::Buffer>,
    allocation: Owned<vk::DeviceMemory>,
    pub size: u64,
    pub serial: u64,
    coherent: bool,
    mapping: Option<Mutex<Mapping>>,
}
impl Drop for Storage {
    fn drop(&mut self) {
        let gpu = &self.buffer.device;
        if self.mapping.is_some() {
            unsafe {
                gpu.raw.unmap_memory(self.allocation.handle);
            }
        }
        gpu.stale.store(true, Ordering::Release);
    }
}
#[derive(Clone)]
pub(crate) struct Buffer(pub(super) Arc<Storage>);
impl Buffer {
    pub fn size(&self) -> u64 {
        self.0.size
    }
    pub fn mapped(&self) -> bool {
        self.0.mapping.is_some()
    }
    pub(super) fn check(&self, off: u64, n: u64) -> Result<()> {
        if off > self.size() || n > self.size() - off {
            Err(invalid("Buffer range outside SSBO"))
        } else {
            Ok(())
        }
    }
    fn sync(&self, flush: bool) -> Result<()> {
        let s = &self.0;
        if s.coherent {
            return Ok(());
        }
        // Whole-allocation ranges also handle a nonCoherentAtomSize tail.
        let range = [vk::MappedMemoryRange::default()
            .memory(s.allocation.handle)
            .size(vk::WHOLE_SIZE)];
        let gpu = &s.buffer.device;
        unsafe {
            if flush {
                gpu.check(
                    "flush mapped memory",
                    gpu.raw.flush_mapped_memory_ranges(&range),
                )
            } else {
                gpu.check(
                    "invalidate mapped memory",
                    gpu.raw.invalidate_mapped_memory_ranges(&range),
                )
            }
        }
    }
    fn mapping(&self) -> Result<std::sync::MutexGuard<'_, Mapping>> {
        self.0.buffer.device.healthy()?;
        self.0
            .mapping
            .as_ref()
            .ok_or_else(|| invalid("Device buffer requires staging"))?
            .lock()
            .map_err(|_| backend("Poisoned Vulkan mapping"))
    }
    pub fn write<T: Plain>(&self, data: &[T], first: usize) -> Result<()> {
        let off = first
            .checked_mul(size_of::<T>())
            .ok_or_else(|| invalid("SSBO offset overflow"))? as u64;
        let src = bytes(data);
        self.check(off, src.len() as u64)?;
        if src.is_empty() {
            return Ok(());
        }
        let map = self.mapping()?;
        // The serial engine only maps data between blocking submissions.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                map.0.as_ptr().add(off as usize),
                src.len(),
            );
        }
        self.sync(true)
    }
    pub fn read<T: Plain>(&self, n: usize, first: usize) -> Result<Vec<T>> {
        let off = first
            .checked_mul(size_of::<T>())
            .ok_or_else(|| invalid("SSBO offset overflow"))? as u64;
        let len = n
            .checked_mul(size_of::<T>())
            .ok_or_else(|| invalid("SSBO size overflow"))?;
        self.check(off, len as u64)?;
        let map = self.mapping()?;
        self.sync(false)?;
        let mut out = vec![T::default(); n];
        // Every submission has a shader/transfer -> host publication barrier.
        unsafe {
            std::ptr::copy_nonoverlapping(
                map.0.as_ptr().add(off as usize),
                out.as_mut_ptr().cast::<u8>(),
                len,
            );
        }
        Ok(out)
    }
    pub fn clear(&self) -> Result<()> {
        let map = self.mapping()?;
        unsafe {
            std::ptr::write_bytes(map.0.as_ptr(), 0, self.size() as usize);
        }
        self.sync(true)
    }
}

impl Device {
    pub fn allocate(self: &Arc<Self>, n: u64, where_: Memory) -> Result<Buffer> {
        self.healthy()?;
        let max = self.caps.max_storage_buffer_range;
        if n == 0 || n > max || n.next_multiple_of(4) > max || n > isize::MAX as u64 {
            return Err(backend(format!("SSBO size {n} outside 1..={max}")));
        }
        let size = n.next_multiple_of(4);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = owned!(
            self,
            self.check("create buffer", unsafe {
                self.raw.create_buffer(&info, None)
            })?,
            destroy_buffer
        );
        let req = unsafe { self.raw.get_buffer_memory_requirements(buffer.handle) };
        if req.size > self.max_allocation {
            return Err(backend(
                "Rounded allocation exceeds maxMemoryAllocationSize",
            ));
        }
        let unified = where_ == Memory::Weights
            && self.props.device_type != vk::PhysicalDeviceType::DISCRETE_GPU;
        use vk::MemoryPropertyFlags as F;
        let (index, ty) = self.memory.memory_types[..self.memory.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(i, t)| {
                let f = t.property_flags;
                (req.memory_type_bits & (1 << i)) != 0
                    && !f.intersects(F::LAZILY_ALLOCATED | F::PROTECTED)
                    && (where_ != Memory::Host || f.contains(F::HOST_VISIBLE))
            })
            .max_by_key(|(_, t)| memory_preference(t.property_flags, where_, unified))
            .ok_or_else(|| backend("No compatible Vulkan memory type"))?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(index as u32);
        let allocation = owned!(
            self,
            self.check("allocate device memory", unsafe {
                self.raw.allocate_memory(&alloc, None)
            })?,
            free_memory
        );
        // Create Storage before binding so partial initialization unwinds in
        // buffer-before-memory order even if vkMapMemory subsequently fails.
        let mut s = Storage {
            buffer,
            allocation,
            size,
            serial: self.serial.fetch_add(1, Ordering::Relaxed),
            coherent: ty.property_flags.contains(F::HOST_COHERENT),
            mapping: None,
        };
        unsafe {
            self.check(
                "bind device memory",
                self.raw
                    .bind_buffer_memory(s.buffer.handle, s.allocation.handle, 0),
            )?;
            if where_ == Memory::Host || (unified && ty.property_flags.contains(F::HOST_VISIBLE)) {
                let p = self.check(
                    "map device memory",
                    self.raw.map_memory(
                        s.allocation.handle,
                        0,
                        vk::WHOLE_SIZE,
                        vk::MemoryMapFlags::empty(),
                    ),
                )?;
                s.mapping = Some(Mutex::new(Mapping(
                    NonNull::new(p.cast()).ok_or_else(|| backend("Null mapped pointer"))?,
                )));
            }
        }
        Ok(Buffer(Arc::new(s)))
    }
    pub fn floats(self: &Arc<Self>, n: impl Into<u64>) -> Result<Buffer> {
        self.allocate(
            n.into()
                .checked_mul(4)
                .ok_or_else(|| invalid("SSBO size overflow"))?,
            Memory::Device,
        )
    }
    pub fn host(self: &Arc<Self>, words: impl Into<u64>) -> Result<Buffer> {
        self.allocate(
            words
                .into()
                .checked_mul(4)
                .ok_or_else(|| invalid("SSBO size overflow"))?,
            Memory::Host,
        )
    }
    pub fn upload<T: Plain>(self: &Arc<Self>, data: &[T]) -> Result<Buffer> {
        let dst = self.allocate(std::mem::size_of_val(data) as u64, Memory::Host)?;
        dst.write(data, 0)?;
        Ok(dst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_memory_prefers_uncached_gpu_buffers_and_cached_host_reads() {
        use vk::MemoryPropertyFlags as F;
        let local = F::DEVICE_LOCAL;
        let visible = local | F::HOST_VISIBLE;
        let cached = visible | F::HOST_CACHED | F::HOST_COHERENT;
        for (usage, unified) in [(Memory::Device, false), (Memory::Weights, true)] {
            let rank = |flags| memory_preference(flags, usage, unified);
            assert!(rank(visible) > rank(cached));
            assert!(rank(visible | F::HOST_COHERENT) > rank(visible));
            assert_eq!(rank(visible) > rank(local), unified);
        }
        let host = |flags| memory_preference(flags, Memory::Host, false);
        assert!(host(cached) > host(visible));
    }
}
