use ash::vk;

use crate::{Gpu, GpuError, Result, VkResultExt};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryKind {
    /// Fast GPU memory; filled through staging copies.
    DeviceLocal,
    /// CPU-writable, persistently mapped (coherent).
    Upload,
}

/// A buffer with its own allocation. Host-visible buffers stay mapped.
pub struct Buffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    mapped: *mut u8,
}

// SAFETY: the mapping is only written through `&mut self` / explicit unsafe.
unsafe impl Send for Buffer {}

impl Buffer {
    pub fn new(gpu: &Gpu, size: u64, usage: vk::BufferUsageFlags, kind: MemoryKind, name: &str) -> Result<Self> {
        let dev = gpu.device();
        let info = vk::BufferCreateInfo::default().size(size.max(16)).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut this = Self { buffer: vk::Buffer::null(), memory: vk::DeviceMemory::null(), size, mapped: std::ptr::null_mut() };
        let result = (|| -> Result<()> {
            unsafe {
                this.buffer = dev.create_buffer(&info, None).ctx("vkCreateBuffer")?;
                let req = dev.get_buffer_memory_requirements(this.buffer);
                let flags = match kind {
                    MemoryKind::DeviceLocal => vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    MemoryKind::Upload => vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                };
                let type_index = gpu
                    .find_memory_type(req.memory_type_bits, flags)
                    .ok_or_else(|| GpuError::Msg(format!("{name}: no memory type for {flags:?}")))?;
                let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                let mut alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(type_index);
                if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) {
                    alloc = alloc.push_next(&mut flags_info);
                }
                this.memory = dev.allocate_memory(&alloc, None).ctx("vkAllocateMemory")?;
                dev.bind_buffer_memory(this.buffer, this.memory, 0).ctx("vkBindBufferMemory")?;
                if kind == MemoryKind::Upload {
                    this.mapped = dev.map_memory(this.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).ctx("vkMapMemory")?.cast();
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
            unsafe { this.destroy(gpu) };
            return Err(e);
        }
        gpu.set_name(this.buffer, name);
        Ok(this)
    }

    /// Copies `data` into a mapped buffer at byte `offset`.
    pub fn write<T: Copy>(&mut self, offset: u64, data: &[T]) {
        let bytes = std::mem::size_of_val(data) as u64;
        assert!(!self.mapped.is_null(), "Buffer::write on a non-mapped buffer");
        assert!(offset + bytes <= self.size, "Buffer::write out of bounds ({offset} + {bytes} > {})", self.size);
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), self.mapped.add(offset as usize), bytes as usize) };
    }

    /// Read a prefix of a persistently mapped coherent allocation.
    /// # Safety
    /// All bytes in the prefix must be initialized and visible to the host.
    /// All GPU writes must have completed and no writer may overlap the copy.
    pub unsafe fn read_f32(&self, out: &mut [f32]) {
        assert!(!self.mapped.is_null() && std::mem::size_of_val(out) as u64 <= self.size);
        unsafe { std::ptr::copy_nonoverlapping(self.mapped.cast::<f32>(), out.as_mut_ptr(), out.len()) };
    }

    /// Copies the first `out.len()` bytes of a mapped buffer.
    /// # Safety
    /// As [`Buffer::read_f32`]: GPU writes complete and visible.
    pub unsafe fn read_bytes(&self, out: &mut [u8]) {
        assert!(!self.mapped.is_null() && out.len() as u64 <= self.size);
        unsafe { std::ptr::copy_nonoverlapping(self.mapped, out.as_mut_ptr(), out.len()) };
    }

    /// # Safety
    /// The GPU must no longer use the buffer.
    pub unsafe fn destroy(&mut self, gpu: &Gpu) {
        let dev = gpu.device();
        unsafe {
            if !self.mapped.is_null() {
                dev.unmap_memory(self.memory);
            }
            dev.destroy_buffer(self.buffer, None);
            dev.free_memory(self.memory, None);
        }
        self.mapped = std::ptr::null_mut();
        self.buffer = vk::Buffer::null();
        self.memory = vk::DeviceMemory::null();
    }
}

/// Reinterprets a slice of plain-old-data as bytes.
pub fn as_bytes<T: Copy>(data: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) }
}
