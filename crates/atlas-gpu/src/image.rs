use ash::vk;

use crate::{Gpu, GpuError, Result, VkResultExt};

#[derive(Clone, Copy, Debug)]
pub struct ImageDesc {
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub usage: vk::ImageUsageFlags,
    pub aspect: vk::ImageAspectFlags,
    /// Mip levels (0 is treated as 1).
    pub mip_levels: u32,
}

/// A 2D device-local image with its own memory allocation and a default view.
///
/// Dedicated allocations are fine for a handful of fixed-size render targets
/// created once at startup; streamed assets will go through a sub-allocator.
pub struct Image {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
}

impl Image {
    pub fn new_2d(gpu: &Gpu, desc: &ImageDesc, name: &str) -> Result<Self> {
        let dev = gpu.device();
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(desc.format)
            .extent(vk::Extent3D { width: desc.extent.width, height: desc.extent.height, depth: 1 })
            .mip_levels(desc.mip_levels.max(1))
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(desc.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let mut this = Self {
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            format: desc.format,
            extent: desc.extent,
        };
        // On error, release what was created so far.
        let result = (|| -> Result<()> {
            unsafe {
                this.image = dev.create_image(&info, None).ctx("vkCreateImage")?;
                let req = dev.get_image_memory_requirements(this.image);
                let type_index = gpu
                    .find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .ok_or_else(|| GpuError::Msg(format!("{name}: no device-local memory type")))?;
                let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(this.image);
                let alloc = vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(type_index)
                    .push_next(&mut dedicated);
                this.memory = dev.allocate_memory(&alloc, None).ctx("vkAllocateMemory")?;
                dev.bind_image_memory(this.image, this.memory, 0).ctx("vkBindImageMemory")?;

                let view_info = vk::ImageViewCreateInfo::default()
                    .image(this.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(desc.format)
                    .subresource_range(subresource_range(desc.aspect));
                this.view = dev.create_image_view(&view_info, None).ctx("vkCreateImageView")?;
            }
            Ok(())
        })();
        if let Err(e) = result {
            unsafe { this.destroy(gpu) };
            return Err(e);
        }

        gpu.set_name(this.image, name);
        gpu.set_name(this.view, name);
        Ok(this)
    }

    /// # Safety
    /// The GPU must no longer use the image.
    pub unsafe fn destroy(&mut self, gpu: &Gpu) {
        let dev = gpu.device();
        unsafe {
            dev.destroy_image_view(self.view, None);
            dev.destroy_image(self.image, None);
            dev.free_memory(self.memory, None);
        }
        self.view = vk::ImageView::null();
        self.image = vk::Image::null();
        self.memory = vk::DeviceMemory::null();
    }
}

pub fn subresource_range(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: aspect,
        base_mip_level: 0,
        level_count: vk::REMAINING_MIP_LEVELS,
        base_array_layer: 0,
        layer_count: vk::REMAINING_ARRAY_LAYERS,
    }
}
