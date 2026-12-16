use ash::vk;
use atlas_core::info;

use crate::{Gpu, GpuError, Result, VkResultExt};

/// Presentation images only. Nothing renders into these directly: the
/// renderer blits its fixed-resolution output here as the last step, so a
/// swapchain rebuild never touches any other GPU resource.
pub struct Swapchain {
    pub handle: vk::SwapchainKHR,
    pub images: Vec<vk::Image>,
    pub views: Vec<vk::ImageView>,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub present_mode: vk::PresentModeKHR,
    /// Images can be copied out (frame capture).
    pub capturable: bool,
}

impl Swapchain {
    /// Returns `Ok(None)` when the surface has zero size (e.g. minimized).
    pub fn new(gpu: &Gpu, window_size: (u32, u32), vsync: bool, old: vk::SwapchainKHR) -> Result<Option<Self>> {
        let pd = gpu.physical_device();
        let sf = gpu.surface_fn();
        let surface = gpu.surface();

        let caps = unsafe { sf.get_physical_device_surface_capabilities(pd, surface) }
            .ctx("vkGetPhysicalDeviceSurfaceCapabilitiesKHR")?;
        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: window_size.0.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: window_size.1.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };
        if extent.width == 0 || extent.height == 0 {
            return Ok(None);
        }

        let mut usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        if !caps.supported_usage_flags.contains(usage) {
            return Err(GpuError::Msg(format!("swapchain does not support usage {usage:?}")));
        }
        let capturable = caps.supported_usage_flags.contains(vk::ImageUsageFlags::TRANSFER_SRC);
        if capturable {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }

        let formats =
            unsafe { sf.get_physical_device_surface_formats(pd, surface) }.ctx("vkGetPhysicalDeviceSurfaceFormatsKHR")?;
        let blittable = |f: &vk::SurfaceFormatKHR| gpu.format_features(f.format).contains(vk::FormatFeatureFlags::BLIT_DST);
        let preferred = [vk::Format::B8G8R8A8_SRGB, vk::Format::R8G8B8A8_SRGB];
        let surface_format = preferred
            .iter()
            .find_map(|&p| {
                formats
                    .iter()
                    .find(|f| f.format == p && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR && blittable(f))
            })
            .or_else(|| formats.iter().find(|f| blittable(f)))
            .copied()
            .ok_or_else(|| GpuError::Msg("no blittable swapchain format".into()))?;

        let modes = unsafe { sf.get_physical_device_surface_present_modes(pd, surface) }
            .ctx("vkGetPhysicalDeviceSurfacePresentModesKHR")?;
        let present_mode = if vsync {
            vk::PresentModeKHR::FIFO // always supported
        } else {
            [vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::IMMEDIATE]
                .into_iter()
                .find(|m| modes.contains(m))
                .unwrap_or(vk::PresentModeKHR::FIFO)
        };

        let mut image_count = caps.min_image_count.max(3);
        if caps.max_image_count != 0 {
            image_count = image_count.min(caps.max_image_count);
        }

        let composite_alpha = [vk::CompositeAlphaFlagsKHR::OPAQUE, vk::CompositeAlphaFlagsKHR::INHERIT]
            .into_iter()
            .find(|&a| caps.supported_composite_alpha.contains(a))
            .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);

        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(image_count)
            .image_format(surface_format.format)
            .image_color_space(surface_format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(composite_alpha)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old);

        let sc = gpu.swapchain_fn();
        let handle = unsafe { sc.create_swapchain(&info, None) }.ctx("vkCreateSwapchainKHR")?;
        let images = match unsafe { sc.get_swapchain_images(handle) } {
            Ok(i) => i,
            Err(e) => {
                unsafe { sc.destroy_swapchain(handle, None) };
                return Err(GpuError::Vk { what: "vkGetSwapchainImagesKHR", result: e });
            }
        };
        let mut views = Vec::with_capacity(images.len());
        for (i, &img) in images.iter().enumerate() {
            gpu.set_name(img, &format!("swapchain[{i}]"));
            let info = vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(surface_format.format)
                .subresource_range(crate::subresource_range(vk::ImageAspectFlags::COLOR));
            match unsafe { gpu.device().create_image_view(&info, None) } {
                Ok(v) => views.push(v),
                Err(e) => {
                    unsafe {
                        for v in views {
                            gpu.device().destroy_image_view(v, None);
                        }
                        sc.destroy_swapchain(handle, None);
                    }
                    return Err(GpuError::Vk { what: "vkCreateImageView", result: e });
                }
            }
        }

        info!(
            "swapchain: {}x{} {:?} {:?}, {} images",
            extent.width,
            extent.height,
            surface_format.format,
            present_mode,
            images.len()
        );
        Ok(Some(Self { handle, images, views, format: surface_format.format, extent, present_mode, capturable }))
    }

    /// # Safety
    /// The GPU must no longer use the swapchain images.
    pub unsafe fn destroy(&mut self, gpu: &Gpu) {
        unsafe {
            for v in self.views.drain(..) {
                gpu.device().destroy_image_view(v, None);
            }
            gpu.swapchain_fn().destroy_swapchain(self.handle, None);
        }
        self.handle = vk::SwapchainKHR::null();
        self.images.clear();
    }
}
