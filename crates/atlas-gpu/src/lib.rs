//! Thin layer over Vulkan 1.3 (via `ash`).
//!
//! Vulkan is the only backend, so there is no RHI abstraction: higher layers
//! use `ash::vk` types directly and this crate only owns the boilerplate —
//! loading, instance/device setup, swapchain, images, error handling.

mod buffer;
mod context;
mod error;
mod image;
mod pipeline;
mod swapchain;

pub use ash;
pub use ash::vk;
pub use buffer::{Buffer, MemoryKind, as_bytes};
pub use context::{Gpu, GpuDesc};
pub use pipeline::{Blend, GraphicsPipelineDesc, create_graphics_pipeline, create_shader_module};
pub use error::{GpuError, Result, VkResultExt};
pub use image::{Image, ImageDesc, subresource_range};
pub use swapchain::Swapchain;
