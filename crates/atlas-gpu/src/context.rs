use std::ffi::{CStr, CString, c_void};

use ash::{Device, Entry, Instance, ext, khr, vk};
use atlas_core::{debug, error, info, warn};
use atlas_platform::SurfaceHandle;
use atlas_sys::DynLib;

use crate::{GpuError, Result, VkResultExt};

const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

pub struct GpuDesc<'a> {
    pub app_name: &'a str,
    /// Enable `VK_LAYER_KHRONOS_validation` if it is installed.
    pub validation: bool,
}

/// Instance, surface, device and the single graphics/compute/present queue.
pub struct Gpu {
    entry: Entry,
    instance: Instance,
    debug: Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    debug_device: Option<ext::debug_utils::Device>,
    surface_fn: khr::surface::Instance,
    surface: vk::SurfaceKHR,
    physical: vk::PhysicalDevice,
    properties: vk::PhysicalDeviceProperties,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    device: Device,
    queue: vk::Queue,
    queue_family: u32,
    swapchain_fn: khr::swapchain::Device,
    // Must outlive every function pointer above; dropped last.
    _lib: DynLib,
}

impl Gpu {
    pub fn new(desc: &GpuDesc<'_>, surface_handle: SurfaceHandle) -> Result<Self> {
        let (entry, lib) = load_entry()?;

        let loader_version = unsafe { entry.try_enumerate_instance_version() }
            .ctx("vkEnumerateInstanceVersion")?
            .unwrap_or(vk::API_VERSION_1_0);
        if loader_version < vk::API_VERSION_1_3 {
            return Err(GpuError::Msg(format!(
                "Vulkan 1.3 is required, the loader only supports {}",
                version_string(loader_version)
            )));
        }

        // --- Instance ---------------------------------------------------
        let layers = unsafe { entry.enumerate_instance_layer_properties() }.ctx("vkEnumerateInstanceLayerProperties")?;
        let has_validation = layers.iter().any(|l| l.layer_name_as_c_str() == Ok(VALIDATION_LAYER));
        let validation = desc.validation && has_validation;
        if desc.validation && !has_validation {
            warn!("validation requested but {VALIDATION_LAYER:?} is not installed");
        }

        let available_exts =
            unsafe { entry.enumerate_instance_extension_properties(None) }.ctx("vkEnumerateInstanceExtensionProperties")?;
        let has_ext = |name: &CStr| available_exts.iter().any(|e| e.extension_name_as_c_str() == Ok(name));

        let platform_surface_ext = match surface_handle {
            SurfaceHandle::Xcb { .. } => khr::xcb_surface::NAME,
            SurfaceHandle::Win32 { .. } => khr::win32_surface::NAME,
        };
        let mut instance_exts = vec![khr::surface::NAME, platform_surface_ext];
        for &e in &instance_exts {
            if !has_ext(e) {
                return Err(GpuError::Msg(format!("missing instance extension {e:?}")));
            }
        }
        let debug_utils = validation && has_ext(ext::debug_utils::NAME);
        if debug_utils {
            instance_exts.push(ext::debug_utils::NAME);
        }

        let app_name = CString::new(desc.app_name).unwrap_or_default();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .engine_name(c"atlas")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_3);
        let layer_ptrs: Vec<_> = if validation { vec![VALIDATION_LAYER.as_ptr()] } else { vec![] };
        let ext_ptrs: Vec<_> = instance_exts.iter().map(|e| e.as_ptr()).collect();

        let mut debug_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                // INFO is mostly loader chatter; enable it when debugging layers.
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(debug_callback));

        let mut instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layer_ptrs)
            .enabled_extension_names(&ext_ptrs);
        if debug_utils {
            // Also captures messages from vkCreateInstance / vkDestroyInstance.
            instance_info = instance_info.push_next(&mut debug_info);
        }
        let instance = unsafe { entry.create_instance(&instance_info, None) }.ctx("vkCreateInstance")?;

        // Everything created from here on is destroyed by `Drop` via this guard
        // if a later step fails.
        let mut guard = InstanceGuard { instance: Some(instance.clone()), debug: None, surface: None };

        if debug_utils {
            let f = ext::debug_utils::Instance::new(&entry, &instance);
            let m = unsafe { f.create_debug_utils_messenger(&debug_info, None) }.ctx("vkCreateDebugUtilsMessengerEXT")?;
            guard.debug = Some((f, m));
        }

        // --- Surface ----------------------------------------------------
        let surface_fn = khr::surface::Instance::new(&entry, &instance);
        let surface = unsafe { create_surface(&entry, &instance, surface_handle) }?;
        guard.surface = Some((surface_fn.clone(), surface));

        // --- Physical device -------------------------------------------
        let candidates = unsafe { instance.enumerate_physical_devices() }.ctx("vkEnumeratePhysicalDevices")?;
        let mut best: Option<(u32, vk::PhysicalDevice, u32)> = None;
        for pd in candidates {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let name = props.device_name_as_c_str().unwrap_or(c"?").to_string_lossy();
            match unsafe { evaluate_device(&instance, &surface_fn, surface, pd, &props) } {
                Ok((score, qf)) => {
                    info!("GPU candidate: {name} ({:?}, Vulkan {})", props.device_type, version_string(props.api_version));
                    if best.is_none_or(|(s, _, _)| score > s) {
                        best = Some((score, pd, qf));
                    }
                }
                Err(why) => info!("GPU rejected: {name}: {why}"),
            }
        }
        let Some((_, physical, queue_family)) = best else {
            return Err(GpuError::Msg("no GPU supports the features atlas requires (Vulkan 1.3, see log)".into()));
        };
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        let memory_properties = unsafe { instance.get_physical_device_memory_properties(physical) };
        info!(
            "using GPU: {} (driver {:#x}, Vulkan {})",
            properties.device_name_as_c_str().unwrap_or(c"?").to_string_lossy(),
            properties.driver_version,
            version_string(properties.api_version),
        );

        // --- Device -----------------------------------------------------
        let mut f12 = required_vk12_features();
        let mut f13 = required_vk13_features();
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut f13);
        let priorities = [1.0];
        let queue_infos = [vk::DeviceQueueCreateInfo::default().queue_family_index(queue_family).queue_priorities(&priorities)];
        let device_exts = [khr::swapchain::NAME.as_ptr()];
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&device_exts)
            .push_next(&mut features);
        let device = unsafe { instance.create_device(physical, &device_info, None) }.ctx("vkCreateDevice")?;

        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let swapchain_fn = khr::swapchain::Device::new(&instance, &device);
        let debug_device = debug_utils.then(|| ext::debug_utils::Device::new(&instance, &device));

        // Success: hand ownership from the guard to `Gpu`.
        let debug = guard.debug.take();
        guard.surface = None;
        guard.instance = None;
        drop(guard);

        Ok(Self {
            entry,
            instance,
            debug,
            debug_device,
            surface_fn,
            surface,
            physical,
            properties,
            memory_properties,
            device,
            queue,
            queue_family,
            swapchain_fn,
            _lib: lib,
        })
    }

    pub fn entry(&self) -> &Entry {
        &self.entry
    }
    pub fn instance(&self) -> &Instance {
        &self.instance
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn physical_device(&self) -> vk::PhysicalDevice {
        self.physical
    }
    pub fn properties(&self) -> &vk::PhysicalDeviceProperties {
        &self.properties
    }
    pub fn queue(&self) -> vk::Queue {
        self.queue
    }
    pub fn queue_family(&self) -> u32 {
        self.queue_family
    }
    pub fn surface(&self) -> vk::SurfaceKHR {
        self.surface
    }
    pub fn surface_fn(&self) -> &khr::surface::Instance {
        &self.surface_fn
    }
    pub fn swapchain_fn(&self) -> &khr::swapchain::Device {
        &self.swapchain_fn
    }

    pub fn find_memory_type(&self, type_bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        let mp = &self.memory_properties;
        (0..mp.memory_type_count)
            .find(|&i| type_bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(flags))
    }

    pub fn format_features(&self, format: vk::Format) -> vk::FormatFeatureFlags {
        unsafe { self.instance.get_physical_device_format_properties(self.physical, format) }.optimal_tiling_features
    }

    /// Labels an object for validation messages and GPU debuggers (no-op without validation).
    pub fn set_name<H: vk::Handle>(&self, handle: H, name: &str) {
        if let Some(d) = &self.debug_device {
            let name = CString::new(name).unwrap_or_default();
            let info = vk::DebugUtilsObjectNameInfoEXT::default().object_handle(handle).object_name(&name);
            unsafe {
                let _ = d.set_debug_utils_object_name(&info);
            }
        }
    }

    /// Records commands with `f`, submits them and waits for completion.
    /// For startup uploads and other rare, blocking work.
    pub fn immediate_submit(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        let dev = &self.device;
        unsafe {
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(self.queue_family)
                .flags(vk::CommandPoolCreateFlags::TRANSIENT);
            let pool = dev.create_command_pool(&pool_info, None).ctx("vkCreateCommandPool")?;
            let result = (|| -> Result<()> {
                let alloc = vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                let cmd = dev.allocate_command_buffers(&alloc).ctx("vkAllocateCommandBuffers")?[0];
                let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                dev.begin_command_buffer(cmd, &begin).ctx("vkBeginCommandBuffer")?;
                f(cmd);
                dev.end_command_buffer(cmd).ctx("vkEndCommandBuffer")?;
                let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).ctx("vkCreateFence")?;
                let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                let submit = vk::SubmitInfo2::default().command_buffer_infos(&cmds);
                let r = dev
                    .queue_submit2(self.queue, &[submit], fence)
                    .ctx("vkQueueSubmit2")
                    .and_then(|_| dev.wait_for_fences(&[fence], true, u64::MAX).ctx("vkWaitForFences"));
                dev.destroy_fence(fence, None);
                r
            })();
            dev.destroy_command_pool(pool, None);
            result
        }
    }

    pub fn wait_idle(&self) {
        if let Err(e) = unsafe { self.device.device_wait_idle() } {
            error!("vkDeviceWaitIdle failed: {e}");
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.surface_fn.destroy_surface(self.surface, None);
            if let Some((f, m)) = self.debug.take() {
                f.destroy_debug_utils_messenger(m, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

/// Destroys partially created instance-level objects if `Gpu::new` fails.
/// (ash handles are cheap clones of a function table + handle.)
struct InstanceGuard {
    instance: Option<Instance>,
    debug: Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    surface: Option<(khr::surface::Instance, vk::SurfaceKHR)>,
}

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        unsafe {
            if let Some((f, s)) = self.surface.take() {
                f.destroy_surface(s, None);
            }
            if let Some((f, m)) = self.debug.take() {
                f.destroy_debug_utils_messenger(m, None);
            }
            if let Some(i) = self.instance.take() {
                i.destroy_instance(None);
            }
        }
    }
}

fn load_entry() -> Result<(Entry, DynLib)> {
    #[cfg(target_os = "linux")]
    const NAMES: &[&str] = &["libvulkan.so.1", "libvulkan.so"];
    #[cfg(windows)]
    const NAMES: &[&str] = &["vulkan-1.dll"];

    let lib = DynLib::open(NAMES).map_err(|e| GpuError::Msg(format!("Vulkan loader not found: {e}")))?;
    let gipa: vk::PFN_vkGetInstanceProcAddr = unsafe { lib.sym("vkGetInstanceProcAddr\0") }
        .ok_or_else(|| GpuError::Msg(format!("{}: missing vkGetInstanceProcAddr", lib.name())))?;
    let entry = unsafe { Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: gipa }) };
    Ok((entry, lib))
}

unsafe fn create_surface(entry: &Entry, instance: &Instance, handle: SurfaceHandle) -> Result<vk::SurfaceKHR> {
    match handle {
        SurfaceHandle::Xcb { connection, window, .. } => {
            let f = khr::xcb_surface::Instance::new(entry, instance);
            let info = vk::XcbSurfaceCreateInfoKHR::default().connection(connection).window(window);
            unsafe { f.create_xcb_surface(&info, None) }.ctx("vkCreateXcbSurfaceKHR")
        }
        SurfaceHandle::Win32 { hinstance, hwnd } => {
            let f = khr::win32_surface::Instance::new(entry, instance);
            let info = vk::Win32SurfaceCreateInfoKHR::default()
                .hinstance(hinstance as vk::HINSTANCE)
                .hwnd(hwnd as vk::HWND);
            unsafe { f.create_win32_surface(&info, None) }.ctx("vkCreateWin32SurfaceKHR")
        }
    }
}

fn required_vk12_features<'a>() -> vk::PhysicalDeviceVulkan12Features<'a> {
    vk::PhysicalDeviceVulkan12Features::default()
        .timeline_semaphore(true)
        .buffer_device_address(true)
        .scalar_block_layout(true)
        .descriptor_indexing(true)
        .runtime_descriptor_array(true)
        .descriptor_binding_partially_bound(true)
        .descriptor_binding_sampled_image_update_after_bind(true)
        .descriptor_binding_storage_image_update_after_bind(true)
        .descriptor_binding_storage_buffer_update_after_bind(true)
        .shader_sampled_image_array_non_uniform_indexing(true)
}

fn required_vk13_features<'a>() -> vk::PhysicalDeviceVulkan13Features<'a> {
    vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true).synchronization2(true)
}

/// Returns `(score, queue_family)` or the reason the device is unusable.
unsafe fn evaluate_device(
    instance: &Instance,
    surface_fn: &khr::surface::Instance,
    surface: vk::SurfaceKHR,
    pd: vk::PhysicalDevice,
    props: &vk::PhysicalDeviceProperties,
) -> std::result::Result<(u32, u32), String> {
    if props.api_version < vk::API_VERSION_1_3 {
        return Err(format!("Vulkan {} < 1.3", version_string(props.api_version)));
    }

    let exts = unsafe { instance.enumerate_device_extension_properties(pd) }.map_err(|e| e.to_string())?;
    if !exts.iter().any(|e| e.extension_name_as_c_str() == Ok(khr::swapchain::NAME)) {
        return Err("no VK_KHR_swapchain".into());
    }

    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut f13);
    unsafe { instance.get_physical_device_features2(pd, &mut f2) };

    let req12 = required_vk12_features();
    let req13 = required_vk13_features();
    let mut missing = Vec::new();
    macro_rules! check {
        ($have:ident, $req:ident: $($field:ident),*) => {$(
            if $req.$field == vk::TRUE && $have.$field != vk::TRUE {
                missing.push(stringify!($field));
            }
        )*};
    }
    check!(f12, req12: timeline_semaphore, buffer_device_address, scalar_block_layout, descriptor_indexing,
        runtime_descriptor_array, descriptor_binding_partially_bound,
        descriptor_binding_sampled_image_update_after_bind, descriptor_binding_storage_image_update_after_bind,
        descriptor_binding_storage_buffer_update_after_bind, shader_sampled_image_array_non_uniform_indexing);
    check!(f13, req13: dynamic_rendering, synchronization2);
    if !missing.is_empty() {
        return Err(format!("missing features: {}", missing.join(", ")));
    }

    let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    let wanted = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
    let qf = families
        .iter()
        .enumerate()
        .filter(|(_, f)| f.queue_flags.contains(wanted))
        .map(|(i, _)| i as u32)
        .find(|&i| unsafe { surface_fn.get_physical_device_surface_support(pd, i, surface) }.unwrap_or(false))
        .ok_or("no graphics+compute queue that can present")?;

    let score = match props.device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => 1000,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 500,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 200,
        vk::PhysicalDeviceType::CPU => 100,
        _ => 0,
    };
    Ok((score, qf))
}

fn version_string(v: u32) -> String {
    format!("{}.{}.{}", vk::api_version_major(v), vk::api_version_minor(v), vk::api_version_patch(v))
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    let msg = unsafe { data.as_ref().and_then(|d| d.message_as_c_str()) }
        .map(|m| m.to_string_lossy())
        .unwrap_or_default();
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        error!("[vulkan] {msg}");
    } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
        warn!("[vulkan] {msg}");
    } else {
        debug!("[vulkan] {msg}");
    }
    vk::FALSE
}
