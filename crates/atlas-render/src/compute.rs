//! Small synchronous compute jobs with a coherent input/output prefix and an
//! optional immutable tail (e.g. inference weights). This bridges CPU consumers
//! such as skinning. Do not use a queue round trip for GPU-only work.
use crate::Renderer;
use atlas_gpu::{
    Buffer, Gpu, GpuError, MemoryKind, Result, VkResultExt, as_bytes, create_shader_module, vk,
};

#[derive(Clone, Copy, Debug)]
pub struct ComputeId(usize);

pub(super) struct Kernel {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    data: Buffer,
    words: usize,
    address: u64,
}

impl Kernel {
    pub(super) fn destroy(&mut self, gpu: &Gpu) {
        unsafe {
            gpu.device().destroy_pipeline(self.pipeline, None);
            gpu.device().destroy_pipeline_layout(self.layout, None);
            self.data.destroy(gpu);
        }
    }
}

impl Renderer {
    /// One workgroup with a device address pushed at offset zero. The buffer is
    /// a fixed number of f32s followed by read-only bytes, both set at creation.
    ///
    /// # Safety
    /// Caller must provide trusted valid SPIR-V obeying this ABI, never
    /// accessing outside that allocation or depending on untrusted indices.
    pub unsafe fn create_compute(
        &mut self,
        name: &str,
        code: &[u8],
        words: usize,
        tail: &[u8],
    ) -> Result<ComputeId> {
        let gpu = &self.gpu;
        let dev = gpu.device();
        let size = words
            .checked_mul(4)
            .and_then(|n| n.checked_add(tail.len()))
            .filter(|_| words > 0)
            .ok_or_else(|| GpuError::Msg("invalid compute buffer size".into()))?;
        let flags =
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let data = Buffer::new(gpu, size as u64, flags, MemoryKind::Upload, name)?;
        let mut kernel = Kernel {
            data,
            words,
            pipeline: vk::Pipeline::null(),
            layout: vk::PipelineLayout::null(),
            address: 0,
        };
        kernel.data.write((words * 4) as u64, tail);
        let create = |k: &mut Kernel| -> Result<()> {
            let range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(8)];
            let desc = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range);
            unsafe {
                k.address = dev.get_buffer_device_address(
                    &vk::BufferDeviceAddressInfo::default().buffer(k.data.buffer),
                );
                k.layout = dev
                    .create_pipeline_layout(&desc, None)
                    .ctx("compute layout")?;
                let module = create_shader_module(gpu, code, name)?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                let info = [vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(k.layout)];
                let pipelines =
                    dev.create_compute_pipelines(vk::PipelineCache::null(), &info, None);
                dev.destroy_shader_module(module, None);
                k.pipeline = pipelines
                    .map_err(|(partial, e)| {
                        for p in partial {
                            dev.destroy_pipeline(p, None);
                        }
                        e
                    })
                    .ctx("compute pipeline")?[0];
                gpu.set_name(k.pipeline, name);
            }
            Ok(())
        };
        if let Err(e) = create(&mut kernel) {
            kernel.destroy(gpu);
            return Err(e);
        }
        let id = ComputeId(self.kernels.len());
        self.kernels.push(kernel);
        Ok(id)
    }

    /// Submit a single workgroup on the renderer queue and wait for its result.
    pub fn compute_in_place(&mut self, id: ComputeId, io: &mut [f32]) -> Result<()> {
        let k = self
            .kernels
            .get_mut(id.0)
            .filter(|k| k.words == io.len())
            .ok_or_else(|| GpuError::Msg("compute job or input size mismatch".into()))?;
        k.data.write(0, io);
        let dev = self.gpu.device();
        self.gpu.immediate_submit(|cmd| unsafe {
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, k.pipeline);
            dev.cmd_push_constants(
                cmd,
                k.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&[k.address]),
            );
            dev.cmd_dispatch(cmd, 1, 1, 1);
            let barriers = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&barriers),
            );
        })?;
        // The submission fence has signaled and Upload memory is coherent.
        unsafe { k.data.read_f32(io) };
        Ok(())
    }
}
