use std::ffi::CStr;

use ash::vk;

use crate::{Gpu, GpuError, Result, VkResultExt};

pub fn create_shader_module(gpu: &Gpu, spirv: &[u8], name: &str) -> Result<vk::ShaderModule> {
    if spirv.len() % 4 != 0 {
        return Err(GpuError::Msg(format!("{name}: SPIR-V size is not a multiple of 4")));
    }
    // Copy into u32s: include_bytes! data is not guaranteed to be aligned.
    let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    let m = unsafe { gpu.device().create_shader_module(&info, None) }.ctx("vkCreateShaderModule")?;
    gpu.set_name(m, name);
    Ok(m)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    Opaque,
    Alpha,
}

/// Everything needed to build a graphics pipeline for dynamic rendering.
/// Viewport and scissor are always dynamic.
pub struct GraphicsPipelineDesc<'a> {
    pub name: &'a str,
    pub layout: vk::PipelineLayout,
    pub vertex: vk::ShaderModule,
    /// `None` for depth-only pipelines.
    pub fragment: Option<vk::ShaderModule>,
    pub vertex_bindings: &'a [vk::VertexInputBindingDescription],
    pub vertex_attributes: &'a [vk::VertexInputAttributeDescription],
    pub color_formats: &'a [vk::Format],
    pub depth_format: vk::Format,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: vk::CompareOp,
    pub depth_bias: Option<(f32, f32)>,
    pub cull: vk::CullModeFlags,
    pub blend: Blend,
}

pub fn create_graphics_pipeline(gpu: &Gpu, d: &GraphicsPipelineDesc<'_>) -> Result<vk::Pipeline> {
    const MAIN: &CStr = c"main";
    let mut stages = vec![vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(d.vertex).name(MAIN)];
    if let Some(fs) = d.fragment {
        stages.push(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(MAIN));
    }
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(d.vertex_bindings)
        .vertex_attribute_descriptions(d.vertex_attributes);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let mut raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(d.cull)
        // glTF triangles are counter-clockwise; our projection flips Y for
        // Vulkan, which keeps them counter-clockwise in framebuffer space.
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    if let Some((constant, slope)) = d.depth_bias {
        raster = raster.depth_bias_enable(true).depth_bias_constant_factor(constant).depth_bias_slope_factor(slope);
    }
    let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(d.depth_test)
        .depth_write_enable(d.depth_write)
        .depth_compare_op(d.depth_compare);
    let attachment = match d.blend {
        Blend::Opaque => vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA),
        Blend::Alpha => vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA),
    };
    let attachments = vec![attachment; d.color_formats.len()];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(d.color_formats)
        .depth_attachment_format(d.depth_format);

    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(d.layout)
        .push_next(&mut rendering);
    let pipeline = unsafe { gpu.device().create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) }
        .map_err(|(_, e)| GpuError::Vk { what: "vkCreateGraphicsPipelines", result: e })?[0];
    gpu.set_name(pipeline, d.name);
    Ok(pipeline)
}
