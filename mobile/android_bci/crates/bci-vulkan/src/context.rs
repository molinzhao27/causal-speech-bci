//! One blocking compute queue per engine. A Batch exclusively borrows its
//! context. Mapped pointers never escape, and all command inputs are retained
//! through the wait (including on a failed submission or fence wait).
use crate::{backend, invalid, BackendCapabilities, BciError, Result, RuntimeConfig};
use ash::vk;
use std::{
    collections::HashMap,
    io::Cursor,
    mem::ManuallyDrop,
    sync::{atomic::Ordering, Arc},
};

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));

struct Owned<T: Copy> {
    device: Arc<Device>,
    handle: T,
    destroy: unsafe fn(&ash::Device, T, Option<&vk::AllocationCallbacks<'_>>),
}
impl<T: Copy> Drop for Owned<T> {
    fn drop(&mut self) {
        unsafe {
            (self.destroy)(&self.device.raw, self.handle, None);
        }
    }
}
// Keep each successfully created Vulkan object in a guard before attempting
// the next fallible operation. Command buffers and descriptor sets are freed
// by their parent pools.
macro_rules! owned {
    ($device:expr,$handle:expr,$destroy:ident) => {
        Owned {
            device: Arc::clone($device),
            handle: $handle,
            destroy: ash::Device::$destroy,
        }
    };
}
macro_rules! bind {
    ($($x:expr),* $(,)?) => {&[$(Option::<&$crate::context::Buffer>::from($x)),*]}
}

mod buffer;
mod cache;
mod device;
mod probes;
pub(crate) use buffer::{Buffer, Memory};
use cache::Cache;
pub(crate) use device::Device;
pub use device::{enable_validation, validation_counts};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Kernel {
    name: &'static str,
    op: u32,
    bits: u32,
    fusion: u32,
}
pub(crate) fn k(name: &'static str, op: u32) -> Kernel {
    Kernel {
        name,
        op,
        bits: 16,
        fusion: 0,
    }
}
impl Kernel {
    pub fn bits(self, bits: u32) -> Self {
        Self { bits, ..self }
    }
    pub fn fusion(self, fusion: u32) -> Self {
        Self { fusion, ..self }
    }
    fn local_size(self, warp: u32) -> u32 {
        // Shared tiles use every invocation, including on forced-16 devices.
        // The narrow Qwen kernels (fusion 1) still use one logical warp.
        match (self.name, self.op, self.fusion) {
            ("gemv_gemm" | "gemv_gemm_half_in" | "gemv_gemm_half_out", 1 | 4, _)
            | ("fettuccine_unet", 4, _)
            | ("sirloin_revision", 5, _)
            | ("sirloin_attention", 3, _)
            | ("qwen35_attention", 6, _)
            | ("qwen35_projection", 1..=3, 0) => 128,
            _ => warp,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct PipelineKey {
    kernel: Kernel,
    variant: usize,
    local_size: u32,
}
pub(crate) type Grid = [u32; 3];
pub(crate) fn elements(n: u32) -> Grid {
    let groups = n.div_ceil(32);
    let y = groups.div_ceil(65535).max(1);
    [groups.div_ceil(y), y, 1]
}
const SETS_PER_POOL: usize = 512;
const COMPUTE: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;
const BIND_POINT: vk::PipelineBindPoint = vk::PipelineBindPoint::COMPUTE;

/// Device capabilities alone never authorize an optional inference path.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Features {
    pub fp16_activations: bool,
    pub native_half_mul: bool,
    pub coopmat_enabled: bool,
}

// Keep everything a submitted command can reference together. Each Owned
// handle also keeps the device, instance and dynamic loader alive.
struct CommandResources {
    // Destruction follows declaration order, with the command pool first.
    pool: Owned<vk::CommandPool>,
    fence: Owned<vk::Fence>,
    timestamps: Option<Owned<vk::QueryPool>>,
    pipelines: HashMap<PipelineKey, Owned<vk::Pipeline>>,
    pools: Vec<Owned<vk::DescriptorPool>>,
    layout: Owned<vk::PipelineLayout>,
    descriptors: Owned<vk::DescriptorSetLayout>,
    cache: Cache,
    dummy: Buffer,
    staging: Option<Buffer>,
    retained: HashMap<u64, Buffer>,
}

pub(crate) struct VkContext {
    pub gpu: Arc<Device>,
    resources: ManuallyDrop<CommandResources>,
    cmd: vk::CommandBuffer,
    sets: HashMap<[u64; 8], vk::DescriptorSet>,
    saved_pipelines: usize,
    pending: bool,
    software_half: bool,
    features: Features,
    pub submissions: u64,
    #[cfg(test)]
    pub(super) fault: Option<(bool, vk::Result)>,
}
impl Drop for VkContext {
    fn drop(&mut self) {
        self.idle();
        if self.pending {
            // Both idle waits failed without device loss. There is no safe
            // point to unmap memory or destroy any in-flight object. Leave
            // the resources (including their device references) alive.
            return;
        }
        self.save_cache();
        // SAFETY: The only manual drop, after completion or device loss.
        // No field of resources is accessed after this point.
        unsafe { ManuallyDrop::drop(&mut self.resources) }
    }
}
impl VkContext {
    pub fn new(cfg: &RuntimeConfig, engine: &str) -> Result<Self> {
        Self::with_device(Device::create(cfg)?, cfg, engine)
    }
    pub(super) fn with_device(gpu: Arc<Device>, cfg: &RuntimeConfig, engine: &str) -> Result<Self> {
        let device = &gpu.raw;
        // All objects use the same logical device. The pool owns cmd.
        let (pool, cmd, fence, timestamps, descriptors, layout) = unsafe {
            let pool = owned!(
                &gpu,
                gpu.check(
                    "create command pool",
                    device.create_command_pool(
                        &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
                        None
                    )
                )?,
                destroy_command_pool
            );
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool.handle)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd = gpu.check(
                "allocate command buffer",
                device.allocate_command_buffers(&alloc),
            )?[0];
            let fence = owned!(
                &gpu,
                gpu.check(
                    "create fence",
                    device.create_fence(&vk::FenceCreateInfo::default(), None)
                )?,
                destroy_fence
            );
            let timestamps = if gpu.timestamp_bits > 0 {
                let info = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(3);
                Some(owned!(
                    &gpu,
                    gpu.check("create timestamps", device.create_query_pool(&info, None))?,
                    destroy_query_pool
                ))
            } else {
                None
            };
            let bindings = std::array::from_fn::<_, 8, _>(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(COMPUTE)
            });
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let descriptors = owned!(
                &gpu,
                gpu.check(
                    "create SSBO layout",
                    device.create_descriptor_set_layout(&info, None)
                )?,
                destroy_descriptor_set_layout
            );
            let layouts = [descriptors.handle];
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(COMPUTE)
                .size(128)];
            let info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&layouts)
                .push_constant_ranges(&ranges);
            let layout = owned!(
                &gpu,
                gpu.check(
                    "create pipeline layout",
                    device.create_pipeline_layout(&info, None)
                )?,
                destroy_pipeline_layout
            );
            (pool, cmd, fence, timestamps, descriptors, layout)
        };
        let cache = Cache::new(&gpu, cfg, engine)?;
        let dummy = gpu.host(32u32)?;
        dummy.clear()?;
        let software_half = !gpu.caps.has_rounding_rte
            || std::env::var_os("BCI_VULKAN_FORCE_SOFTWARE_HALF").is_some_and(|v| v == "1");
        let resources = CommandResources {
            pool,
            fence,
            timestamps,
            pipelines: HashMap::new(),
            pools: Vec::new(),
            layout,
            descriptors,
            cache,
            dummy,
            staging: None,
            retained: HashMap::new(),
        };
        let mut ctx = Self {
            gpu,
            resources: ManuallyDrop::new(resources),
            cmd,
            sets: HashMap::new(),
            saved_pipelines: 0,
            pending: false,
            software_half,
            features: Features::default(),
            submissions: 0,
            #[cfg(test)]
            fault: None,
        };
        ctx.startup_probes(cfg)?;
        Ok(ctx)
    }
    #[cfg(test)]
    pub fn resource_counts(&self) -> (usize, u64, usize) {
        (
            self.resources.pipelines.len(),
            self.gpu.serial.load(Ordering::Relaxed),
            self.sets.len(),
        )
    }
    pub fn caps(&self) -> BackendCapabilities {
        let mut c = self.gpu.caps.clone();
        c.has_coopmat = self.features.coopmat_enabled;
        c.has_rounding_rte = !self.software_half;
        c
    }
    pub fn features(&self) -> Features {
        self.features
    }
    pub fn record(&mut self) -> Result<Batch<'_>> {
        let mut b = Batch {
            ctx: self,
            #[cfg(test)]
            barriers: 0,
            indirect: None,
            elapsed: 0.0,
            encode_marker: false,
            encode_ms: 0.0,
        };
        b.begin()?;
        Ok(b)
    }
    pub fn prewarm(&mut self, key: Kernel) -> Result<()> {
        self.pipeline(key).map(|_| ())
    }
    pub fn save_cache(&mut self) {
        // Cache I/O is optional. Retry failures on teardown and avoid a
        // second disk write if no new pipelines were compiled since open.
        let count = self.resources.pipelines.len();
        if count != self.saved_pipelines && matches!(self.resources.cache.save(), Ok(true)) {
            self.saved_pipelines = count;
        }
    }
    fn pipeline_key(&self, key: Kernel) -> PipelineKey {
        let gpu = &self.gpu;
        let variant = usize::from(!self.software_half) * 4
            + usize::from(!gpu.shuffle) * 2
            + usize::from(gpu.force16);
        PipelineKey {
            kernel: key,
            variant,
            local_size: if key.name == "coopmat" {
                // The KHR tile belongs to a single *physical* subgroup,
                // including on 16-wide Mali devices.
                gpu.caps.subgroup_size
            } else {
                key.local_size(gpu.local_size)
            },
        }
    }
    fn pipeline(&mut self, key: Kernel) -> Result<vk::Pipeline> {
        let pipeline_key = self.pipeline_key(key);
        if let Some(p) = self.resources.pipelines.get(&pipeline_key) {
            return Ok(p.handle);
        }
        let shader = SHADERS
            .iter()
            .find(|x| x.0 == key.name)
            .ok_or_else(|| backend(format!("Missing shader {}", key.name)))?;
        self.compile_pipeline(pipeline_key, shader.1[pipeline_key.variant])
    }
    fn compile_pipeline(&mut self, pipeline_key: PipelineKey, code: &[u8]) -> Result<vk::Pipeline> {
        let gpu = &self.gpu;
        let key = pipeline_key.kernel;
        let words = ash::util::read_spv(&mut Cursor::new(code))?;
        let info = vk::ShaderModuleCreateInfo::default().code(&words);
        let module = owned!(
            gpu,
            gpu.check("create shader module", unsafe {
                gpu.raw.create_shader_module(&info, None)
            })?,
            destroy_shader_module
        );
        let values = [
            key.bits,
            key.fusion,
            key.op,
            pipeline_key.local_size,
            u32::from(self.software_half),
            u32::from(self.features.native_half_mul),
        ];
        let entries = std::array::from_fn::<_, 6, _>(|id| vk::SpecializationMapEntry {
            constant_id: id as u32,
            offset: id as u32 * 4,
            size: 4,
        });
        let compact = matches!(key.name, "gemv_gemm_half_in" | "gemv_gemm_half_out");
        let spec = vk::SpecializationInfo::default()
            .map_entries(&entries[..5 + usize::from(compact)])
            .data(buffer::bytes(&values));
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(COMPUTE)
            .module(module.handle)
            .name(c"main")
            .specialization_info(&spec);
        if gpu.full {
            stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        }
        let info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.resources.layout.handle)];
        let pipeline = match unsafe {
            gpu.raw
                .create_compute_pipelines(self.resources.cache.handle.handle, &info, None)
        } {
            Ok(p) => p[0],
            Err((partial, err)) => {
                for p in partial {
                    if p != vk::Pipeline::null() {
                        unsafe {
                            gpu.raw.destroy_pipeline(p, None);
                        }
                    }
                }
                return gpu.check(&format!("create {key:?}"), Err(err));
            }
        };
        self.resources
            .pipelines
            .insert(pipeline_key, owned!(gpu, pipeline, destroy_pipeline));
        Ok(pipeline)
    }
    fn retain(&mut self, buf: &Buffer) -> Result<()> {
        if !Arc::ptr_eq(&buf.0.buffer.device, &self.gpu) {
            return Err(invalid("Buffer belongs to a different Vulkan device"));
        }
        self.resources
            .retained
            .entry(buf.0.serial)
            .or_insert_with(|| buf.clone());
        Ok(())
    }
    fn descriptor_set(&mut self, bindings: &[Option<&Buffer>]) -> Result<vk::DescriptorSet> {
        if bindings.len() > 8 {
            return Err(invalid("At most eight SSBOs per dispatch"));
        }
        let mut key = [0; 8];
        let mut infos = [vk::DescriptorBufferInfo::default(); 8];
        let dummy = self.resources.dummy.clone();
        for i in 0..8 {
            let buf = bindings.get(i).copied().flatten().unwrap_or(&dummy);
            self.retain(buf)?;
            key[i] = buf.0.serial;
            infos[i] = vk::DescriptorBufferInfo::default()
                .buffer(buf.0.buffer.handle)
                .offset(0)
                .range(buf.size());
        }
        if let Some(&set) = self.sets.get(&key) {
            return Ok(set);
        }
        let gpu = &self.gpu;
        let index = self.sets.len() / SETS_PER_POOL;
        if index >= self.resources.pools.len() {
            let sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 8 * SETS_PER_POOL as u32,
            }];
            let info = vk::DescriptorPoolCreateInfo::default()
                .pool_sizes(&sizes)
                .max_sets(SETS_PER_POOL as u32);
            self.resources.pools.push(owned!(
                gpu,
                gpu.check("create descriptor pool", unsafe {
                    gpu.raw.create_descriptor_pool(&info, None)
                })?,
                destroy_descriptor_pool
            ));
        }
        let layouts = [self.resources.descriptors.handle];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.resources.pools[index].handle)
            .set_layouts(&layouts);
        let set = gpu.check("allocate descriptor set", unsafe {
            gpu.raw.allocate_descriptor_sets(&info)
        })?[0];
        let writes = std::array::from_fn::<_, 8, _>(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&infos[i]))
        });
        unsafe {
            gpu.raw.update_descriptor_sets(&writes, &[]);
        }
        self.sets.insert(key, set);
        Ok(set)
    }
    fn idle(&mut self) {
        if !self.pending {
            return;
        }
        let gpu = &self.gpu;
        // There is only one queue. A host allocation error from the device
        // wait does not imply completion, so try that queue directly as well.
        // If both waits fail, retain the submission for drain() on retry.
        let drained = gpu
            .healthy()
            .and_then(|()| gpu.check("device wait idle", unsafe { gpu.raw.device_wait_idle() }))
            .or_else(|_| {
                gpu.healthy()?;
                gpu.check("queue wait idle", unsafe {
                    gpu.raw.queue_wait_idle(gpu.queue)
                })
            });
        self.pending = !matches!(drained, Ok(()) | Err(BciError::DeviceLost(_)));
    }
    pub(crate) fn drain(&mut self) -> Result<()> {
        self.gpu.healthy()?;
        if !self.pending {
            return Ok(());
        }
        #[cfg(test)]
        let fault = self.fault.take_if(|f| f.0).map(|(_, e)| e);
        #[cfg(not(test))]
        let fault: Option<vk::Result> = None;
        let r = fault.map_or_else(
            || unsafe {
                self.gpu
                    .raw
                    .wait_for_fences(&[self.resources.fence.handle], true, u64::MAX)
            },
            Err,
        );
        if let Err(e) = self.gpu.check("wait_for_fences", r) {
            // A failed wait may still have work in flight. Do not release
            // the submitted buffers until after this blocking fallback.
            self.idle();
            self.gpu.healthy()?;
            return Err(e);
        }
        self.pending = false;
        Ok(())
    }
    pub fn fill(&mut self, dst: &Buffer, off: u64, src: &[u8]) -> Result<()> {
        dst.check(off, src.len() as u64)?;
        if dst.mapped() {
            return dst.write(src, off as usize);
        }
        if off % 4 != 0 {
            return Err(invalid("Unaligned transfer offset"));
        }
        if self.resources.staging.is_none() {
            self.resources.staging = Some(self.gpu.allocate(
                (8 << 20).min(self.gpu.caps.max_storage_buffer_range),
                Memory::Host,
            )?);
        }
        let staging = self.resources.staging.as_ref().unwrap().clone();
        for (i, chunk) in src.chunks(staging.size() as usize).enumerate() {
            staging.write(chunk, 0)?;
            let mut b = self.record()?;
            b.copy(
                &staging,
                dst,
                (chunk.len() as u64).next_multiple_of(4),
                0,
                off + i as u64 * staging.size(),
            )?;
            b.submit()?;
        }
        Ok(())
    }
}

struct Indirect {
    control: Buffer,
    first: u32,
    count_word: u32,
    grids: Vec<Grid>,
}
pub(crate) struct Batch<'a> {
    ctx: &'a mut VkContext,
    #[cfg(test)]
    pub(super) barriers: usize,
    indirect: Option<Indirect>,
    elapsed: f64,
    encode_marker: bool,
    encode_ms: f64,
}
impl Drop for Batch<'_> {
    fn drop(&mut self) {
        self.ctx.idle();
        if !self.ctx.pending {
            self.ctx.resources.retained.clear();
        }
    }
}
fn timestamp_delta(start: u64, end: u64, bits: u32) -> u64 {
    end.wrapping_sub(start)
        & if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        }
}
impl Batch<'_> {
    pub fn features(&self) -> Features {
        self.ctx.features()
    }
    pub fn gpu(&self) -> &Arc<Device> {
        &self.ctx.gpu
    }
    /// Attribute the prefix of the first live search slice to the encoder
    /// without submitting the command buffer or waiting for a host fence.
    pub fn mark_encode_end(&mut self) {
        let s = &self.ctx;
        if let Some(t) = &s.resources.timestamps {
            unsafe {
                s.gpu.raw.cmd_write_timestamp(
                    s.cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    t.handle,
                    2,
                );
            }
        }
        self.encode_marker = true;
    }
    fn begin(&mut self) -> Result<()> {
        let s = &mut self.ctx;
        s.drain()?;
        s.resources.retained.clear();
        let gpu = &s.gpu;
        let d = &gpu.raw;
        unsafe {
            gpu.check(
                "reset command pool",
                d.reset_command_pool(s.resources.pool.handle, vk::CommandPoolResetFlags::empty()),
            )?;
            if gpu.stale.swap(false, Ordering::AcqRel) {
                s.sets.clear();
                for p in &s.resources.pools {
                    gpu.check(
                        "reset descriptor pool",
                        d.reset_descriptor_pool(p.handle, vk::DescriptorPoolResetFlags::empty()),
                    )?;
                }
            }
            let info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            gpu.check("begin command buffer", d.begin_command_buffer(s.cmd, &info))?;
            if let Some(t) = &s.resources.timestamps {
                // Reset the optional encoder boundary alongside the two
                // endpoint queries, before the first compute dispatch.
                d.cmd_reset_query_pool(s.cmd, t.handle, 0, 3);
                d.cmd_write_timestamp(s.cmd, vk::PipelineStageFlags::TOP_OF_PIPE, t.handle, 0);
            }
        }
        Ok(())
    }
    // Record dependencies immediately before their consumer. In particular
    // the first indirect grid can be written by a *direct* prefill dispatch.
    fn barrier(&mut self, indirect: bool) {
        #[cfg(test)]
        {
            self.barriers += 1;
        }
        let s = &self.ctx;
        let d = &s.gpu.raw;
        use vk::{AccessFlags as A, PipelineStageFlags as P};
        let mut stages = P::COMPUTE_SHADER | P::TRANSFER;
        let write = A::SHADER_WRITE | A::TRANSFER_WRITE;
        let mut all = write | A::SHADER_READ | A::TRANSFER_READ;
        if indirect {
            stages |= P::DRAW_INDIRECT;
            all |= A::INDIRECT_COMMAND_READ;
        }
        unsafe {
            if s.gpu.sync2 {
                let stage2 = vk::PipelineStageFlags2::from_raw(stages.as_raw() as u64);
                let m = [vk::MemoryBarrier2::default()
                    .src_stage_mask(stage2)
                    .dst_stage_mask(stage2)
                    .src_access_mask(vk::AccessFlags2::from_raw(write.as_raw() as u64))
                    .dst_access_mask(vk::AccessFlags2::from_raw(all.as_raw() as u64))];
                d.cmd_pipeline_barrier2(s.cmd, &vk::DependencyInfo::default().memory_barriers(&m));
            } else {
                let m = [vk::MemoryBarrier::default()
                    .src_access_mask(write)
                    .dst_access_mask(all)];
                d.cmd_pipeline_barrier(
                    s.cmd,
                    stages,
                    stages,
                    vk::DependencyFlags::empty(),
                    &m,
                    &[],
                    &[],
                );
            }
        }
    }
    pub fn indirect(&mut self, control: &Buffer, first: u32, count_word: u32) -> Result<()> {
        if self.indirect.is_some()
            || !control.mapped()
            || count_word >= first
            || first as u64 * 4 + 64 * 12 > control.size()
        {
            return Err(invalid("Invalid indirect command space"));
        }
        self.ctx.retain(control)?;
        self.indirect = Some(Indirect {
            control: control.clone(),
            first,
            count_word,
            grids: Vec::with_capacity(64),
        });
        Ok(())
    }
    pub fn direct(&mut self) -> Result<()> {
        if let Some(ind) = self.indirect.take() {
            ind.control
                .write(ind.grids.as_flattened(), ind.first as usize)?;
            ind.control
                .write(&[ind.grids.len() as u32], ind.count_word as usize)?;
        }
        Ok(())
    }
    pub fn dispatch(
        &mut self,
        key: Kernel,
        bindings: &[Option<&Buffer>],
        args: &[u32],
        grid: Grid,
    ) -> Result<()> {
        self.barrier(self.indirect.is_some());
        self.dispatch_independent(key, bindings, args, grid)
    }
    /// The first dispatch in a group must use `dispatch`. Subsequent
    /// dispatches may share inputs but must touch disjoint output ranges.
    pub fn dispatch_independent(
        &mut self,
        key: Kernel,
        bindings: &[Option<&Buffer>],
        args: &[u32],
        grid: Grid,
    ) -> Result<()> {
        if args.len() > 32
            || grid
                .iter()
                .zip(self.ctx.gpu.props.limits.max_compute_work_group_count)
                .any(|(&a, b)| a > b)
        {
            return Err(invalid("Oversized Vulkan dispatch or push constants"));
        }
        let pipeline = self.ctx.pipeline(key)?;
        let set = self.ctx.descriptor_set(bindings)?;
        let mut push = [0u32; 32];
        push[..args.len()].copy_from_slice(args);
        let s = &self.ctx;
        let d = &s.gpu.raw;
        unsafe {
            d.cmd_bind_pipeline(s.cmd, BIND_POINT, pipeline);
            d.cmd_bind_descriptor_sets(
                s.cmd,
                BIND_POINT,
                s.resources.layout.handle,
                0,
                &[set],
                &[],
            );
            d.cmd_push_constants(
                s.cmd,
                s.resources.layout.handle,
                COMPUTE,
                0,
                buffer::bytes(&push),
            );
            if let Some(ind) = &mut self.indirect {
                let id = ind
                    .grids
                    .iter()
                    .position(|g| *g == grid)
                    .unwrap_or(ind.grids.len());
                if id >= 64 {
                    return Err(invalid("Too many indirect dispatch grids"));
                }
                if id == ind.grids.len() {
                    ind.grids.push(grid);
                }
                d.cmd_dispatch_indirect(
                    s.cmd,
                    ind.control.0.buffer.handle,
                    ind.first as u64 * 4 + id as u64 * 12,
                );
            } else {
                d.cmd_dispatch(s.cmd, grid[0], grid[1], grid[2]);
            }
        }
        Ok(())
    }
    pub fn copy(&mut self, src: &Buffer, dst: &Buffer, n: u64, from: u64, to: u64) -> Result<()> {
        src.check(from, n)?;
        dst.check(to, n)?;
        if n == 0
            || (n | from | to) % 4 != 0
            || (Arc::ptr_eq(&src.0, &dst.0) && from.abs_diff(to) < n)
        {
            return Err(invalid("Unaligned or overlapping Vulkan transfer"));
        }
        self.ctx.retain(src)?;
        self.ctx.retain(dst)?;
        let region = [vk::BufferCopy::default()
            .size(n)
            .src_offset(from)
            .dst_offset(to)];
        self.barrier(false);
        unsafe {
            self.ctx.gpu.raw.cmd_copy_buffer(
                self.ctx.cmd,
                src.0.buffer.handle,
                dst.0.buffer.handle,
                &region,
            );
        }
        Ok(())
    }
    pub fn zero(&mut self, dst: &Buffer) -> Result<()> {
        self.ctx.retain(dst)?;
        self.barrier(false);
        unsafe {
            self.ctx.gpu.raw.cmd_fill_buffer(
                self.ctx.cmd,
                dst.0.buffer.handle,
                0,
                vk::WHOLE_SIZE,
                0,
            );
        }
        Ok(())
    }
    pub fn split(&mut self) -> Result<()> {
        if self.indirect.is_some() {
            return Err(invalid("Cannot split inside indirect search step"));
        }
        self.finish()?;
        self.begin()
    }
    pub fn submit(mut self) -> Result<f64> {
        self.finish()?;
        Ok(self.elapsed)
    }
    /// Inspect GPU control words only after publication. Start recording
    /// another slice only if the search still needs one.
    pub fn submit_slice(
        &mut self,
        done: impl FnOnce() -> Result<bool>,
    ) -> Result<Option<(f64, f64)>> {
        self.finish()?;
        if done()? {
            Ok(Some((self.encode_ms, self.elapsed - self.encode_ms)))
        } else {
            self.begin()?;
            Ok(None)
        }
    }
    fn finish(&mut self) -> Result<()> {
        self.direct()?;
        let s = &mut self.ctx;
        let gpu = &s.gpu;
        let d = &gpu.raw;
        // Publish all shader and transfer writes *before* every fence wait,
        // including on coherent memory and on intermediate sliced submits.
        use vk::{AccessFlags as A, PipelineStageFlags as P};
        unsafe {
            let host = [vk::MemoryBarrier::default()
                .src_access_mask(A::SHADER_WRITE | A::TRANSFER_WRITE)
                .dst_access_mask(A::HOST_READ | A::HOST_WRITE)];
            d.cmd_pipeline_barrier(
                s.cmd,
                P::COMPUTE_SHADER | P::TRANSFER,
                P::HOST,
                vk::DependencyFlags::empty(),
                &host,
                &[],
                &[],
            );
            if let Some(t) = &s.resources.timestamps {
                d.cmd_write_timestamp(s.cmd, P::BOTTOM_OF_PIPE, t.handle, 1);
            }
            gpu.check("end command buffer", d.end_command_buffer(s.cmd))?;
            gpu.check("reset fence", d.reset_fences(&[s.resources.fence.handle]))?;
            let commands = [s.cmd];
            let submits = [vk::SubmitInfo::default().command_buffers(&commands)];
            #[cfg(test)]
            let fault = s.fault.take_if(|f| !f.0).map(|(_, e)| e);
            #[cfg(not(test))]
            let fault: Option<vk::Result> = None;
            let submit = fault.map_or_else(
                || d.queue_submit(gpu.queue, &submits, s.resources.fence.handle),
                Err,
            );
            if let Err(err) = gpu.check("queue_submit", submit) {
                // No fence will signal on rejection. Wait for the device
                // before releasing the batch's last references to its buffers.
                gpu.healthy()?;
                let _ = gpu.check("device wait idle", d.device_wait_idle());
                gpu.healthy()?;
                return Err(err);
            }
        }
        s.pending = true;
        s.submissions += 1;
        s.drain()?;
        if let Some(t) = &s.resources.timestamps {
            let mut ticks = [0u64; 3];
            let gpu = &s.gpu;
            gpu.check("read GPU timestamps", unsafe {
                gpu.raw.get_query_pool_results(
                    t.handle,
                    0,
                    &mut ticks[..2 + usize::from(self.encode_marker)],
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            })?;
            let ms = |end| {
                timestamp_delta(ticks[0], end, gpu.timestamp_bits) as f64
                    * gpu.props.limits.timestamp_period as f64
                    * 1e-6
            };
            self.elapsed += ms(ticks[1]);
            if self.encode_marker {
                self.encode_ms = ms(ticks[2]).min(self.elapsed);
            }
        }
        self.encode_marker = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
