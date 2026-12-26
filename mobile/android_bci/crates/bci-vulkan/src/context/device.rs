use super::*;
use ash::{ext, khr, Entry};
use std::{
    ffi::{c_void, CStr},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};

static VALIDATE: AtomicBool = AtomicBool::new(false);
/// Require the Khronos layer and synchronization validation for all engines
/// subsequently opened by this process. Intended for validation harnesses.
pub fn enable_validation() {
    VALIDATE.store(true, Ordering::Release);
}

static ERRORS: AtomicU64 = AtomicU64::new(0);
static WARNINGS: AtomicU64 = AtomicU64::new(0);

/// Cumulative (errors, warnings) from this process's validation callbacks.
/// Tests opt into the Khronos layer and synchronization validation. Outside
/// unit tests set BCI_VULKAN_VALIDATION=1 before opening any engine.
pub fn validation_counts() -> (u64, u64) {
    (
        ERRORS.load(Ordering::Relaxed),
        WARNINGS.load(Ordering::Relaxed),
    )
}

unsafe extern "system" fn report(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _: *mut c_void,
) -> vk::Bool32 {
    let error = severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR);
    if error {
        ERRORS.fetch_add(1, Ordering::Relaxed);
    } else {
        WARNINGS.fetch_add(1, Ordering::Relaxed);
    }
    // Vulkan owns the nul-terminated diagnostic for this callback only.
    unsafe {
        if let Some(data) = data.as_ref().filter(|d| !d.p_message.is_null()) {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr(),
                "[Vulkan validation {}] {}",
                if error { "error" } else { "warning" },
                CStr::from_ptr(data.p_message).to_string_lossy()
            );
        }
    }
    vk::FALSE
}

fn vk_error(op: &str, err: vk::Result) -> BciError {
    if err == vk::Result::ERROR_DEVICE_LOST {
        BciError::DeviceLost(format!("{op}: {err:?}, recreate the engine"))
    } else {
        backend(format!("{op}: {err:?}"))
    }
}

fn has(list: &[vk::ExtensionProperties], name: &CStr) -> bool {
    list.iter().any(|e| e.extension_name_as_c_str() == Ok(name))
}

struct Instance {
    entry: Entry,
    raw: ash::Instance,
    messenger: Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
}
impl Drop for Instance {
    fn drop(&mut self) {
        // All devices retain the instance and loader until device teardown.
        unsafe {
            if let Some((api, m)) = self.messenger.take() {
                api.destroy_debug_utils_messenger(m, None);
            }
            self.raw.destroy_instance(None);
        }
    }
}
impl Instance {
    fn new() -> Result<Self> {
        let validate = cfg!(test)
            || VALIDATE.load(Ordering::Acquire)
            || std::env::var_os("BCI_VULKAN_VALIDATION").is_some_and(|v| v == "1");
        // SAFETY: use the platform loader or the installed Homebrew loader.
        // The Entry lives as long as all instance and device dispatch tables.
        unsafe {
            let entry = Entry::load();
            #[cfg(target_os = "macos")]
            let entry = entry.or_else(|_| Entry::load_from("/opt/homebrew/lib/libvulkan.1.dylib"));
            let entry = entry.map_err(|e| backend(format!("Vulkan loader unavailable: {e}")))?;
            if entry
                .try_enumerate_instance_version()
                .map_err(|e| vk_error("loader version", e))?
                .unwrap_or(0)
                < vk::API_VERSION_1_3
            {
                return Err(backend("Vulkan 1.3 loader required"));
            }
            let exts = entry
                .enumerate_instance_extension_properties(None)
                .map_err(|e| vk_error("instance extensions", e))?;
            let app = vk::ApplicationInfo::default()
                .application_name(c"Speech BCI Studio")
                .api_version(vk::API_VERSION_1_3);
            let mut info = vk::InstanceCreateInfo::default().application_info(&app);
            let mut enabled = vec![];
            if has(&exts, khr::portability_enumeration::NAME) {
                enabled.push(khr::portability_enumeration::NAME.as_ptr());
                info = info.flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
            }
            let layer = c"VK_LAYER_KHRONOS_validation";
            let layers = [layer.as_ptr()];
            let sync = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
            let mut validation =
                vk::ValidationFeaturesEXT::default().enabled_validation_features(&sync);
            let mut debug = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
                )
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                        | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                )
                .pfn_user_callback(Some(report));
            if validate {
                let available = entry
                    .enumerate_instance_layer_properties()
                    .map_err(|e| vk_error("validation layers", e))?;
                if !available
                    .iter()
                    .any(|l| l.layer_name_as_c_str() == Ok(layer))
                {
                    return Err(backend(
                        "VK_LAYER_KHRONOS_validation is required for Vulkan tests",
                    ));
                }
                let layer_exts = entry
                    .enumerate_instance_extension_properties(Some(layer))
                    .map_err(|e| vk_error("Khronos validation extensions", e))?;
                if !has(&layer_exts, ext::validation_features::NAME)
                    || !has(&exts, ext::debug_utils::NAME)
                {
                    return Err(backend(
                        "Khronos synchronization validation or debug utils unavailable",
                    ));
                }
                enabled.extend([
                    ext::debug_utils::NAME.as_ptr(),
                    ext::validation_features::NAME.as_ptr(),
                ]);
                info = info
                    .enabled_layer_names(&layers)
                    .push_next(&mut debug)
                    .push_next(&mut validation);
            }
            let raw = entry
                .create_instance(&info.enabled_extension_names(&enabled), None)
                .map_err(|e| vk_error("create Vulkan instance", e))?;
            let mut instance = Self {
                entry,
                raw,
                messenger: None,
            };
            if validate {
                let api = ext::debug_utils::Instance::new(&instance.entry, &instance.raw);
                let handle = api
                    .create_debug_utils_messenger(&debug, None)
                    .map_err(|e| vk_error("create validation callback", e))?;
                instance.messenger = Some((api, handle));
            }
            Ok(instance)
        }
    }
}

pub(crate) struct Device {
    _instance: Instance,
    pub raw: ash::Device,
    pub props: vk::PhysicalDeviceProperties,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub max_allocation: u64,
    pub caps: BackendCapabilities,
    pub sync2: bool,
    pub full: bool,
    pub shuffle: bool,
    pub local_size: u32,
    pub force16: bool,
    pub coop_probe: bool,
    pub family: u32,
    pub queue: vk::Queue,
    pub timestamp_bits: u32,
    pub lost: AtomicBool,
    pub stale: AtomicBool,
    pub serial: AtomicU64,
}
impl Drop for Device {
    fn drop(&mut self) {
        // The context waits for outstanding work before releasing its handles.
        unsafe { self.raw.destroy_device(None) }
    }
}
impl Device {
    pub fn check<T>(
        &self,
        operation: &str,
        value: std::result::Result<T, vk::Result>,
    ) -> Result<T> {
        value.map_err(|e| {
            if e == vk::Result::ERROR_DEVICE_LOST {
                self.lost.store(true, Ordering::Release);
            }
            vk_error(operation, e)
        })
    }
    pub fn healthy(&self) -> Result<()> {
        if self.lost.load(Ordering::Acquire) {
            Err(vk_error("Vulkan engine", vk::Result::ERROR_DEVICE_LOST))
        } else {
            Ok(())
        }
    }
    pub fn create(cfg: &RuntimeConfig) -> Result<Arc<Self>> {
        let instance = Instance::new()?;
        let api = &instance.raw;
        // All queries use the selected physical device and only stack-backed
        // pNext chains. Rebuild the chain for creation to opt into used bits only.
        unsafe {
            let mut best = None;
            for gpu in api
                .enumerate_physical_devices()
                .map_err(|e| vk_error("enumerate GPUs", e))?
            {
                let p = api.get_physical_device_properties(gpu);
                if p.api_version < vk::API_VERSION_1_3
                    || p.limits.max_per_stage_descriptor_storage_buffers < 8
                    || p.limits.max_descriptor_set_storage_buffers < 8
                {
                    continue;
                }
                let rank = match p.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 8,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 4,
                    _ => 0,
                };
                for (i, q) in api
                    .get_physical_device_queue_family_properties(gpu)
                    .iter()
                    .enumerate()
                {
                    if q.queue_count == 0 || !q.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                        continue;
                    }
                    let score = rank + u32::from(q.timestamp_valid_bits != 0);
                    if !best.is_some_and(|(s, _, _, _)| s >= score) {
                        best = Some((score, gpu, i as u32, q.timestamp_valid_bits));
                    }
                }
            }
            let (_, gpu, family, timestamp_bits) = best
                .ok_or_else(|| backend("No Vulkan 1.3 compute device with eight SSBO bindings"))?;
            let exts = api
                .enumerate_device_extension_properties(gpu)
                .map_err(|e| vk_error("device extensions", e))?;
            let mut enable = Vec::new();
            if has(&exts, khr::portability_subset::NAME) {
                enable.push(khr::portability_subset::NAME.as_ptr());
            }
            let enabled = |key| std::env::var_os(key).is_some_and(|v| v == "1");
            let split = cfg.force_split_lane || enabled("BCI_VULKAN_FORCE_SPLIT_LANE");
            let portable = enabled("BCI_VULKAN_FORCE_PORTABLE");
            let force16 = cfg.force_virtual_subgroup16
                || split
                || enabled("BCI_VULKAN_FORCE_VIRTUAL_SUBGROUP_16");
            let coop = cfg.enable_coopmat
                && !force16
                && !portable
                && has(&exts, khr::cooperative_matrix::NAME)
                && SHADERS.iter().any(|s| s.0 == "coopmat");
            let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
            let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
            let mut pc = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
            let mut p = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut p11)
                .push_next(&mut p12);
            if coop {
                p = p.push_next(&mut pc);
            }
            api.get_physical_device_properties2(gpu, &mut p);
            let props = p.properties;
            let mut a = vk::PhysicalDeviceVulkan11Features::default();
            let mut b = vk::PhysicalDeviceVulkan12Features::default();
            let mut c = vk::PhysicalDeviceVulkan13Features::default();
            let mut cm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            let mut avail = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut a)
                .push_next(&mut b)
                .push_next(&mut c);
            if coop {
                avail = avail.push_next(&mut cm);
            }
            api.get_physical_device_features2(gpu, &mut avail);
            let subgroup = p11.subgroup_size;
            let full = c.compute_full_subgroups != 0;
            let shuffle = full
                && p11
                    .subgroup_supported_stages
                    .contains(vk::ShaderStageFlags::COMPUTE)
                && p11
                    .subgroup_supported_operations
                    .contains(vk::SubgroupFeatureFlags::SHUFFLE);
            // FORCE_VIRTUAL_SUBGROUP_16 alone masks shuffles within a subgroup.
            // A 2x workgroup additionally puts each half on a distinct subgroup.
            let local_size = if split {
                if !shuffle || subgroup > 64 {
                    return Err(backend("True split lanes require full compute subgroups with shuffle support and width <=64"));
                }
                (2 * subgroup).max(64)
            } else {
                subgroup.max(32)
            };
            if subgroup == 0
                || local_size > 128
                || local_size % subgroup != 0
                || 128 > props.limits.max_compute_work_group_size[0]
                || 128 > props.limits.max_compute_work_group_invocations
            {
                return Err(backend("Unsupported Vulkan subgroup geometry"));
            }
            let caps = BackendCapabilities {
                kind: Some(crate::BackendKind::Vulkan),
                device_name: props
                    .device_name_as_c_str()
                    .map_err(|_| backend("Invalid device name"))?
                    .to_string_lossy()
                    .into_owned(),
                subgroup_size: subgroup,
                min_storage_offset_alignment: props.limits.min_storage_buffer_offset_alignment
                    as u32,
                max_storage_buffer_range: p11
                    .max_memory_allocation_size
                    .min(props.limits.max_storage_buffer_range as u64),
                has_fp16: b.shader_float16 != 0,
                has_storage16: b.shader_float16 != 0 && a.storage_buffer16_bit_access != 0,
                has_int8: b.shader_int8 != 0 && b.storage_buffer8_bit_access != 0,
                has_rounding_rte: p12.shader_rounding_mode_rte_float16 != 0,
                ..Default::default()
            };
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default()
                .storage_buffer16_bit_access(a.storage_buffer16_bit_access != 0);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                .storage_buffer8_bit_access(b.storage_buffer8_bit_access != 0)
                .shader_float16(b.shader_float16 != 0)
                .shader_int8(b.shader_int8 != 0)
                .vulkan_memory_model(b.vulkan_memory_model != 0);
            let sync2 = c.synchronization2 != 0;
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
                .synchronization2(sync2)
                .compute_full_subgroups(full)
                .maintenance4(c.maintenance4 != 0);
            let coop_probe = coop
                && cm.cooperative_matrix != 0
                && caps.has_storage16
                && caps.has_rounding_rte
                && b.vulkan_memory_model != 0
                && shuffle
                && pc
                    .cooperative_matrix_supported_stages
                    .contains(vk::ShaderStageFlags::COMPUTE)
                && khr::cooperative_matrix::Instance::new(&instance.entry, api)
                    .get_physical_device_cooperative_matrix_properties(gpu)
                    .map_err(|e| vk_error("cooperative matrix properties", e))?
                    .iter()
                    .any(|m| {
                        (m.m_size, m.n_size, m.k_size) == (16, 16, 16)
                            && m.scope == vk::ScopeKHR::SUBGROUP
                            && m.a_type == vk::ComponentTypeKHR::FLOAT16
                            && m.b_type == vk::ComponentTypeKHR::FLOAT16
                            && m.c_type == vk::ComponentTypeKHR::FLOAT32
                            && m.result_type == vk::ComponentTypeKHR::FLOAT32
                            && m.saturating_accumulation == 0
                    });
            let mut fcm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
                .cooperative_matrix(coop_probe);
            let priorities = [1.0];
            let q = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priorities)];
            let mut create = vk::DeviceCreateInfo::default()
                .queue_create_infos(&q)
                .push_next(&mut f11)
                .push_next(&mut f12)
                .push_next(&mut f13);
            if coop_probe {
                enable.push(khr::cooperative_matrix::NAME.as_ptr());
                create = create.push_next(&mut fcm);
            }
            let memory = api.get_physical_device_memory_properties(gpu);
            let raw = api
                .create_device(gpu, &create.enabled_extension_names(&enable), None)
                .map_err(|e| vk_error("create compute device", e))?;
            let queue = raw.get_device_queue(family, 0);
            Ok(Arc::new(Self {
                _instance: instance,
                raw,
                props,
                memory,
                max_allocation: p11.max_memory_allocation_size,
                caps,
                sync2,
                full,
                shuffle: shuffle && !portable,
                local_size,
                force16,
                coop_probe,
                family,
                queue,
                timestamp_bits,
                lost: AtomicBool::new(false),
                stale: AtomicBool::new(false),
                serial: AtomicU64::new(1),
            }))
        }
    }
}
