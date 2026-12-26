use super::*;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const MAGIC: &[u8; 8] = b"BCIVK001";
const MAX: usize = 256 << 20;
const HEADER: usize = 80;
static TEMP_ID: AtomicU64 = AtomicU64::new(0);

fn suffix(path: &Path, s: &str) -> PathBuf {
    let mut p = path.as_os_str().to_os_string();
    p.push(".");
    p.push(s);
    p.into()
}
fn compatible(data: &[u8], props: &vk::PhysicalDeviceProperties) -> bool {
    let word = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap());
    data.len() >= 32
        && data.len() <= MAX
        && word(0) == 32
        && word(4) == 1
        && word(8) == props.vendor_id
        && word(12) == props.device_id
        && data[16..32] == props.pipeline_cache_uuid
}
fn read(path: &Path, props: &vk::PhysicalDeviceProperties) -> Option<Vec<u8>> {
    let mut file = File::open(path).ok()?;
    let n = usize::try_from(file.metadata().ok()?.len())
        .ok()?
        .checked_sub(HEADER)?;
    if !(32..=MAX).contains(&n) {
        return None;
    }
    let mut header = [0u8; HEADER];
    file.read_exact(&mut header).ok()?;
    if &header[..8] != MAGIC || header[8..16] != (n as u64).to_le_bytes() {
        return None;
    }
    let mut data = vec![0; n];
    file.read_exact(&mut data).ok()?;
    (compatible(&data, props) && format!("{:x}", Sha256::digest(&data)).as_bytes() == &header[16..])
        .then_some(data)
}

fn replace(path: &Path, data: &[u8]) -> std::io::Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    let tmp = suffix(
        path,
        &format!(
            "tmp.{}.{}",
            std::process::id(),
            TEMP_ID.fetch_add(1, Ordering::Relaxed)
        ),
    );
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)?;
    let result = (|| {
        file.write_all(MAGIC)?;
        file.write_all(&(data.len() as u64).to_le_bytes())?;
        write!(file, "{:x}", Sha256::digest(data))?;
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)?;
        if let Some(dir) = path.parent() {
            let _ = File::open(dir).and_then(|f| f.sync_all());
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

pub(super) struct Cache {
    pub handle: Owned<vk::PipelineCache>,
    path: Option<PathBuf>,
    #[cfg(test)]
    pub loaded: bool,
}
impl Cache {
    pub fn new(gpu: &Arc<Device>, cfg: &RuntimeConfig, engine: &str) -> Result<Self> {
        let path = cfg
            .pipeline_cache_path
            .as_ref()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| suffix(p, engine));
        let mut initial = path
            .as_deref()
            .and_then(|p| read(p, &gpu.props))
            .unwrap_or_default();
        let create = |data: &[u8]| {
            let info = vk::PipelineCacheCreateInfo::default().initial_data(data);
            gpu.check("create pipeline cache", unsafe {
                gpu.raw.create_pipeline_cache(&info, None)
            })
        };
        let handle = match create(&initial) {
            Err(BciError::Backend(_)) if !initial.is_empty() => {
                initial.clear();
                create(&initial)?
            }
            result => result?,
        };
        Ok(Self {
            handle: owned!(gpu, handle, destroy_pipeline_cache),
            path,
            #[cfg(test)]
            loaded: !initial.is_empty(),
        })
    }
    pub fn save(&self) -> Result<bool> {
        let Some(path) = &self.path else {
            return Ok(false);
        };
        let gpu = &self.handle.device;
        if gpu.healthy().is_err() {
            return Ok(false);
        }
        let mut n = 0;
        let raw = &gpu.raw;
        // Check the size before allocating and reject incomplete driver writes.
        let read = |n: &mut usize, p| unsafe {
            (raw.fp_v1_0().get_pipeline_cache_data)(raw.handle(), self.handle.handle, n, p)
        };
        gpu.check(
            "measure pipeline cache",
            read(&mut n, std::ptr::null_mut()).result(),
        )?;
        if !(32..=MAX).contains(&n) {
            return Ok(false);
        }
        let mut data = vec![0u8; n];
        let status = read(&mut n, data.as_mut_ptr().cast());
        if status == vk::Result::INCOMPLETE || n > data.len() {
            return Ok(false);
        }
        gpu.check("read pipeline cache", status.result())?;
        data.truncate(n);
        if !compatible(&data, &gpu.props) {
            return Ok(false);
        }
        replace(path, &data)?;
        Ok(true)
    }
}
