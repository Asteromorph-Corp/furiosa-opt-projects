//! CPU affinity and host thread pools for feeding the device.

/// CPUs this process may run on.
fn allowed_cpus() -> eyre::Result<Vec<usize>> {
    // SAFETY: plain libc calls on a zeroed cpu_set_t owned by this frame.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok((0..libc::CPU_SETSIZE as usize)
            .filter(|&c| libc::CPU_ISSET(c, &set))
            .collect())
    }
}

fn pin(cpus: &[usize]) -> eyre::Result<()> {
    // SAFETY: as above; pins the calling thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        cpus.iter().for_each(|&c| libc::CPU_SET(c, &mut set));
        if libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set) != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
    }
    Ok(())
}

fn siblings(cpu: usize) -> eyre::Result<Vec<usize>> {
    let list = std::fs::read_to_string(format!(
        "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    ))?;
    let mut out = Vec::new();
    for r in list.trim().split(',') {
        if let Some((a, b)) = r.split_once('-') {
            let a: usize = a.parse()?;
            let b: usize = b.parse()?;
            out.extend(a..=b);
        } else {
            out.push(r.parse()?);
        }
    }
    Ok(out)
}

/// Gives the calling thread `cores` physical cores (with SMT siblings) and the global rayon pool the
/// rest. Call before opening the device: the runtime's DMA thread inherits the caller's set, so host
/// work never preempts the threads that feed the device. Returns the rayon thread count.
pub fn split_cores(cores: usize) -> eyre::Result<usize> {
    let cpus = allowed_cpus()?;
    let mut device = Vec::new();
    let mut physical = 0;
    for &c in &cpus {
        if physical < cores && !device.contains(&c) {
            let sibs: Vec<usize> = siblings(c)?.into_iter().filter(|s| cpus.contains(s)).collect();
            if !sibs.is_empty() {
                device.extend(sibs);
                physical += 1;
            }
        }
    }
    let mut rest: Vec<usize> = cpus
        .iter()
        .copied()
        .filter(|c| !device.contains(c))
        .collect();
    eyre::ensure!(
        !rest.is_empty(),
        "no host CPUs remain after reserving {cores} device cores"
    );
    // `HOST_THREADS`: cap the search pool (fewer threads, less host power when the device is the bottleneck).
    if let Some(n) = std::env::var("HOST_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        rest.truncate(n.max(1));
    }
    if !device.is_empty() {
        pin(&device)?;
    }
    let n = rest.len();
    let prep = rest.clone();
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|i| format!("search{i}"))
        .start_handler(move |_| {
            let _ = pin(&rest);
        })
        .build_global()?;
    let _ = PREP.set(
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .thread_name(|i| format!("prep{i}"))
            .start_handler(move |_| {
                let _ = pin(&prep);
            })
            .build()?,
    );
    Ok(n)
}

static PREP: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();

/// A small pool for the work that feeds the device (query encoding, probe selection, routing), so it
/// isn't queued behind the global pool's reranks; the OS shares the cores between the two.
pub fn prep_pool() -> &'static rayon::ThreadPool {
    PREP.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
    })
}
