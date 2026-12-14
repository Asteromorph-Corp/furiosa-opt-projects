use furiosa_opt_std::prelude::{Device, Topology};
use std::sync::{Arc, Mutex, Weak};

type DeviceMutex = tokio::sync::Mutex<Device>;
pub(crate) type SharedDevice = Arc<DeviceMutex>;

static DEVICES: Mutex<Vec<(Topology, Weak<DeviceMutex>)>> = Mutex::new(Vec::new());

pub(crate) fn shared_device(topology: Topology) -> eyre::Result<SharedDevice> {
    let mut devices = DEVICES.lock().map_err(|_| eyre::eyre!("device registry poisoned"))?;
    devices.retain(|(_, device)| device.strong_count() > 0);
    if let Some(device) = devices.iter().find_map(|(opened, device)| {
        (*opened == topology).then(|| device.upgrade()).flatten()
    }) {
        return Ok(device);
    }
    let device = Arc::new(DeviceMutex::new(Device::new(topology)?));
    devices.push((topology, Arc::downgrade(&device)));
    Ok(device)
}

#[cfg(all(test, not(backend = "npu")))]
mod tests {
    use super::*;

    #[test]
    fn reuses_live_device_across_threads() {
        let topology = Topology { chips: 1, pes: 8 };
        let first = shared_device(topology).unwrap();
        let second = std::thread::spawn(move || shared_device(topology).unwrap()).join().unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(first.try_lock().unwrap().topology(), topology);
    }

    #[test]
    fn keeps_distinct_topologies_separate() {
        let first = shared_device(Topology { chips: 1, pes: 8 }).unwrap();
        let second = shared_device(Topology { chips: 1, pes: 4 }).unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        assert_eq!(second.try_lock().unwrap().topology(), Topology { chips: 1, pes: 4 });
    }
}
