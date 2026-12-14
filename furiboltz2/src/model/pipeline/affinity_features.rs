//! Upstream's affinity featurization on the host: the structure pass's prediction cropped around the ligand into the
//! affinity pass's feature bundle, by `scripts/reference/affinity_features.py` once per target or by one resident
//! worker, which also serves the output writer.
use crate::api::{FeatureBundle, ModelPaths, PredictOptions, PredictionBatch};
use eyre::{Result, ensure};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static WORK: AtomicU64 = AtomicU64::new(0);

struct WorkDirectory(PathBuf);
impl Drop for WorkDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
/// The resident featurization worker of one backend, kept across predictions (`FURIBOLTZ_AFFINITY_HOST=resident`).
struct ResidentAffinityWorker {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    stdout: std::io::BufReader<std::process::ChildStdout>,
    ready: bool,
    socket: PathBuf,
    _socket_directory: WorkDirectory,
}
impl ResidentAffinityWorker {
    fn start(paths: &ModelPaths) -> Result<Self> {
        let directory = PathBuf::from("/tmp/furiboltz2-targets").join(format!(
            "f-host-{}-{}",
            std::process::id(),
            WORK.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&directory)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o700))?;
        }
        let socket_directory = WorkDirectory(directory);
        let socket = socket_directory.0.join("writer.sock");
        let mut child = std::process::Command::new(&paths.python)
            .arg(
                paths
                    .repository
                    .join("scripts/reference/affinity_features.py"),
            )
            .arg("--serve")
            .arg("--writer-socket")
            .arg(&socket)
            .env("OMP_NUM_THREADS", "4")
            .env("MKL_NUM_THREADS", "4")
            .env("OPENBLAS_NUM_THREADS", "1")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::inherit())
            .spawn()?;
        let stdin = child.stdin.take().expect("piped affinity stdin");
        let stdout = std::io::BufReader::new(child.stdout.take().expect("piped affinity stdout"));
        Ok(Self {
            child,
            stdin,
            stdout,
            ready: false,
            socket,
            _socket_directory: socket_directory,
        })
    }
    fn response(&mut self) -> Result<Value> {
        use std::io::BufRead;
        let mut line = String::new();
        ensure!(
            self.stdout.read_line(&mut line)? > 0,
            "resident affinity helper exited; see stderr"
        );
        Ok(serde_json::from_str(&line)?)
    }
    fn prepare(&mut self, request: Value) -> Result<()> {
        use std::io::Write;
        if !self.ready {
            let ready = self.response()?;
            ensure!(
                ready["ready"] == true && ready["schema"] == "furiboltz.affinity-host.v1",
                "invalid affinity host handshake"
            );
            self.ready = true;
        }
        writeln!(self.stdin, "{}", serde_json::to_string(&request)?)?;
        self.stdin.flush()?;
        let reply = self.response()?;
        ensure!(
            reply["ok"] == true,
            "resident upstream affinity featurization failed: {}",
            reply
        );
        ensure!(
            reply["features"] == request["out"],
            "affinity host returned a different output directory"
        );
        Ok(())
    }
}
impl Drop for ResidentAffinityWorker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
pub struct AffinityFeatures {
    paths: ModelPaths,
    work: Option<WorkDirectory>,
    worker: Option<ResidentAffinityWorker>,
}
impl AffinityFeatures {
    pub fn new(paths: ModelPaths) -> Self {
        Self {
            paths,
            work: None,
            worker: None,
        }
    }
    pub fn prewarm(&mut self) -> Result<()> {
        if std::env::var("FURIBOLTZ_AFFINITY_HOST").as_deref() == Ok("resident")
            && self.worker.is_none()
        {
            self.worker = Some(ResidentAffinityWorker::start(&self.paths)?);
        }
        Ok(())
    }

    pub fn resident_writer_socket(&self) -> Option<&Path> {
        self.worker.as_ref().map(|w| w.socket.as_path())
    }

    pub fn prepare(&mut self, f: &FeatureBundle, structure: &PredictionBatch, options: &PredictOptions) -> Result<FeatureBundle> {
        let root = std::env::temp_dir().join("furiboltz2-targets/f-affinity-features");
        std::fs::create_dir_all(&root)?;
        let path = root.join(format!(
            "{}-{}",
            std::process::id(),
            WORK.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path)?;
        self.work = Some(WorkDirectory(path.clone()));
        std::fs::write(
            path.join("prediction.json"),
            serde_json::to_vec(&structure.metadata)?,
        )?;
        std::fs::write(
            path.join("prediction.safetensors"),
            structure.arrays.as_slice(),
        )?;
        self.prewarm()?;
        if let Some(worker) = self.worker.as_mut() {
            worker.prepare(
                json!({"features":f.directory,"capture":path,"out":path.join("features"),
            "cache":self.paths.cache,"seed":options.seed.unwrap_or(0)}),
            )?;
        } else {
            let result = std::process::Command::new(&self.paths.python)
                .arg(
                    self.paths
                        .repository
                        .join("scripts/reference/affinity_features.py"),
                )
                .arg("--features")
                .arg(&f.directory)
                .arg("--capture")
                .arg(&path)
                .arg("--out")
                .arg(path.join("features"))
                .arg("--cache")
                .arg(&self.paths.cache)
                .arg("--seed")
                .arg(options.seed.unwrap_or(0).to_string())
                .env("OMP_NUM_THREADS", "4")
                .env("MKL_NUM_THREADS", "4")
                .env("OPENBLAS_NUM_THREADS", "1")
                .output()?;
            ensure!(
                result.status.success(),
                "fresh upstream affinity featurization failed: {}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
        FeatureBundle::read(path.join("features"))
    }
}
