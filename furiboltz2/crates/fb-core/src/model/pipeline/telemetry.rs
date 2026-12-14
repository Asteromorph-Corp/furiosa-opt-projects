//! Host spans and independently sourced device timings. Nested durations are never summed as wall.
use eyre::{Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Scope {
    pub pass: String,
    pub recycle: Option<usize>,
    pub step: Option<usize>,
    pub sample_chunk: Option<usize>,
}
impl Scope {
    pub fn pass(pass: impl Into<String>) -> Self {
        Self {
            pass: pass.into(),
            ..Self::default()
        }
    }
}
#[derive(Clone, Debug)]
pub struct DeviceTiming {
    pub ticks: u64,
    pub hz: u64,
    pub source: ClockSource,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClockSource {
    InfoTasks,
    DeviceEvent,
    FirmwareTrace,
}
impl DeviceTiming {
    pub fn nanoseconds(&self) -> Result<f64> {
        ensure!(
            self.hz > 0,
            "device timing needs a measured clock and source"
        );
        Ok(self.ticks as f64 * 1e9 / self.hz as f64)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    H2D,
    D2H,
    Hbm,
}
#[derive(Clone, Debug)]
struct Span {
    id: usize,
    parent: Option<usize>,
    name: String,
    scope: Scope,
    start: u64,
    end: Option<u64>,
    success: Option<bool>,
}
#[derive(Clone, Debug)]
struct Launch {
    image: String,
    scope: Scope,
    start: u64,
    end: u64,
    device: Option<DeviceTiming>,
}
#[derive(Clone, Debug)]
struct Move {
    direction: Transfer,
    bytes: u64,
    scope: Scope,
    boundary: String,
}
#[derive(Debug)]
pub struct Measurements {
    epoch: Instant,
    instrumented: bool,
    spans: Vec<Span>,
    launches: Vec<Launch>,
    moves: Vec<Move>,
    peak_hbm: u64,
    peak_dm_per_slice: u64,
    peak_trf_per_slice: u64,
    peak_vrf_per_slice: u64,
    memory_observations: usize,
}
impl Default for Measurements {
    fn default() -> Self {
        Self::new(true)
    }
}
impl Measurements {
    pub fn new(instrumented: bool) -> Self {
        Self {
            epoch: Instant::now(),
            instrumented,
            spans: Vec::new(),
            launches: Vec::new(),
            moves: Vec::new(),
            peak_hbm: 0,
            peak_dm_per_slice: 0,
            peak_trf_per_slice: 0,
            peak_vrf_per_slice: 0,
            memory_observations: 0,
        }
    }
    pub fn now_ns(&self) -> u64 {
        self.epoch.elapsed().as_nanos().min(u64::MAX as u128) as u64
    }
    pub fn current_span(&self) -> Option<usize> {
        self.spans
            .iter()
            .rev()
            .find(|span| span.end.is_none())
            .map(|span| span.id)
    }
    pub fn begin(
        &mut self,
        name: impl Into<String>,
        scope: Scope,
        parent: Option<usize>,
    ) -> Result<usize> {
        if let Some(parent) = parent {
            ensure!(
                self.spans.get(parent).is_some_and(|s| s.end.is_none()),
                "parent span is absent or completed"
            );
        }
        let id = self.spans.len();
        self.spans.push(Span {
            id,
            parent,
            name: name.into(),
            scope,
            start: self.now_ns(),
            end: None,
            success: None,
        });
        Ok(id)
    }
    pub fn end(&mut self, id: usize, success: bool) -> Result<()> {
        let now = self.now_ns();
        ensure!(
            !self
                .spans
                .iter()
                .any(|span| span.parent == Some(id) && span.end.is_none()),
            "child span is still in flight"
        );
        let span = self
            .spans
            .get_mut(id)
            .ok_or_else(|| eyre::eyre!("unknown span {id}"))?;
        ensure!(span.end.is_none(), "span {id} ended twice");
        span.end = Some(now);
        span.success = Some(success);
        Ok(())
    }
    pub fn launch(
        &mut self,
        image: impl Into<String>,
        scope: Scope,
        start: u64,
        end: u64,
        device: Option<DeviceTiming>,
    ) -> Result<()> {
        let image = image.into();
        ensure!(
            !image.is_empty() && end >= start,
            "invalid launch interval/image"
        );
        if let Some(timing) = &device {
            timing.nanoseconds()?;
        }
        self.launches.push(Launch {
            image,
            scope,
            start,
            end,
            device,
        });
        Ok(())
    }
    pub fn transfer(
        &mut self,
        direction: Transfer,
        bytes: u64,
        scope: Scope,
        boundary: impl Into<String>,
    ) -> Result<()> {
        let sampler_active = self
            .spans
            .iter()
            .any(|s| s.name == "Sampler" && s.end.is_none());
        ensure!(
            !(direction == Transfer::D2H && (scope.step.is_some() || sampler_active) && bytes > 0),
            "D2H inside the sampler is forbidden; read back at the final output boundary"
        );
        self.moves.push(Move {
            direction,
            bytes,
            scope,
            boundary: boundary.into(),
        });
        Ok(())
    }
    pub fn live_memory(
        &mut self,
        hbm: u64,
        dm_per_slice: u64,
        trf_per_slice: u64,
        vrf_per_slice: u64,
    ) -> Result<()> {
        ensure!(
            dm_per_slice <= 512 * 1024 && trf_per_slice <= 64 * 1024 && vrf_per_slice <= 8 * 1024,
            "device phase exceeds DM/TRF/VRF budget"
        );
        self.memory_observations += 1;
        self.peak_hbm = self.peak_hbm.max(hbm);
        self.peak_dm_per_slice = self.peak_dm_per_slice.max(dm_per_slice);
        self.peak_trf_per_slice = self.peak_trf_per_slice.max(trf_per_slice);
        self.peak_vrf_per_slice = self.peak_vrf_per_slice.max(vrf_per_slice);
        Ok(())
    }
    pub fn report(&self) -> Value {
        let mut per_step: BTreeMap<String, (usize, usize, BTreeSet<&str>, Option<&str>, u64)> =
            BTreeMap::new();
        let mut sorted: Vec<_> = self.launches.iter().collect();
        sorted.sort_by_key(|launch| launch.start);
        let mut previous_image: Option<&str> = None;
        for launch in &sorted {
            let key = format!(
                "{}:{}",
                launch.scope.pass,
                launch
                    .scope
                    .step
                    .map_or("outside".into(), |s| s.to_string())
            );
            let entry = per_step.entry(key).or_default();
            entry.0 += 1;
            if let Some(previous) = previous_image
                && previous != launch.image
            {
                entry.1 += 1;
            }
            previous_image = Some(&launch.image);
            entry.2.insert(&launch.image);
            entry.3 = Some(&launch.image);
            entry.4 += launch.end - launch.start;
        }
        let steps:Vec<_>=per_step.into_iter().map(|(key,(launches,switches,images,_,host_ns))|json!({"key":key,"launches":launches,"image_switches":switches,"distinct_images":images.len(),"host_launch_ns_sum":host_ns})).collect();
        let events:Vec<_>=self.spans.iter().map(|s|json!({"id":s.id,"parent":s.parent,"name":s.name,"pass":s.scope.pass,"recycle":s.scope.recycle,"step":s.scope.step,"sample_chunk":s.scope.sample_chunk,"start_ns":s.start,"end_ns":s.end,"host_ns":s.end.map(|end|end-s.start),"success":s.success})).collect();
        let mut previous_end = None;
        let launches:Vec<_>=sorted.iter().map(|l|{let gap=previous_end.map(|end|l.start.saturating_sub(end));previous_end=Some(l.end);json!({"image":l.image,"pass":l.scope.pass,"step":l.scope.step,"sample_chunk":l.scope.sample_chunk,"start_ns":l.start,"end_ns":l.end,"host_ns":l.end-l.start,"host_gap_ns_since_previous":gap,"device_ns":l.device.as_ref().map(|t|t.nanoseconds().unwrap()),"device_ticks":l.device.as_ref().map(|t|t.ticks),"device_hz":l.device.as_ref().map(|t|t.hz),"device_source":l.device.as_ref().map(|t|format!("{:?}",t.source))})}).collect();
        let moves:Vec<_>=self.moves.iter().map(|m|json!({"direction":format!("{:?}",m.direction),"bytes":m.bytes,"pass":m.scope.pass,"step":m.scope.step,"boundary":m.boundary})).collect();
        json!({"schema":"furiboltz.measurement.v1","instrumented":self.instrumented,
            "complete":self.spans.iter().all(|s|s.end.is_some()),"spans":events,"launches":launches,"per_step":steps,
            "transfer_events":moves,"h2d_bytes":(!self.moves.is_empty()).then(||self.moves.iter().filter(|m|m.direction==Transfer::H2D).map(|m|m.bytes).sum::<u64>()),
            "d2h_bytes":(!self.moves.is_empty()).then(||self.moves.iter().filter(|m|m.direction==Transfer::D2H).map(|m|m.bytes).sum::<u64>()),
            "peak_live_hbm_bytes":(self.memory_observations>0).then_some(self.peak_hbm),"peak_dm_per_slice_bytes":(self.memory_observations>0).then_some(self.peak_dm_per_slice),
            "peak_trf_per_slice_bytes":(self.memory_observations>0).then_some(self.peak_trf_per_slice),"peak_vrf_per_slice_bytes":(self.memory_observations>0).then_some(self.peak_vrf_per_slice),
            "semantics":"host spans are inclusive; do not sum parent/child durations; absent device timing is null, not host wall or static schedule"})
    }
}
