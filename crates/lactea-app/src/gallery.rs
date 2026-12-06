//! Live multi-tile preset gallery: renders a grid of small `lactea::Engine` instances
//! into offscreen textures and composites them onto the window surface.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};

use bytemuck::{Pod, Zeroable};
use lactea::{Compat, Engine, EngineConfig, FrameClock, PreparedPreset, Transition};
use lactea_host::DirTextures;

use crate::cli::CompatArg;
use crate::engine_vis::EngineOptions;
use crate::presets::PresetEntry;
use crate::search_overlay::SearchOverlay;

const MIN_LEVEL: u32 = 2;
const MAX_LEVEL: u32 = 20;
const MAX_TILE_W: u32 = 320;
const MAX_TILE_H: u32 = 180;
const TILE_MESH: [u32; 2] = [16, 12];
/// Maximum prepared presets committed to GPU per frame so page flips stay responsive.
const COMMITS_PER_FRAME: usize = 16;
/// How many adjacent pages ahead/behind to preload in the background.
const PRELOAD_PAGES_AHEAD: usize = 2;
const PRELOAD_PAGES_BEHIND: usize = 1;
/// Cap on cached `PreparedPreset`s kept ready in memory for instant page flips.
const MAX_PRELOAD_CACHE: usize = 600;

fn worker_thread_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(2).clamp(4, 16))
        .unwrap_or(8)
}

/// Compute `(cols, rows)` for a grid level (`2..=20`) and window dimensions.
/// Standard 16:9 landscape uses `level x level`; portrait and ultrawide adjust
/// `cols`/`rows` so tiles keep a comfortable aspect ratio.
pub fn grid_dims(level: u32, win_w: u32, win_h: u32) -> (u32, u32) {
    let level = level.clamp(MIN_LEVEL, MAX_LEVEL);
    let win_aspect = win_w.max(1) as f32 / win_h.max(1) as f32;
    if (1.2..=2.2).contains(&win_aspect) {
        return (level, level);
    }
    let target_tiles = (level * level) as f32;
    let tile_aspect = if win_aspect < 1.0 {
        4.0 / 3.0
    } else {
        16.0 / 9.0
    };
    let cols = (target_tiles * win_aspect / tile_aspect)
        .sqrt()
        .round()
        .clamp(1.0, 24.0) as u32;
    let rows = (target_tiles / cols as f32).round().clamp(1.0, 32.0) as u32;
    (cols, rows)
}

/// Compute effective `(cols, rows)` capped to `match_count` when filtering produces fewer
/// matches than the full grid (e.g. 3 matches -> 3x1 on landscape, 1x3 on portrait).
pub fn effective_grid_dims(level: u32, win_w: u32, win_h: u32, match_count: usize) -> (u32, u32) {
    let (base_c, base_r) = grid_dims(level, win_w, win_h);
    let cap = (base_c * base_r) as usize;
    if match_count == 0 || match_count >= cap {
        return (base_c, base_r);
    }
    let n = match_count as f32;
    let win_aspect = win_w.max(1) as f32 / win_h.max(1) as f32;
    if win_aspect >= 1.0 {
        let cols = (n * win_aspect / (16.0 / 9.0))
            .sqrt()
            .ceil()
            .clamp(1.0, match_count as f32) as u32;
        let rows = (match_count as u32).div_ceil(cols);
        (cols, rows)
    } else {
        let rows = (n / win_aspect * (4.0 / 3.0))
            .sqrt()
            .ceil()
            .clamp(1.0, match_count as f32) as u32;
        let cols = (match_count as u32).div_ceil(rows);
        (cols, rows)
    }
}

/// Filter preset indices in `entries` whose name contains `query` (case-insensitive).
pub fn filter_entries(entries: &BTreeMap<usize, PresetEntry>, query: &str) -> Vec<usize> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return entries.keys().copied().collect();
    }
    entries
        .iter()
        .filter(|(_, e)| e.name.to_ascii_lowercase().contains(&q))
        .map(|(&idx, _)| idx)
        .collect()
}

fn tile_resolution(win_w: u32, win_h: u32, cols: u32, rows: u32) -> (u32, u32) {
    let cell_w = (win_w / cols.max(1)).clamp(64, MAX_TILE_W);
    let cell_h = (win_h / rows.max(1)).clamp(48, MAX_TILE_H);
    // Keep dimensions even for clean sampling.
    ((cell_w & !1).max(64), (cell_h & !1).max(48))
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TileUniform {
    /// NDC rect: (x0, y0, x1, y1) where y0 is bottom, y1 is top.
    rect: [f32; 4],
    /// Highlight border strength (0.0 = normal, 1.0 = hovered).
    highlight: f32,
    /// 1.0 if preset is loaded, 0.0 if still loading.
    ready: f32,
    _pad: [f32; 2],
}

const COMPOSITE_WGSL: &str = r#"
struct Uniforms {
    rect: vec4<f32>,
    highlight: f32,
    ready: f32,
    _pad: vec2<f32>,
};

@group(0) @binding(0) var tile_tex: texture_2d<f32>;
@group(0) @binding(1) var tile_samp: sampler;
@group(0) @binding(2) var<uniform> u: Uniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let c = corners[vi];
    let x = mix(u.rect.x, u.rect.z, c.x);
    let y = mix(u.rect.y, u.rect.w, c.y);
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    // Flip V: y=0 at bottom of NDC corresponds to v=1 at bottom of texture.
    out.uv = vec2<f32>(c.x, 1.0 - c.y);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let border = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
    if (u.highlight > 0.5 && border < 0.025) {
        return vec4<f32>(1.0, 0.85, 0.25, 1.0);
    }
    if (border < 0.008) {
        return vec4<f32>(0.12, 0.12, 0.14, 1.0);
    }
    if (u.ready < 0.5) {
        return vec4<f32>(0.06, 0.06, 0.08, 1.0);
    }
    return textureSample(tile_tex, tile_samp, in.uv);
}
"#;

struct PrepJob {
    /// `Some((gen, slot))` for current-page tiles (high priority); `None` for background page preloads.
    target: Option<(u64, usize)>,
    preset_idx: usize,
    entry: PresetEntry,
}

struct PrepResult {
    target: Option<(u64, usize)>,
    preset_idx: usize,
    outcome: Result<PreparedPreset, String>,
}

struct SharedQueue {
    /// High-priority jobs for the currently visible page.
    current: VecDeque<PrepJob>,
    /// Low-priority background preload jobs for adjacent pages.
    preload: VecDeque<PrepJob>,
    closed: bool,
}

struct Tile {
    engine: Engine,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    preset_idx: Option<usize>,
    ready: bool,
    local_frame: u32,
}

pub struct Gallery {
    /// All presets stored in sorted order in a `BTreeMap`.
    entries: BTreeMap<usize, PresetEntry>,
    bad_presets: HashSet<usize>,
    /// Active sorted list of preset indices (all presets or filtered subset).
    filtered: Vec<usize>,
    filter_query: String,
    level: u32,
    cols: u32,
    rows: u32,
    win_size: (u32, u32),
    tile_size: (u32, u32),
    page_start: usize,
    /// Next cursor into `filtered` used to replace broken presets on the current page.
    replacement_cursor: usize,
    generation: u64,
    tiles: Vec<Tile>,
    #[allow(dead_code)]
    step_cursor: usize,
    /// Adaptive number of tiles stepped per frame (currently disabled; see `render`).
    #[allow(dead_code)]
    tiles_per_frame: usize,
    /// Smoothed per-tile effective FPS estimate.
    tile_fps: f32,

    // Rendering resources
    format: wgpu::TextureFormat,
    sample_rate: u32,
    texture_dirs: Vec<PathBuf>,
    engine_opts: EngineOptions,
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    overlay: SearchOverlay,

    // Worker pool for async preset preparation + multi-page preload cache
    job_queue: Arc<(Mutex<SharedQueue>, Condvar)>,
    result_rx: Receiver<PrepResult>,
    preload_cache: HashMap<usize, PreparedPreset>,
    preload_inflight: HashSet<usize>,
    _workers: Vec<std::thread::JoinHandle<()>>,
}

impl Gallery {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        win_size: (u32, u32),
        sample_rate: u32,
        texture_dirs: Vec<PathBuf>,
        engine_opts: EngineOptions,
        entries_vec: Vec<PresetEntry>,
        initial_level: u32,
    ) -> Result<Self, String> {
        let entries: BTreeMap<usize, PresetEntry> = entries_vec.into_iter().enumerate().collect();
        let filtered: Vec<usize> = entries.keys().copied().collect();
        let level = initial_level.clamp(MIN_LEVEL, MAX_LEVEL);
        let (cols, rows) = effective_grid_dims(level, win_size.0, win_size.1, filtered.len());
        let tile_size = tile_resolution(win_size.0, win_size.1, cols, rows);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gallery-composite"),
            source: wgpu::ShaderSource::Wgsl(COMPOSITE_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gallery-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gallery-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gallery-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("gallery-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Build a template engine just to obtain a `Preparer` for the worker pool.
        let template_cfg = Self::make_engine_cfg(tile_size, format, sample_rate, &engine_opts);
        let template_engine =
            Engine::new(device, queue, template_cfg).map_err(|e| e.to_string())?;
        let job_queue = Arc::new((
            Mutex::new(SharedQueue {
                current: VecDeque::new(),
                preload: VecDeque::new(),
                closed: false,
            }),
            Condvar::new(),
        ));
        let (result_tx, result_rx): (Sender<PrepResult>, Receiver<PrepResult>) = mpsc::channel();

        let num_workers = worker_thread_count();
        let mut workers = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            let preparer = template_engine.preparer();
            let jq = Arc::clone(&job_queue);
            let tx = result_tx.clone();
            workers.push(std::thread::spawn(move || {
                loop {
                    let job = {
                        let (lock, cvar) = &*jq;
                        let Ok(mut q) = lock.lock() else { return };
                        loop {
                            if let Some(j) = q.current.pop_front().or_else(|| q.preload.pop_front())
                            {
                                break j;
                            }
                            if q.closed {
                                return;
                            }
                            let Ok(guard) = cvar.wait(q) else { return };
                            q = guard;
                        }
                    };
                    let outcome = std::fs::read(&job.entry.path)
                        .map_err(|e| format!("{}: {e}", job.entry.path.display()))
                        .and_then(|bytes| {
                            preparer
                                .prepare(&bytes, &job.entry.name)
                                .map_err(|e| e.to_string())
                        });
                    if tx
                        .send(PrepResult {
                            target: job.target,
                            preset_idx: job.preset_idx,
                            outcome,
                        })
                        .is_err()
                    {
                        return;
                    }
                }
            }));
        }
        drop(template_engine);

        let overlay = SearchOverlay::new(device, format);

        let mut gallery = Self {
            entries,
            bad_presets: HashSet::new(),
            filtered,
            filter_query: String::new(),
            level,
            cols,
            rows,
            win_size,
            tile_size,
            page_start: 0,
            replacement_cursor: 0,
            generation: 0,
            tiles: Vec::new(),
            step_cursor: 0,
            tiles_per_frame: 16,
            tile_fps: 30.0,
            format,
            sample_rate,
            texture_dirs,
            engine_opts,
            pipeline,
            bgl,
            sampler,
            overlay,
            job_queue,
            result_rx,
            preload_cache: HashMap::new(),
            preload_inflight: HashSet::new(),
            _workers: workers,
        };
        gallery.rebuild_tiles(device, queue)?;
        gallery.load_current_page();
        Ok(gallery)
    }

    fn make_engine_cfg(
        tile_size: (u32, u32),
        format: wgpu::TextureFormat,
        sample_rate: u32,
        opts: &EngineOptions,
    ) -> EngineConfig {
        EngineConfig {
            width: tile_size.0,
            height: tile_size.1,
            mesh: TILE_MESH,
            seed: opts.seed as u64,
            compat: match opts.compat {
                CompatArg::Auto | CompatArg::Projectm => Compat::ProjectM,
                CompatArg::Milkdrop2 => Compat::MilkDrop2,
                CompatArg::Milkdrop3 => Compat::MilkDrop3,
            },
            auto_compat: opts.compat == CompatArg::Auto,
            output_format: format,
            sample_rate,
            fps: opts.fps,
            preset_duration: 1e9,
            auto_hard_cut_mode: 0,
            shader_overrides: opts.shader_overrides.clone(),
            flash_limit: opts.flash_limit,
            render_scale: 1.0,
            keep_feedback_on_resize: false,
            ..Default::default()
        }
    }

    fn create_tile_resources(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        tile_size: (u32, u32),
    ) -> (
        wgpu::Texture,
        wgpu::TextureView,
        wgpu::Buffer,
        wgpu::BindGroup,
    ) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gallery-tile"),
            size: wgpu::Extent3d {
                width: tile_size.0,
                height: tile_size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gallery-tile-uniform"),
            size: std::mem::size_of::<TileUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gallery-tile-bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform_buf.as_entire_binding(),
                },
            ],
        });
        (texture, view, uniform_buf, bind_group)
    }

    fn rebuild_tiles(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), String> {
        let count = (self.cols * self.rows) as usize;
        let new_tile_size = tile_resolution(self.win_size.0, self.win_size.1, self.cols, self.rows);
        let size_changed = new_tile_size != self.tile_size;
        self.tile_size = new_tile_size;

        if self.tiles.len() > count {
            self.tiles.truncate(count);
        }

        if size_changed {
            for tile in &mut self.tiles {
                let (tex, view, ubuf, bg) = Self::create_tile_resources(
                    device,
                    self.format,
                    &self.bgl,
                    &self.sampler,
                    self.tile_size,
                );
                tile.texture = tex;
                tile.view = view;
                tile.uniform_buf = ubuf;
                tile.bind_group = bg;
                let _ = tile.engine.resize(self.tile_size.0, self.tile_size.1);
            }
        }

        while self.tiles.len() < count {
            let cfg = Self::make_engine_cfg(
                self.tile_size,
                self.format,
                self.sample_rate,
                &self.engine_opts,
            );
            let mut engine = Engine::new(device, queue, cfg).map_err(|e| e.to_string())?;
            let textures = DirTextures::new(&self.texture_dirs).with_cache();
            engine.set_texture_provider(Box::new(textures));
            let (texture, view, uniform_buf, bind_group) = Self::create_tile_resources(
                device,
                self.format,
                &self.bgl,
                &self.sampler,
                self.tile_size,
            );
            self.tiles.push(Tile {
                engine,
                texture,
                view,
                uniform_buf,
                bind_group,
                preset_idx: None,
                ready: false,
                local_frame: 0,
            });
        }
        self.step_cursor = 0;
        self.tiles_per_frame = self.tiles_per_frame.clamp(4, count.max(4));
        Ok(())
    }

    fn load_current_page(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        {
            let (lock, _) = &*self.job_queue;
            if let Ok(mut q) = lock.lock() {
                q.current.clear();
                q.preload.clear();
            }
        }
        if self.filtered.is_empty() {
            for tile in &mut self.tiles {
                tile.preset_idx = None;
                tile.ready = false;
                tile.local_frame = 0;
            }
            return;
        }
        let n = self.filtered.len();
        let mut cursor = self.page_start % n;
        let mut queued = 0usize;
        let mut cached_hits = 0usize;
        let mut scanned = 0usize;
        let (lock, cvar) = &*self.job_queue;
        let mut pending_jobs = Vec::new();

        for (slot, tile) in self.tiles.iter_mut().enumerate() {
            tile.preset_idx = None;
            tile.ready = false;
            tile.local_frame = 0;
            while scanned < n {
                let idx = self.filtered[cursor];
                cursor = (cursor + 1) % n;
                scanned += 1;
                if self.bad_presets.contains(&idx) {
                    continue;
                }
                if let Some(entry) = self.entries.get(&idx) {
                    tile.preset_idx = Some(idx);
                    if self.preload_cache.contains_key(&idx) {
                        cached_hits += 1;
                    } else {
                        pending_jobs.push(PrepJob {
                            target: Some((self.generation, slot)),
                            preset_idx: idx,
                            entry: entry.clone(),
                        });
                        queued += 1;
                    }
                    break;
                }
            }
        }
        self.replacement_cursor = cursor;

        // Queue background preloads for adjacent pages (next pages first, then previous page).
        let page_size = self.tiles.len().max(1);
        let mut preload_jobs = Vec::new();
        if n > page_size {
            let mut offsets = Vec::new();
            for p in 1..=PRELOAD_PAGES_AHEAD {
                offsets.push((self.page_start + p * page_size) % n);
            }
            for p in 1..=PRELOAD_PAGES_BEHIND {
                let back = (p * page_size) % n;
                offsets.push((self.page_start + n - back) % n);
            }
            for start in offsets {
                for i in 0..page_size {
                    let idx = self.filtered[(start + i) % n];
                    if self.bad_presets.contains(&idx)
                        || self.preload_cache.contains_key(&idx)
                        || !self.preload_inflight.insert(idx)
                    {
                        continue;
                    }
                    if let Some(entry) = self.entries.get(&idx) {
                        preload_jobs.push(PrepJob {
                            target: None,
                            preset_idx: idx,
                            entry: entry.clone(),
                        });
                    }
                }
            }
        }

        if let Ok(mut q) = lock.lock() {
            q.current.extend(pending_jobs);
            q.preload.extend(preload_jobs);
            cvar.notify_all();
        }
        log::info!(
            "gallery: page {} ({}x{}, {} cached, {} queued, {} matching)",
            self.page_number(),
            self.cols,
            self.rows,
            cached_hits,
            queued,
            n
        );
    }

    fn queue_replacement(&mut self, slot: usize) {
        if self.filtered.is_empty() || slot >= self.tiles.len() {
            return;
        }
        let n = self.filtered.len();
        let active: HashSet<usize> = self.tiles.iter().filter_map(|t| t.preset_idx).collect();
        for _ in 0..n {
            let idx = self.filtered[self.replacement_cursor % n];
            self.replacement_cursor = (self.replacement_cursor + 1) % n;
            if self.bad_presets.contains(&idx) || active.contains(&idx) {
                continue;
            }
            if let Some(entry) = self.entries.get(&idx) {
                self.tiles[slot].preset_idx = Some(idx);
                self.tiles[slot].ready = false;
                if !self.preload_cache.contains_key(&idx) {
                    let (lock, cvar) = &*self.job_queue;
                    if let Ok(mut q) = lock.lock() {
                        q.current.push_back(PrepJob {
                            target: Some((self.generation, slot)),
                            preset_idx: idx,
                            entry: entry.clone(),
                        });
                        cvar.notify_one();
                    }
                }
                return;
            }
        }
        self.tiles[slot].preset_idx = None;
        self.tiles[slot].ready = false;
    }

    pub fn set_filter(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, query: &str) {
        if self.filter_query == query {
            return;
        }
        self.filter_query = query.to_string();
        self.filtered = filter_entries(&self.entries, query);
        self.page_start = 0;
        let (cols, rows) = effective_grid_dims(
            self.level,
            self.win_size.0,
            self.win_size.1,
            self.filtered.len(),
        );
        self.cols = cols;
        self.rows = rows;
        if let Err(e) = self.rebuild_tiles(device, queue) {
            log::warn!("gallery filter rebuild failed: {e}");
            return;
        }
        self.load_current_page();
    }

    pub fn resize(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, win_w: u32, win_h: u32) {
        if self.win_size == (win_w, win_h) {
            return;
        }
        self.win_size = (win_w, win_h);
        let (new_cols, new_rows) =
            effective_grid_dims(self.level, win_w, win_h, self.filtered.len());
        let grid_changed = (new_cols, new_rows) != (self.cols, self.rows);
        self.cols = new_cols;
        self.rows = new_rows;
        if let Err(e) = self.rebuild_tiles(device, queue) {
            log::warn!("gallery resize failed: {e}");
            return;
        }
        if grid_changed {
            self.load_current_page();
        }
    }

    /// Scroll wheel: `delta > 0` increases grid density (more tiles), `delta < 0` decreases it.
    pub fn adjust_grid(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, delta: i32) {
        let next = (self.level as i32 + delta).clamp(MIN_LEVEL as i32, MAX_LEVEL as i32) as u32;
        if next == self.level {
            return;
        }
        self.level = next;
        let (cols, rows) = effective_grid_dims(
            self.level,
            self.win_size.0,
            self.win_size.1,
            self.filtered.len(),
        );
        self.cols = cols;
        self.rows = rows;
        if let Err(e) = self.rebuild_tiles(device, queue) {
            log::warn!("gallery grid change failed: {e}");
            return;
        }
        self.load_current_page();
    }

    pub fn next_page(&mut self) {
        if self.filtered.is_empty() {
            return;
        }
        let step = (self.cols * self.rows) as usize;
        if self.filtered.len() <= step {
            return;
        }
        self.page_start = (self.page_start + step) % self.filtered.len();
        self.load_current_page();
    }

    pub fn prev_page(&mut self) {
        if self.filtered.is_empty() {
            return;
        }
        let step = (self.cols * self.rows) as usize;
        let n = self.filtered.len();
        if n <= step {
            return;
        }
        self.page_start = (self.page_start + n - (step % n)) % n;
        self.load_current_page();
    }

    pub fn push_pcm(&mut self, interleaved: &[f32], channels: usize) {
        for tile in &mut self.tiles {
            if tile.ready {
                tile.engine.push_pcm_f32(interleaved, channels);
            }
        }
    }

    fn commit_prepared_to_slot(
        &mut self,
        device: &wgpu::Device,
        slot: usize,
        preset_idx: usize,
        prepared: PreparedPreset,
    ) {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let load_res = catch_unwind(AssertUnwindSafe(|| {
            self.tiles[slot]
                .engine
                .load_prepared(prepared, Transition::Cut)
        }));
        let gpu_err = pollster::block_on(scope.pop());
        let ok = match (load_res, gpu_err) {
            (Ok(Ok(report)), None) => {
                if !report.shader_fallbacks.is_empty() {
                    log::debug!("gallery: skipping '{}' (shader fallback)", report.name);
                    false
                } else {
                    true
                }
            }
            (Ok(Err(e)), _) => {
                log::debug!("gallery: skipping preset {preset_idx}: {e}");
                false
            }
            (_, Some(e)) => {
                log::debug!("gallery: skipping preset {preset_idx} (GPU validation: {e})");
                false
            }
            (Err(_), _) => {
                log::debug!("gallery: skipping preset {preset_idx} (panic)");
                false
            }
        };
        if ok {
            self.tiles[slot].ready = true;
            self.tiles[slot].local_frame = 0;
        } else {
            self.bad_presets.insert(preset_idx);
            self.queue_replacement(slot);
        }
    }

    fn drain_prepared(&mut self, device: &wgpu::Device) {
        let mut committed = 0usize;

        // First, commit any current-page tiles that are already in the preload cache.
        for slot in 0..self.tiles.len() {
            if committed >= COMMITS_PER_FRAME {
                break;
            }
            if !self.tiles[slot].ready
                && let Some(idx) = self.tiles[slot].preset_idx
                && let Some(prepared) = self.preload_cache.remove(&idx)
            {
                self.commit_prepared_to_slot(device, slot, idx, prepared);
                committed += 1;
            }
        }

        // Next, drain completed worker results (both current-page and background preloads).
        while let Ok(res) = self.result_rx.try_recv() {
            self.preload_inflight.remove(&res.preset_idx);
            match res.target {
                Some((generation, slot)) => {
                    if generation != self.generation || slot >= self.tiles.len() {
                        // Stale page result: keep it in the preload cache if valid!
                        if let Ok(prepared) = res.outcome
                            && self.preload_cache.len() < MAX_PRELOAD_CACHE
                        {
                            self.preload_cache.insert(res.preset_idx, prepared);
                        }
                        continue;
                    }
                    match res.outcome {
                        Ok(prepared) => {
                            if committed < COMMITS_PER_FRAME {
                                self.commit_prepared_to_slot(
                                    device,
                                    slot,
                                    res.preset_idx,
                                    prepared,
                                );
                                committed += 1;
                            } else {
                                self.preload_cache.insert(res.preset_idx, prepared);
                            }
                        }
                        Err(e) => {
                            log::debug!("gallery: prepare failed for {}: {e}", res.preset_idx);
                            self.bad_presets.insert(res.preset_idx);
                            self.queue_replacement(slot);
                        }
                    }
                }
                None => match res.outcome {
                    Ok(prepared) => {
                        if self.preload_cache.len() < MAX_PRELOAD_CACHE {
                            self.preload_cache.insert(res.preset_idx, prepared);
                        }
                    }
                    Err(e) => {
                        log::debug!("gallery: preload failed for {}: {e}", res.preset_idx);
                        self.bad_presets.insert(res.preset_idx);
                    }
                },
            }
        }
    }

    pub fn tile_index_at(&self, x: f64, y: f64) -> Option<usize> {
        let (w, h) = (self.win_size.0 as f64, self.win_size.1 as f64);
        if x < 0.0 || y < 0.0 || x >= w || y >= h {
            return None;
        }
        let col = ((x / w) * self.cols as f64).floor() as u32;
        let row = ((y / h) * self.rows as f64).floor() as u32;
        if col < self.cols && row < self.rows {
            let slot = (row * self.cols + col) as usize;
            (slot < self.tiles.len()).then_some(slot)
        } else {
            None
        }
    }

    pub fn preset_at(&self, x: f64, y: f64) -> Option<(usize, &PresetEntry)> {
        let slot = self.tile_index_at(x, y)?;
        let idx = self.tiles[slot].preset_idx?;
        self.entries.get(&idx).map(|e| (idx, e))
    }

    pub fn page_number(&self) -> usize {
        let per_page = (self.cols * self.rows).max(1) as usize;
        self.page_start / per_page + 1
    }

    pub fn total_pages(&self) -> usize {
        let per_page = (self.cols * self.rows).max(1) as usize;
        self.filtered.len().div_ceil(per_page).max(1)
    }

    pub fn title_summary(&self, cursor: Option<(f64, f64)>, searching: bool) -> String {
        let hovered = cursor
            .and_then(|(x, y)| self.preset_at(x, y))
            .map(|(_, e)| format!(" | {}", e.name))
            .unwrap_or_default();
        let filter_tag = if searching || !self.filter_query.is_empty() {
            format!(" | /{}: {}", self.filter_query, self.filtered.len())
        } else {
            String::new()
        };
        format!(
            "Gallery {}x{} [page {}/{} | ~{:.0} tile-fps]{filter_tag}{hovered}",
            self.cols,
            self.rows,
            self.page_number(),
            self.total_pages(),
            self.tile_fps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        cursor: Option<(f64, f64)>,
        time: f64,
        host_fps: f32,
        searching: bool,
    ) {
        self.drain_prepared(device);

        let n = self.tiles.len();
        if n > 0 {
            // Render every ready tile every frame at full host FPS (adaptive throttling disabled).
            for tile in &mut self.tiles {
                if tile.ready {
                    tile.engine.render(
                        encoder,
                        &tile.view,
                        FrameClock {
                            time,
                            frame: tile.local_frame,
                        },
                    );
                    tile.local_frame = tile.local_frame.wrapping_add(1);
                }
            }
            self.tile_fps = self.tile_fps * 0.9 + host_fps.max(1.0) * 0.1;

            /* Adaptive round-robin throttling (disabled — uncomment if GPU/CPU saturates):
            let t0 = Instant::now();
            let to_step = self.tiles_per_frame.min(n);
            for _ in 0..to_step {
                let idx = self.step_cursor % n;
                self.step_cursor = (self.step_cursor + 1) % n;
                let tile = &mut self.tiles[idx];
                if tile.ready {
                    tile.engine.render(
                        encoder,
                        &tile.view,
                        FrameClock {
                            time,
                            frame: tile.local_frame,
                        },
                    );
                    tile.local_frame = tile.local_frame.wrapping_add(1);
                }
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if elapsed_ms < 7.0 && self.tiles_per_frame < n {
                self.tiles_per_frame = (self.tiles_per_frame + 2).min(n);
            } else if elapsed_ms > 12.0 && self.tiles_per_frame > 4 {
                self.tiles_per_frame = (self.tiles_per_frame - 2).max(4);
            }
            let est = host_fps.max(10.0) * (self.tiles_per_frame as f32 / n as f32);
            self.tile_fps = self.tile_fps * 0.9 + est * 0.1;
            */
        }

        let hovered_slot = cursor.and_then(|(x, y)| self.tile_index_at(x, y));

        // Update tile uniforms.
        for row in 0..self.rows {
            for col in 0..self.cols {
                let slot = (row * self.cols + col) as usize;
                if slot >= self.tiles.len() {
                    continue;
                }
                let x0 = -1.0 + 2.0 * (col as f32 / self.cols as f32);
                let x1 = -1.0 + 2.0 * ((col + 1) as f32 / self.cols as f32);
                // Top row is row 0 -> NDC y in [1 - 2/rows, 1].
                let y1 = 1.0 - 2.0 * (row as f32 / self.rows as f32);
                let y0 = 1.0 - 2.0 * ((row + 1) as f32 / self.rows as f32);
                let u = TileUniform {
                    rect: [x0, y0, x1, y1],
                    highlight: if hovered_slot == Some(slot) { 1.0 } else { 0.0 },
                    ready: if self.tiles[slot].ready { 1.0 } else { 0.0 },
                    _pad: [0.0, 0.0],
                };
                queue.write_buffer(&self.tiles[slot].uniform_buf, 0, bytemuck::bytes_of(&u));
            }
        }

        // Composite all tiles onto the window surface in a single render pass.
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gallery-composite-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.03,
                            g: 0.03,
                            b: 0.04,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.pipeline);
            for tile in &self.tiles {
                if tile.preset_idx.is_none() {
                    continue;
                }
                rpass.set_bind_group(0, &tile.bind_group, &[]);
                rpass.draw(0..6, 0..1);
            }
        }

        if searching || !self.filter_query.is_empty() {
            self.overlay.render(
                queue,
                encoder,
                target_view,
                self.win_size,
                &self.filter_query,
                self.filtered.len(),
                searching,
            );
        }
    }
}

impl Drop for Gallery {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.job_queue;
        if let Ok(mut q) = lock.lock() {
            q.closed = true;
            q.current.clear();
            q.preload.clear();
            cvar.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_dims_16_by_9_is_square_and_clamped() {
        assert_eq!(grid_dims(4, 1920, 1080), (4, 4));
        assert_eq!(grid_dims(10, 3840, 2160), (10, 10));
        assert_eq!(grid_dims(20, 3840, 2160), (20, 20));
        assert_eq!(grid_dims(1, 1920, 1080), (MIN_LEVEL, MIN_LEVEL));
        assert_eq!(grid_dims(99, 1920, 1080), (MAX_LEVEL, MAX_LEVEL));
    }

    #[test]
    fn grid_dims_portrait_has_more_rows_than_cols() {
        let (cols, rows) = grid_dims(6, 2160, 3840);
        assert!(
            rows > cols,
            "expected rows > cols for 4K portrait, got {cols}x{rows}"
        );
        let (cols20, rows20) = grid_dims(20, 2160, 3840);
        assert!(
            rows20 > cols20,
            "expected rows > cols for 4K portrait level 20, got {cols20}x{rows20}"
        );
    }

    #[test]
    fn grid_dims_ultrawide_has_more_cols_than_rows() {
        let (cols, rows) = grid_dims(6, 5120, 1440);
        assert!(
            cols > rows,
            "expected cols > rows for ultrawide, got {cols}x{rows}"
        );
    }

    #[test]
    fn tile_resolution_is_even_and_bounded() {
        let (w, h) = tile_resolution(3840, 2160, 4, 4);
        assert_eq!(w, MAX_TILE_W);
        assert_eq!(h, MAX_TILE_H);
        assert_eq!(w % 2, 0);
        assert_eq!(h % 2, 0);

        let (sw, sh) = tile_resolution(1920, 1080, 20, 20);
        assert!((64..=MAX_TILE_W).contains(&sw) && sw % 2 == 0);
        assert!((48..=MAX_TILE_H).contains(&sh) && sh % 2 == 0);
    }

    #[test]
    fn effective_grid_dims_shrinks_for_small_filter_results() {
        assert_eq!(effective_grid_dims(6, 1920, 1080, 3), (2, 2));
        assert_eq!(effective_grid_dims(6, 1920, 1080, 1), (1, 1));
        assert_eq!(effective_grid_dims(6, 2160, 3840, 3), (1, 3));
        assert_eq!(effective_grid_dims(4, 1920, 1080, 100), (4, 4));
    }

    #[test]
    fn filter_entries_is_case_insensitive_and_sorted() {
        let mut map = BTreeMap::new();
        map.insert(
            0,
            PresetEntry {
                path: PathBuf::from("a.milk"),
                name: "Alpha Matrix".into(),
                variants: Vec::new(),
            },
        );
        map.insert(
            1,
            PresetEntry {
                path: PathBuf::from("b.milk"),
                name: "Beta Wave".into(),
                variants: Vec::new(),
            },
        );
        map.insert(
            2,
            PresetEntry {
                path: PathBuf::from("c.milk"),
                name: "matrix reloaded".into(),
                variants: Vec::new(),
            },
        );
        assert_eq!(filter_entries(&map, "MATRIX"), vec![0, 2]);
        assert_eq!(filter_entries(&map, ""), vec![0, 1, 2]);
        assert!(filter_entries(&map, "zzzz").is_empty());
    }
}
