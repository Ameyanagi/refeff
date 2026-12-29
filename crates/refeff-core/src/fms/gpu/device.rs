//! Batched block elimination of FEFF's single-complex scattering systems.
use num_complex::Complex32;
use rayon::prelude::*;
use std::sync::{Arc, Mutex, OnceLock};

const POLL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

pub(super) struct Solver {
    pub(super) name: String,
    pub(super) metal: bool,
    input: Mutex<Option<wgpu::Buffer>>,
    failure: Arc<OnceLock<String>>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    normalize: wgpu::ComputePipeline,
    update: wgpu::ComputePipeline,
    backward: wgpu::ComputePipeline,
    product: wgpu::ComputePipeline,
    product_d: wgpu::ComputePipeline,
}

impl Solver {
    pub(super) fn new() -> Result<Self, String> {
        use wgpu::*;
        let instance = Instance::new(&InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| e.to_string())?;
        let info = adapter.get_info();
        let name = format!("{} ({:?})", info.name, info.backend);
        if info.device_type == DeviceType::Cpu {
            return Err(format!("FMS requires a hardware GPU, found {name}"));
        }
        let required_features = Features::SUBGROUP | Features::MAPPABLE_PRIMARY_BUFFERS;
        let missing = required_features - adapter.features();
        if !missing.is_empty() {
            return Err(format!(
                "{name} lacks required FMS capabilities {missing:?}"
            ));
        }
        let desc = DeviceDescriptor {
            required_features,
            ..Default::default()
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&desc)).map_err(|e| e.to_string())?;
        // wgpu's default uncaptured error handler panics. Several energies
        // can use this device concurrently, so per-call push/pop scopes
        // would overlap. Latch the first error for every user of the device.
        let failure = Arc::new(OnceLock::new());
        let errors = failure.clone();
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            let _ = errors.set(error.to_string());
        }));
        let lost = failure.clone();
        device.set_device_lost_callback(move |reason, message| {
            let _ = lost.set(format!("FMS device lost ({reason:?}): {message}"));
        });
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("FMS solve"),
            entries: &[0, 1, 2].map(|binding| BindGroupLayoutEntry {
                binding,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: if binding == 1 {
                        BufferBindingType::Uniform
                    } else {
                        BufferBindingType::Storage { read_only: false }
                    },
                    has_dynamic_offset: binding == 1,
                    min_binding_size: None,
                },
                count: None,
            }),
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("FMS solve"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(include_wgsl!("solve.wgsl"));
        let [normalize, update, backward] = ["normalize", "update", "backward"].map(|entry| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let [product, product_d] = [
            include_wgsl!("product.wgsl"),
            include_wgsl!("product_d.wgsl"),
        ]
        .map(|shader| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some("FMS residual"),
                layout: None,
                module: &device.create_shader_module(shader),
                entry_point: Some("dot_rows"),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        if let Some(e) = failure.get() {
            return Err(e.clone());
        }
        Ok(Self {
            name,
            metal: info.backend == Backend::Metal,
            input: Default::default(),
            failure,
            device,
            queue,
            layout,
            normalize,
            update,
            backward,
            product,
            product_d,
        })
    }

    pub(super) fn check_device(&self) -> Result<(), String> {
        match self.failure.get() {
            Some(message) => Err(message.clone()),
            None => Ok(()),
        }
    }

    // create_buffer_init maps even an invalid allocation. Check the device
    // before touching the mapped range so the caller can retry on the CPU.
    fn upload(&self, contents: &[u8], usage: wgpu::BufferUsages) -> Result<wgpu::Buffer, String> {
        self.mapped_input(contents.len(), usage, |dst| dst.copy_from_slice(contents))
    }

    fn mapped_input(
        &self,
        size: usize,
        usage: wgpu::BufferUsages,
        write: impl FnOnce(&mut [u8]),
    ) -> Result<wgpu::Buffer, String> {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FMS input"),
            size: size as u64,
            usage,
            mapped_at_creation: true,
        });
        self.check_device()?;
        write(&mut buffer.slice(..).get_mapped_range_mut());
        buffer.unmap();
        Ok(buffer)
    }

    // A batch owns the mapped buffer from preparation through readback.
    // Overlapping submissions get independent storage without holding the lock.
    fn input_buffer(&self, size: u64) -> Result<wgpu::Buffer, String> {
        let previous = self.input.lock().map_err(|e| e.to_string())?.take();
        let input = previous.filter(|b| b.size() >= size).unwrap_or_else(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("FMS scratch"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_WRITE,
                mapped_at_creation: true,
            })
        });
        self.check_device()?;
        Ok(input)
    }

    fn output_buffer(&self, size: u64) -> Result<wgpu::Buffer, String> {
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FMS output"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.check_device()?;
        Ok(output)
    }

    fn submit(
        &self,
        commands: wgpu::CommandBuffer,
        input: wgpu::Buffer,
        output: &wgpu::Buffer,
        while_running: impl FnOnce(),
    ) -> Result<(), String> {
        use wgpu::{MapMode, PollType};
        // Map both primary buffers on the same submission. The mapped input
        // can be overwritten once the prior GPU work completes.
        self.check_device()?;
        let ticket = self.queue.submit([commands]);
        self.check_device()?;
        let (tx, rx) = std::sync::mpsc::channel();
        let tx2 = tx.clone();
        input.slice(..).map_async(MapMode::Write, move |s| {
            let _ = tx2.send(s);
        });
        output.slice(..).map_async(MapMode::Read, move |s| {
            let _ = tx.send(s);
        });
        // The queue is executing this batch while the CPU assembles the next one.
        while_running();
        // wgpu 27 waits for Metal by sleeping a millisecond per poll.
        // Check more frequently for short batches without busy-waiting.
        if self.metal {
            for _ in 0..24 {
                if self
                    .device
                    .poll(PollType::Poll)
                    .map_err(|e| e.to_string())?
                    .is_queue_empty()
                {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_micros(40));
            }
        }
        self.device
            .poll(PollType::Wait {
                submission_index: Some(ticket),
                timeout: Some(POLL_TIMEOUT),
            })
            .map_err(|e| e.to_string())?;
        for _ in 0..2 {
            rx.recv_timeout(POLL_TIMEOUT)
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;
        }
        self.check_device()?;
        self.input.lock().map_err(|e| e.to_string())?.replace(input);
        Ok(())
    }

    /// Each energy supplies its own block dictionary and T X. Only the
    /// offsets are shared. Pack directly into two mapped storage buffers.
    pub(super) fn product(
        &self,
        width: usize,
        offsets: &OnceLock<Result<wgpu::Buffer, String>>,
        starts: &[usize],
        systems: &[(&[Complex32], &[Complex32])],
        while_running: impl FnOnce(),
    ) -> Result<Vec<Complex32>, String> {
        use wgpu::*;
        self.check_device()?;
        let (blocks, weights) = systems[0];
        let atoms = weights.len() / (width * width);
        let batch = systems.len();
        let block_bytes = size_of_val(blocks) * batch;
        let rhs_bytes = size_of_val(weights) * batch;
        // The d kernel reads individual complex entries. The f kernel
        // reads adjacent pairs of entries as one vec4.
        let (pipeline, column_stride) = match width {
            9 => (&self.product_d, 9),
            16 => (&self.product, 8),
            _ => unreachable!("only d and f shells have GPU residual kernels"),
        };
        let limits = self.device.limits();
        if atoms.max(batch) > limits.max_compute_workgroups_per_dimension as usize
            || [block_bytes, rhs_bytes, 4 * starts.len()]
                .into_iter()
                .any(|size| size > limits.max_storage_buffer_binding_size as usize)
        {
            return Err("GPU residual buffers exceed device limits".into());
        }
        let indices = offsets
            .get_or_init(|| {
                let data = starts
                    .iter()
                    .map(|&start| (start * column_stride) as u32)
                    .collect::<Vec<_>>();
                self.upload(bytemuck::cast_slice(&data), BufferUsages::STORAGE)
            })
            .as_ref()
            .map_err(Clone::clone)?;
        let dictionary = self.input_buffer(block_bytes as u64)?;
        {
            let mut dst = dictionary
                .slice(..block_bytes as u64)
                .get_mapped_range_mut();
            dst.par_chunks_exact_mut(size_of_val(blocks))
                .zip(systems)
                .for_each(|(chunk, (src, _))| chunk.copy_from_slice(bytemuck::cast_slice(src)));
        }
        dictionary.unmap();
        let rhs = self.mapped_input(rhs_bytes, BufferUsages::STORAGE, |dst| {
            for (chunk, (_, src)) in dst.chunks_exact_mut(size_of_val(weights)).zip(systems) {
                chunk.copy_from_slice(bytemuck::cast_slice(src));
            }
        })?;
        let output = self.output_buffer(rhs_bytes as u64)?;
        let group = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("FMS residual"),
            layout: &pipeline.get_bind_group_layout(0),
            // The shader derives its dictionary stride from the binding size.
            // Exclude any spare capacity from a larger preceding batch.
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: indices.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer(BufferBinding {
                        buffer: &dictionary,
                        offset: 0,
                        size: BufferSize::new(block_bytes as u64),
                    }),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: rhs.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(atoms as u32, batch as u32, 1);
        }
        self.submit(encoder.finish(), dictionary, &output, while_running)?;
        Ok(bytemuck::cast_slice(&output.slice(..).get_mapped_range()).to_vec())
    }

    pub(super) fn max_binding_bytes(&self) -> usize {
        self.device.limits().max_storage_buffer_binding_size as usize
    }

    pub(super) fn max_batch(&self, n: usize, cols: usize) -> usize {
        let m = n.next_multiple_of(16);
        let stride = m * (m + cols.next_multiple_of(16));
        self.max_binding_bytes() / (size_of::<Complex32>() * stride)
    }

    pub(super) fn solve_packed(
        &self,
        n: usize,
        cols: usize,
        batch: usize,
        pack: impl Fn(usize, &mut [Complex32], usize) + Sync,
        while_running: impl FnOnce(),
    ) -> Result<Vec<Vec<Complex32>>, String> {
        use wgpu::*;
        self.check_device()?;
        if batch == 0 {
            return Ok(Vec::new());
        }
        if n == 0
            || n > super::MAX_STATES
            || cols == 0
            || cols > self.device.limits().max_compute_workgroups_per_dimension as usize
        {
            return Err("unsupported FMS matrix dimensions for GPU".into());
        }
        let m = n.next_multiple_of(16);
        let width = m + cols.next_multiple_of(16);
        let stride = m * width;
        let size = (stride * batch * 8) as u64;
        let out_bytes = (m * cols * batch * 8) as u64;
        let d = &self.device;
        if batch > d.limits().max_compute_workgroups_per_dimension as usize
            || size > d.limits().max_storage_buffer_binding_size as u64
        {
            return Err("FMS batch too large for GPU".into());
        }
        let augmented = self.input_buffer(size)?;
        {
            let mut range = augmented.slice(..size).get_mapped_range_mut();
            let values: &mut [Complex32] = bytemuck::cast_slice_mut(&mut range);
            values
                .par_chunks_exact_mut(stride)
                .enumerate()
                .for_each(|(index, data)| {
                    pack(index, data, m);
                    // Restore the identity padding even if a previous batch
                    // had the same padded order but a different true size.
                    if n != m {
                        for col in data.chunks_exact_mut(m) {
                            col[n..].fill(Complex32::default());
                        }
                        data[n * m..m * m].fill(Complex32::default());
                        for i in n..m {
                            data[i * m + i].re = 1.;
                        }
                    }
                    data[(m + cols) * m..].fill(Complex32::default());
                });
        }
        augmented.unmap();
        let output = self.output_buffer(out_bytes)?;

        let alignment = (d.limits().min_uniform_buffer_offset_alignment as usize).max(16);
        let mut params = vec![0u32; m / 16 * alignment / 4];
        for (i, row) in params.chunks_exact_mut(alignment / 4).enumerate() {
            row[..4].copy_from_slice(&[m as u32, cols as u32, (16 * i) as u32, stride as u32]);
        }
        let uniform = self.upload(bytemuck::cast_slice(&params), BufferUsages::UNIFORM)?;
        let group = d.create_bind_group(&BindGroupDescriptor {
            label: Some("FMS"),
            layout: &self.layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: augmented.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer(BufferBinding {
                        buffer: &uniform,
                        offset: 0,
                        size: BufferSize::new(16),
                    }),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let mut encoder = d.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for i in 0..m / 16 {
                let end = (i + 1) * 16;
                pass.set_bind_group(0, &group, &[(alignment * i) as u32]);
                pass.set_pipeline(&self.normalize);
                pass.dispatch_workgroups(((width - end) / 16) as u32, batch as u32, 1);
                if end < m {
                    pass.set_pipeline(&self.update);
                    let rows = ((m - end) / 16) as u32;
                    let columns = ((width - end) / 16) as u32;
                    // Every fourth panel completes the trailing matrix.
                    // Otherwise only its leading block row and column are
                    // needed for the next pivot. Count the corner once.
                    if end % 64 == 0 {
                        pass.dispatch_workgroups(rows, columns, batch as u32);
                    } else {
                        pass.dispatch_workgroups(rows + columns - 1, 1, batch as u32);
                    }
                }
            }
            pass.set_pipeline(&self.backward);
            pass.dispatch_workgroups(cols as u32, batch as u32, 1);
        }
        self.submit(encoder.finish(), augmented, &output, while_running)?;
        let range = output.slice(..).get_mapped_range();
        let out: &[Complex32] = bytemuck::cast_slice(&range);
        Ok(out
            .chunks_exact(m * cols)
            .map(|data| {
                data.chunks_exact(m)
                    .flat_map(|column| &column[..n])
                    .copied()
                    .collect()
            })
            .collect())
    }

    #[cfg(test)]
    pub(super) fn solve(
        &self,
        n: usize,
        cols: usize,
        systems: &[(&[Complex32], &[Complex32])],
    ) -> Result<Vec<Vec<Complex32>>, String> {
        self.solve_packed(
            n,
            cols,
            systems.len(),
            |index, data, m| {
                let (a, b) = systems[index];
                for (dst, src) in data.chunks_exact_mut(m).zip(a.chunks_exact(n)) {
                    dst[..n].copy_from_slice(src);
                }
                for (dst, src) in data[m * m..].chunks_exact_mut(m).zip(b.chunks_exact(n)) {
                    dst[..n].copy_from_slice(src);
                }
            },
            || {},
        )
    }
}

#[cfg(test)]
#[test]
fn invalid_upload_returns_a_device_error_before_mapping() {
    // Isolate the error from the shared device used by other GPU tests.
    let Ok(solver) = Solver::new() else {
        return;
    };
    let error = solver
        .upload(&[0; 4], wgpu::BufferUsages::empty())
        .unwrap_err();
    assert!(!error.is_empty());
    assert_eq!(solver.check_device(), Err(error));
    let offsets = OnceLock::new();
    let product = solver.product(
        16,
        &offsets,
        &[0],
        &[(&[Complex32::default(); 256], &[Complex32::default(); 256])],
        || {},
    );
    assert!(product.is_err());
    assert!(offsets.get().is_none());
}
