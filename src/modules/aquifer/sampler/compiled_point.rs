//! Point-DAG wrapper used by aquifer noise lookups.

use std::sync::Arc;

use crate::modules::density_vm;
use crate::modules::density_vm::{CompiledDag, DagOp};
use crate::modules::noise::{NoiseLayerSpec, eval_noise_layers_point};

struct SingleNoise {
    layers: Arc<Vec<NoiseLayerSpec>>,
    xz_scale: f64,
    y_scale: f64,
}

pub(super) struct CompiledPoint {
    dag: Arc<CompiledDag>,
    single_noise: Option<SingleNoise>,
}

impl CompiledPoint {
    pub(super) fn new(dag: Arc<CompiledDag>) -> Self {
        let single_noise = match dag.insts.get(dag.root as usize) {
            Some(inst) => match &inst.op {
                DagOp::Noise {
                    layers,
                    xz_scale,
                    y_scale,
                } => Some(SingleNoise {
                    layers: Arc::clone(layers),
                    xz_scale: *xz_scale,
                    y_scale: *y_scale,
                }),
                _ => None,
            },
            None => None,
        };
        Self { dag, single_noise }
    }

    #[inline]
    pub(super) fn eval(&self, x: i32, y: i32, z: i32) -> Option<f32> {
        if let Some(noise) = &self.single_noise {
            return Some(eval_noise_layers_point(
                &noise.layers,
                x as f64,
                y as f64,
                z as f64,
                noise.xz_scale,
                noise.y_scale,
            ));
        }
        density_vm::eval_compiled_point(&self.dag, x, y, z)
    }

    pub(super) fn dag_uid(&self) -> u64 {
        self.dag.uid
    }
}
