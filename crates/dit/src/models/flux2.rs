//! `DitArchitecture` adapter wiring the standalone `flux-2` crate (`crates/models/flux-2`)
//! into `ember-dit`'s VMM streaming, graph capture, and `executor-api` execution substrate.

pub use flux_2::{
    FLUX2_MAX_TEXT_TOKENS, FLUX2_PATCH_PX, FLUX2_REFERENCE_TIME_STEP, FLUX2_ROPE_AXES_DIMS,
    FLUX2_ROPE_THETA, Flux2Config, Flux2Model, Flux2Variant, flux2_tensor_lane, grid_position_ids,
    looks_like_flux2_component, reference_time_index, text_position_ids,
};

use crate::graph::BlockGraphSpec;
use crate::models::{
    BlockGroupKind, BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor, ModelFamily,
};
use crate::scheduler::{FlowScheduleKind, build_schedule};
use crate::weights::QuantLane;

impl DitArchitecture for Flux2Model {
    fn family(&self) -> ModelFamily {
        ModelFamily::Flux2
    }

    fn variant_name(&self) -> String {
        Flux2Model::variant_name(self)
    }

    fn component_name(&self) -> &'static str {
        Flux2Model::component_name(self)
    }

    fn class_names(&self) -> &'static [&'static str] {
        Flux2Model::class_names(self)
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        Flux2Model::expected_tensors(self)
            .into_iter()
            .map(|t| ExpectedTensor {
                key: t.key,
                shape: t.shape,
                quantizable: t.quantizable,
                optional: t.optional,
            })
            .collect()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        Flux2Model::block_groups(self)
            .into_iter()
            .map(|g| BlockGroupSpec {
                name: g.name,
                kind: match g.kind {
                    flux_2::Flux2BlockGroupKind::PinnedShared => BlockGroupKind::PinnedShared,
                    flux_2::Flux2BlockGroupKind::StreamedBlock => BlockGroupKind::StreamedBlock,
                },
                tensor_keys: g.tensor_keys,
            })
            .collect()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        Flux2Model::estimate_activation_bytes(
            self,
            geom.batch,
            geom.total_sequence_tokens(FLUX2_PATCH_PX),
        )
    }

    fn default_schedule(&self, geom: &DenoiseGeometry, steps: usize, turbo: bool) -> Vec<f64> {
        let image_tokens = geom.latent_tokens(FLUX2_PATCH_PX);
        build_schedule(
            FlowScheduleKind::Flux2Empirical {
                image_tokens,
                turbo,
            },
            steps,
        )
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let plan = self.block_kernel_plan(
            block_index,
            geom.total_sequence_tokens(FLUX2_PATCH_PX),
            lane,
        );
        BlockGraphSpec {
            block_index: plan.block_index,
            name: plan.name,
            region_bytes: 0,
            estimated_ms: plan.estimated_ms,
            ops: plan.ops,
        }
    }
}
