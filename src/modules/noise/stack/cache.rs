//! Identity cache for MC `Noise` / `NoiseStack` layer extraction.

use std::sync::Arc;

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{JByteArray, JObject, JObjectArray};
use mocha_jvm::{IdentityCache, NativeError};

use crate::bindings::mc::{McNoiseStack, McNoiseStackLayer, McPerlinNoise, McSmearedPerlinNoise};

use super::NoiseLayerSpec;

/// Extracts [`NoiseLayerSpec`]s from any MC 26.3 `Noise` object
/// (`NoiseStack`, `SmearedPerlinNoise`, or `PerlinNoise`).
pub(crate) fn extract_any_noise_layers(
    env: &mut JNIEnv<'_>,
    noise_obj: &JObject<'_>,
) -> Result<Option<Arc<Vec<NoiseLayerSpec>>>, NativeError> {
    if noise_obj.is_null() {
        return Ok(None);
    }
    if McNoiseStack::is_instance(env, noise_obj)? {
        return extract_or_lookup_stack_layers(env, noise_obj);
    }
    if McPerlinNoise::is_instance(env, noise_obj)? {
        let perms_obj = McPerlinNoise::perms(env, noise_obj)?;
        if perms_obj.is_null() {
            return Ok(None);
        }
        let perms_arr = JByteArray::from(perms_obj);
        let mut perms_i8 = [0i8; 256];
        env.get_byte_array_region(&perms_arr, 0, &mut perms_i8)?;
        let perms_u8 = perms_i8.map(|b| b as u8);
        let ox = McPerlinNoise::offset_x(env, noise_obj)?;
        let oy = McPerlinNoise::offset_y(env, noise_obj)?;
        let oz = McPerlinNoise::offset_z(env, noise_obj)?;
        let fudge = if McSmearedPerlinNoise::is_instance(env, noise_obj)? {
            Some(McSmearedPerlinNoise::fudge_y_scale(env, noise_obj)?)
        } else {
            None
        };
        return Ok(Some(Arc::new(vec![NoiseLayerSpec::from_perms_256(
            &perms_u8, ox, oy, oz, 1.0, 1.0, fudge,
        )])));
    }
    Ok(None)
}

/// `None` means this stack contains an unsupported custom `Noise` layer.
static NOISE_STACK_CACHE: IdentityCache<Option<Arc<Vec<NoiseLayerSpec>>>> = IdentityCache::new(128);

pub(super) fn extract_or_lookup_stack_layers(
    env: &mut JNIEnv<'_>,
    stack: &JObject<'_>,
) -> Result<Option<Arc<Vec<NoiseLayerSpec>>>, NativeError> {
    NOISE_STACK_CACHE.get_or_try_init(env, stack, |env, stack| {
        // Slow path (once per NoiseStack instance per world): extract all layers.
        let layers_obj = McNoiseStack::layers(env, stack)?;
        if layers_obj.is_null() {
            return Ok(None);
        }
        let layers_arr = JObjectArray::from(layers_obj);
        let len = env.get_array_length(&layers_arr)? as usize;
        let mut specs = Vec::with_capacity(len);
        let mut all_supported = len > 0;

        for i in 0..len {
            let layer_obj = env.get_object_array_element(&layers_arr, i as i32)?;
            if layer_obj.is_null() {
                all_supported = false;
                break;
            }
            let noise_obj = McNoiseStackLayer::noise(env, &layer_obj)?;
            if noise_obj.is_null() || !McPerlinNoise::is_instance(env, &noise_obj)? {
                all_supported = false;
                break;
            }
            let fudge_y_scale = if McSmearedPerlinNoise::is_instance(env, &noise_obj)? {
                Some(McSmearedPerlinNoise::fudge_y_scale(env, &noise_obj)?)
            } else {
                None
            };

            let frequency = McNoiseStackLayer::frequency(env, &layer_obj)?;
            let amplitude = McNoiseStackLayer::amplitude(env, &layer_obj)?;

            let perms_obj = McPerlinNoise::perms(env, &noise_obj)?;
            if perms_obj.is_null() {
                all_supported = false;
                break;
            }
            let perms_arr = JByteArray::from(perms_obj);
            let mut perms_i8 = [0i8; 256];
            env.get_byte_array_region(&perms_arr, 0, &mut perms_i8)?;
            let perms_u8: [u8; 256] = perms_i8.map(|b| b as u8);

            let offset_x = McPerlinNoise::offset_x(env, &noise_obj)?;
            let offset_y = McPerlinNoise::offset_y(env, &noise_obj)?;
            let offset_z = McPerlinNoise::offset_z(env, &noise_obj)?;

            specs.push(NoiseLayerSpec::from_perms_256(
                &perms_u8,
                offset_x,
                offset_y,
                offset_z,
                frequency,
                amplitude,
                fudge_y_scale,
            ));
        }

        Ok(if all_supported {
            Some(Arc::new(specs))
        } else {
            None
        })
    })
}
