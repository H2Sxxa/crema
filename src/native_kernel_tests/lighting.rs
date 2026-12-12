use crate::modules::lighting::simd_light::propagate_section_simd_relax;
#[test]
fn simd_light_relaxation_matches_manhattan_decay() {
    let opacity = [1u8; 4096];
    let mut emission = [0u8; 4096];
    emission[(8 << 8) | (8 << 4) | 8] = 15;
    let mut data = [0i8; 2048];
    let mut boundary = Vec::new();
    let updates = propagate_section_simd_relax(&opacity, &emission, &mut data, &mut boundary);
    assert!(updates > 1000);
    let get = |x: usize, y: usize, z: usize| -> u8 {
        let idx = (y << 8) | (z << 4) | x;
        let b = data[idx >> 1] as u8;
        if (idx & 1) == 0 { b & 0x0F } else { b >> 4 }
    };
    assert_eq!(get(8, 8, 8), 15);
    assert_eq!(get(0, 8, 8), 7);
    assert_eq!(get(15, 8, 8), 8);
    assert_eq!(get(8, 0, 8), 7);
    assert_eq!(get(8, 15, 8), 8);
    assert_eq!(get(0, 0, 0), 0);
    assert!(!boundary.is_empty());
}
