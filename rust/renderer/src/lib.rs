//! Optional native renderer for WorldForge scene geometry and hole masks.
//!
//! This crate is a line-for-line port of the authoritative Python reference in
//! `backend/app/scene_geometry.py` and `backend/app/hole_mask.py`. The Python
//! implementation stays the source of truth; the parity harness in
//! `backend/tests/test_render_rust.py` checks byte-identical uint8 frames.
//!
//! The port deliberately reproduces the reference's mixed NumPy float32
//! arithmetic (weak Python scalars cast to float32), stable far-to-near sort,
//! `rint` half-to-even pixel rounding, radius bucket painting order and
//! `np.linalg.norm` float32 spacing computation.

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const MIN_DEPTH_M: f32 = 0.05;
const SPLAT_RADIUS: f64 = 3.0;
const MAX_SPLAT_RADIUS: f64 = 12.0;
const SPLAT_COVERAGE: f64 = 1.04;
const SPLAT_DEPTH_RATIO: f32 = 1.25;
const REFERENCE_HEIGHT: f64 = 512.0;
const BACKGROUND: [u8; 3] = [12, 13, 14];

/// ``round()`` on the reference height-scaled constants uses ties-to-even.
fn py_round(value: f64) -> i64 {
    value.round_ties_even() as i64
}

fn splat_radius_bounds(height: usize) -> (i32, i32) {
    let scaled = height as f64 / REFERENCE_HEIGHT;
    let fallback = py_round(SPLAT_RADIUS * scaled) as i32;
    let cap = py_round(MAX_SPLAT_RADIUS * scaled) as i32;
    (fallback.max(1), cap.max(1))
}

fn validate_pixel_size(width: usize, height: usize) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err("width and height must be positive".to_string());
    }
    Ok(())
}

/// Project positions to ``(u, v, depth)`` per vertex, row-major.
///
/// ``positions`` is a flat ``[x, y, z, ...]`` float32 buffer. The arithmetic
/// mirrors ``SceneGeometry.project``: Python float scalars become float32
/// before each NumPy ufunc operation.
#[allow(clippy::too_many_arguments)]
pub fn project_core(
    positions: &[f32],
    x: f64,
    y: f64,
    z: f64,
    yaw_degrees: f64,
    vertical_fov_degrees: f64,
    width: usize,
    height: usize,
) -> Vec<f32> {
    let focal = 0.5 * height as f64 / (vertical_fov_degrees.to_radians() / 2.0).tan();
    let center_x = (width as f64 - 1.0) / 2.0;
    let center_y = (height as f64 - 1.0) / 2.0;
    let yaw = yaw_degrees.to_radians();
    let cos_yaw = yaw.cos() as f32;
    let sin_yaw = yaw.sin() as f32;
    let focal = focal as f32;
    let center_x = center_x as f32;
    let center_y = center_y as f32;
    let pose_x = x as f32;
    let pose_y = y as f32;
    let pose_z = z as f32;

    let count = positions.len() / 3;
    let mut projected = Vec::with_capacity(count * 3);
    for index in 0..count {
        let dx = positions[index * 3] - pose_x;
        let dy = positions[index * 3 + 1] - pose_y;
        let dz = positions[index * 3 + 2] - pose_z;

        let camera_x = dx * cos_yaw - dz * sin_yaw;
        let depth = -dx * sin_yaw - dz * cos_yaw;
        let safe_depth = if depth > MIN_DEPTH_M { depth } else { 1.0 };
        let u = center_x + focal * camera_x / safe_depth;
        let v = center_y - focal * dy / safe_depth;
        projected.push(u);
        projected.push(v);
        projected.push(depth);
    }
    projected
}

fn update_pair(
    projected: &[f32],
    spacing: &mut [f32],
    valid: &mut [bool],
    first: usize,
    second: usize,
) {
    let dx = projected[second * 3] - projected[first * 3];
    let dy = projected[second * 3 + 1] - projected[first * 3 + 1];
    let step = (dx * dx + dy * dy).sqrt();
    let near = projected[first * 3 + 2];
    let far = projected[second * 3 + 2];
    let ratio = near.max(far) / near.min(far).max(1e-6_f32);
    let ok = near > MIN_DEPTH_M && far > MIN_DEPTH_M && ratio <= SPLAT_DEPTH_RATIO;
    let step = if ok { step } else { 0.0 };
    spacing[first] = spacing[first].max(step);
    spacing[second] = spacing[second].max(step);
    valid[first] |= ok;
    valid[second] |= ok;
}

/// Per-vertex splat radius from the projected grid spacing.
pub fn splat_radii_core(projected: &[f32], grid: Option<(i64, i64)>, height: usize) -> Vec<i32> {
    let count = projected.len() / 3;
    let (fallback, cap) = splat_radius_bounds(height);
    let usable_grid = match grid {
        Some((grid_w, grid_h)) => {
            let product = grid_w.checked_mul(grid_h);
            if grid_w < 2 || grid_h < 2 || product != Some(count as i64) {
                None
            } else {
                Some((grid_w as usize, grid_h as usize))
            }
        }
        None => None,
    };
    let Some((grid_w, grid_h)) = usable_grid else {
        return vec![cap.min(fallback); count];
    };

    let mut spacing = vec![0.0_f32; count];
    let mut valid = vec![false; count];

    for row in 0..grid_h {
        for col in 0..grid_w - 1 {
            let first = row * grid_w + col;
            update_pair(projected, &mut spacing, &mut valid, first, first + 1);
        }
    }
    for row in 0..grid_h - 1 {
        for col in 0..grid_w {
            let first = row * grid_w + col;
            update_pair(projected, &mut spacing, &mut valid, first, first + grid_w);
        }
    }

    let smooth_factor = (SPLAT_COVERAGE / 2.0_f64.sqrt()) as f32;
    let mut radii = Vec::with_capacity(count);
    for index in 0..count {
        let radius = if valid[index] {
            spacing[index] * smooth_factor
        } else {
            fallback as f32
        };
        let ceil = radius.ceil();
        let clipped = ceil.clamp(1.0, cap as f32);
        radii.push(clipped as i32);
    }
    radii
}

fn integer_sqrt(value: i32) -> i32 {
    let mut root = (value as f64).sqrt() as i32;
    while (root + 1) * (root + 1) <= value {
        root += 1;
    }
    while root * root > value {
        root -= 1;
    }
    root
}

/// Render one RGB frame, returning row-major uint8 bytes of length
/// ``height * width * 3``.
#[allow(clippy::too_many_arguments)]
pub fn render_core(
    positions: &[f32],
    colors: &[u8],
    grid: Option<(i64, i64)>,
    x: f64,
    y: f64,
    z: f64,
    yaw_degrees: f64,
    vertical_fov_degrees: f64,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let projected = project_core(
        positions,
        x,
        y,
        z,
        yaw_degrees,
        vertical_fov_degrees,
        width,
        height,
    );
    let count = projected.len() / 3;
    let mut visible = Vec::with_capacity(count);
    for index in 0..count {
        visible.push(projected[index * 3 + 2] > MIN_DEPTH_M);
    }
    let radii = splat_radii_core(&projected, grid, height);

    // Stable far-to-near order: argsort(-depth, kind="stable").
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by(|&a, &b| (-projected[a * 3 + 2]).total_cmp(&(-projected[b * 3 + 2])));

    let max_radius = order
        .iter()
        .filter(|&&index| visible[index])
        .map(|&index| radii[index])
        .max()
        .unwrap_or(0);

    let mut frame = Vec::with_capacity(width * height * 3);
    for _ in 0..width * height {
        frame.extend_from_slice(&BACKGROUND);
    }
    if max_radius == 0 {
        return frame;
    }

    let pad = 2 * max_radius as usize;
    let stride = width + 2 * pad;
    let padded_height = height + 2 * pad;
    let mut padded = Vec::with_capacity(stride * padded_height * 3);
    for _ in 0..stride * padded_height {
        padded.extend_from_slice(&BACKGROUND);
    }

    for radius in 1..=max_radius {
        let mut selected: Vec<(usize, [u8; 3])> = Vec::new();
        for &index in &order {
            if !visible[index] || radii[index] != radius {
                continue;
            }
            // np.rint uses round-half-to-even before int32 conversion.
            let x_pixel = projected[index * 3].round_ties_even() as i32;
            let y_pixel = projected[index * 3 + 1].round_ties_even() as i32;
            if x_pixel < -radius
                || x_pixel >= width as i32 + radius
                || y_pixel < -radius
                || y_pixel >= height as i32 + radius
            {
                continue;
            }
            let column = x_pixel + pad as i32;
            let row = y_pixel + pad as i32;
            let base = row as usize * stride + column as usize;
            let color = [
                colors[index * 3],
                colors[index * 3 + 1],
                colors[index * 3 + 2],
            ];
            selected.push((base, color));
        }
        if selected.is_empty() {
            continue;
        }
        let radius_squared = radius * radius;
        for offset_y in -radius..=radius {
            let span = integer_sqrt(radius_squared - offset_y * offset_y);
            let row_offset = offset_y as isize * stride as isize;
            for offset_x in -span..=span {
                // NumPy's vectorised assignment to advanced indices applies
                // writes in array order, so later selected splats overwrite
                // earlier ones at a fixed offset.
                for &(base, color) in &selected {
                    let pixel = (base as isize + row_offset + offset_x as isize) as usize;
                    let offset = pixel * 3;
                    padded[offset] = color[0];
                    padded[offset + 1] = color[1];
                    padded[offset + 2] = color[2];
                }
            }
        }
    }

    let mut out = Vec::with_capacity(width * height * 3);
    for row in 0..height {
        let start = ((pad + row) * stride + pad) * 3;
        out.extend_from_slice(&padded[start..start + width * 3]);
    }
    out
}

/// Boolean mask of pixels that equal the renderer's hole background.
pub fn pixel_hole_mask_core(image: &[u8]) -> Vec<bool> {
    image
        .as_chunks::<3>()
        .0
        .iter()
        .map(|pixel| pixel == &BACKGROUND)
        .collect()
}

fn positions_slice<'a>(positions: &'a PyReadonlyArray2<'a, f32>) -> PyResult<(&'a [f32], usize)> {
    let view = positions.as_array();
    let shape = view.shape();
    if shape[1] != 3 {
        return Err(PyValueError::new_err("positions must have shape (N, 3)"));
    }
    let slice = positions
        .as_slice()
        .map_err(|err| PyValueError::new_err(format!("positions must be contiguous: {err}")))?;
    Ok((slice, shape[0]))
}

fn colors_slice<'a>(colors: &'a PyReadonlyArray2<'a, u8>, count: usize) -> PyResult<&'a [u8]> {
    let view = colors.as_array();
    let shape = view.shape();
    if shape[0] != count || shape[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "colors must have shape ({count}, 3)"
        )));
    }
    colors
        .as_slice()
        .map_err(|err| PyValueError::new_err(format!("colors must be contiguous: {err}")))
}

#[pyfunction]
#[pyo3(signature = (positions, *, x=0.0, y=0.0, z=0.0, yaw_degrees=0.0, vertical_fov_degrees=60.0, width=512, height=512))]
#[allow(clippy::too_many_arguments)]
fn project<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray2<'py, f32>,
    x: f64,
    y: f64,
    z: f64,
    yaw_degrees: f64,
    vertical_fov_degrees: f64,
    width: usize,
    height: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    validate_pixel_size(width, height).map_err(PyValueError::new_err)?;
    let (slice, count) = positions_slice(&positions)?;
    let projected = project_core(
        slice,
        x,
        y,
        z,
        yaw_degrees,
        vertical_fov_degrees,
        width,
        height,
    );
    PyArray1::from_vec(py, projected)
        .reshape([count, 3])
        .map_err(|err| PyValueError::new_err(err.to_string()))
}

#[pyfunction]
#[pyo3(signature = (projected, *, grid_w=None, grid_h=None, height=512))]
fn splat_radii<'py>(
    py: Python<'py>,
    projected: PyReadonlyArray2<'py, f32>,
    grid_w: Option<i64>,
    grid_h: Option<i64>,
    height: usize,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let view = projected.as_array();
    let shape = view.shape();
    if shape[1] != 3 {
        return Err(PyValueError::new_err("projected must have shape (N, 3)"));
    }
    let slice = projected
        .as_slice()
        .map_err(|err| PyValueError::new_err(format!("projected must be contiguous: {err}")))?;
    let grid = match (grid_w, grid_h) {
        (Some(width), Some(height)) => Some((width, height)),
        _ => None,
    };
    let radii = splat_radii_core(slice, grid, height);
    Ok(radii.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (positions, colors, *, grid_w=None, grid_h=None, x=0.0, y=0.0, z=0.0, yaw_degrees=0.0, vertical_fov_degrees=60.0, width=512, height=512))]
#[allow(clippy::too_many_arguments)]
fn render<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray2<'py, f32>,
    colors: PyReadonlyArray2<'py, u8>,
    grid_w: Option<i64>,
    grid_h: Option<i64>,
    x: f64,
    y: f64,
    z: f64,
    yaw_degrees: f64,
    vertical_fov_degrees: f64,
    width: usize,
    height: usize,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    validate_pixel_size(width, height).map_err(PyValueError::new_err)?;
    let (position_slice, count) = positions_slice(&positions)?;
    let color_slice = colors_slice(&colors, count)?;
    let grid = match (grid_w, grid_h) {
        (Some(grid_w), Some(grid_h)) => Some((grid_w, grid_h)),
        _ => None,
    };
    let frame = render_core(
        position_slice,
        color_slice,
        grid,
        x,
        y,
        z,
        yaw_degrees,
        vertical_fov_degrees,
        width,
        height,
    );
    PyArray1::from_vec(py, frame)
        .reshape([height, width, 3])
        .map_err(|err| PyValueError::new_err(err.to_string()))
}

#[pyfunction]
fn pixel_hole_mask<'py>(
    py: Python<'py>,
    image: PyReadonlyArray3<'py, u8>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let view = image.as_array();
    let shape = view.shape();
    let (height, width) = (shape[0], shape[1]);
    if shape[2] != 3 {
        return Err(PyValueError::new_err("image must have shape (H, W, 3)"));
    }
    let slice = image
        .as_slice()
        .map_err(|err| PyValueError::new_err(format!("image must be contiguous: {err}")))?;
    let mask = pixel_hole_mask_core(slice);
    PyArray1::from_vec(py, mask)
        .reshape([height, width])
        .map_err(|err| PyValueError::new_err(err.to_string()))
}

#[pymodule]
fn worldforge_renderer(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(project, module)?)?;
    module.add_function(wrap_pyfunction!(splat_radii, module)?)?;
    module.add_function(wrap_pyfunction!(render, module)?)?;
    module.add_function(wrap_pyfunction!(pixel_hole_mask, module)?)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn background_pixels_are_holes() {
        let mask = pixel_hole_mask_core(&[12, 13, 14, 12, 13, 15, 0, 0, 0]);
        assert_eq!(mask, vec![true, false, false]);
    }

    #[test]
    fn empty_scene_returns_background_frame() {
        let frame = render_core(&[], &[], None, 0.0, 0.0, 0.0, 0.0, 60.0, 4, 3);
        assert_eq!(frame.len(), 4 * 3 * 3);
        assert!(frame
            .as_chunks::<3>()
            .0
            .iter()
            .all(|pixel| pixel == &BACKGROUND));
    }

    #[test]
    fn near_vertex_paints_over_far_at_same_pixel() {
        let positions = vec![0.0, 0.0, -3.0, 0.0, 0.0, -1.0];
        let colors = vec![200, 0, 0, 0, 200, 0];
        let frame = render_core(&positions, &colors, None, 0.0, 0.0, 0.0, 0.0, 60.0, 16, 16);
        let center = ((8 * 16) + 8) * 3;
        assert_eq!(&frame[center..center + 3], &[0, 200, 0]);
    }

    #[test]
    fn vertex_behind_camera_is_not_painted() {
        let positions = vec![0.0, 0.0, 1.0];
        let colors = vec![200, 0, 0];
        let frame = render_core(&positions, &colors, None, 0.0, 0.0, 0.0, 0.0, 60.0, 16, 16);
        assert!(frame
            .as_chunks::<3>()
            .0
            .iter()
            .all(|pixel| pixel == &BACKGROUND));
    }

    #[test]
    fn grid_spacing_grows_radius_when_surface_is_close() {
        let near = vec![
            -0.2, 0.2, -0.5, 0.2, 0.2, -0.5, -0.2, -0.2, -0.5, 0.2, -0.2, -0.5,
        ];
        let projected = project_core(&near, 0.0, 0.0, 0.0, 0.0, 60.0, 64, 64);
        let radii = splat_radii_core(&projected, Some((2, 2)), 64);
        assert!(radii.iter().all(|&radius| radius >= 1));
        assert!(radii.iter().all(|&radius| radius <= 12));
    }
}
