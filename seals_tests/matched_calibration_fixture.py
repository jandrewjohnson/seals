"""Tiny synthetic SEALS world for the calibration tasks and the projection allocation task.

8 x 8 fine cells in 2 x 2 coarse cells (aspect 4), seals7 classes, unequal pixel areas, a start map and an end map that
differ, year-dated class binaries and convolutions written where local_data_regressors_starting_values points, one static
additive regressor and one multiplicative protected mask. Everything runs the real task functions on a real ProjectFlow;
nothing here reimplements an allocator.
"""
import os

import numpy as np
import pandas as pd
from osgeo import gdal, osr

import hazelbean as hb

ALL_LABELS = ['urban', 'cropland', 'grassland', 'forest', 'othernat', 'water', 'other']
CHANGING_LABELS = ALL_LABELS[:5]
NDV = 255
START_YEAR, END_YEAR = 2000, 2015
FINE, COARSE = 0.25, 1.0
TOP, LEFT = 2.0, 10.0

U, C, G, F, O, W, X = 1, 2, 3, 4, 5, 6, 7
START = np.array([
    [F, F, F, F, G, G, C, C],
    [F, F, F, G, G, C, C, C],
    [F, F, O, O, G, C, U, C],
    [F, O, O, O, NDV, C, U, U],
    [W, W, F, F, G, G, O, O],
    [W, F, F, F, G, G, O, X],
    [F, F, F, C, C, G, O, X],
    [F, F, C, C, C, G, NDV, X],
], dtype=np.uint8)

END = np.array([
    [F, F, F, C, G, G, C, C],
    [F, F, C, G, G, C, C, U],
    [F, C, O, O, C, C, U, C],
    [F, O, O, G, NDV, C, U, U],
    [W, W, F, C, G, G, O, O],
    [W, F, F, C, G, G, C, X],
    [F, C, F, C, C, G, O, W],
    [F, F, C, C, C, G, NDV, X],
], dtype=np.uint8)

# The gridded allocator scales a score by 1 - (1 - coefficient) * layer: a layer value of 1 with coefficient 0 excludes the
# cell, and coefficient 1 makes the layer inert. The default world carries this layer with coefficient 1 (inert, as in the
# pre-change evidence); protection tests pass protection_mask() with coefficient 0.
PROTECTED = np.ones((8, 8), dtype=np.float64)
PROTECTED[0:2, 0:2] = 0.0


def hectares_per_fine_cell():
    """Unequal pixel areas: rows shrink like latitude and one column is larger, so a uniform-area request is wrong."""
    rows = np.linspace(80.0, 60.0, 8)[:, None]
    cols = np.ones(8)[None, :]
    cols[0, 5] = 1.5
    return rows * cols


def write_raster(path, array, cell_size, ndv=None, data_type=gdal.GDT_Float64):
    """GeoTIFF on the fixture grid (top-left at LEFT, TOP), EPSG:4326."""
    hb.create_directories(os.path.dirname(path))
    driver = gdal.GetDriverByName('GTiff')
    ds = driver.Create(path, array.shape[1], array.shape[0], 1, data_type)
    ds.SetGeoTransform((LEFT, cell_size, 0.0, TOP, 0.0, -cell_size))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    ds.SetProjection(srs.ExportToWkt())
    band = ds.GetRasterBand(1)
    if ndv is not None:
        band.SetNoDataValue(ndv)
    band.WriteArray(array)
    ds = None
    return path


def smooth(binary, sigma):
    """Deterministic stand-in for a class convolution: a normalized box blur of width 2 * sigma + 1."""
    from scipy.ndimage import uniform_filter
    return uniform_filter(binary.astype(np.float64), size=2 * int(sigma) + 1, mode='nearest')


def protection_mask():
    """1 = protected (used with coefficient 0): the top-left 2 x 2 cells and all of coarse cell (1, 1), where cropland was
    observed to expand, so that cropland request is infeasible."""
    protected = np.zeros((8, 8), dtype=np.float64)
    protected[0:2, 0:2] = 1.0
    protected[4:8, 4:8] = 1.0
    return protected


def build_world(root, protected=None):
    """Write every input raster under root and return their paths. protected defaults to PROTECTED."""
    protected = PROTECTED if protected is None else protected
    paths = {'root': root}
    data = os.path.join(root, 'data')
    paths['lulc'] = {START_YEAR: write_raster(os.path.join(data, 'lulc_%d.tif' % START_YEAR), START, FINE, NDV, gdal.GDT_Byte),
                     END_YEAR: write_raster(os.path.join(data, 'lulc_%d.tif' % END_YEAR), END, FINE, NDV, gdal.GDT_Byte)}
    ha_fine = hectares_per_fine_cell()
    paths['ha_fine'] = write_raster(os.path.join(data, 'ha_per_cell_fine.tif'), ha_fine, FINE)
    ha_coarse = ha_fine.reshape(2, 4, 2, 4).sum(axis=(1, 3))
    paths['ha_coarse'] = write_raster(os.path.join(data, 'ha_per_cell_coarse.tif'), ha_coarse, COARSE)
    paths['soil'] = write_raster(os.path.join(data, 'soil.tif'), np.arange(64, dtype=np.float64).reshape(8, 8) % 7, FINE)
    paths['protected'] = write_raster(os.path.join(data, 'protected.tif'), protected, FINE)
    fpi = os.path.join(root, 'fine_processed_inputs')
    paths['fine_processed_inputs_dir'] = fpi
    for year, lulc in ((START_YEAR, START), (END_YEAR, END)):
        for k, label in enumerate(ALL_LABELS, start=1):
            binary = (lulc == k).astype(np.float64)
            write_raster(os.path.join(fpi, 'lulc', 'esa', 'seals7', 'binaries', str(year),
                                      'binary_esa_seals7_%d_%s.tif' % (year, label)), binary, FINE)
            write_raster(os.path.join(fpi, 'lulc', 'esa', 'seals7', 'convolutions', str(year),
                                      'convolution_esa_seals7_%d_%s_gaussian_1.tif' % (year, label)), smooth(binary, 1), FINE)
    return paths


def base_project(root, paths, key_base_year):
    """A ProjectFlow carrying the attributes the calibration and allocation tasks read, for the fixture grid."""
    p = hb.ProjectFlow(project_dir=os.path.join(root, 'project'), run_mode='check')
    p.run_this = 1
    p.base_data_dir = os.path.join(root, 'base_data')
    p.fine_processed_inputs_dir = paths['fine_processed_inputs_dir']
    p.lulc_src_label, p.lulc_simplification_label = 'esa', 'seals7'
    p.all_class_labels = list(ALL_LABELS)
    p.class_labels = list(ALL_LABELS)
    p.all_class_indices = list(range(1, len(ALL_LABELS) + 1))
    p.changing_class_labels = list(CHANGING_LABELS)
    p.changing_class_indices = list(range(1, len(CHANGING_LABELS) + 1))
    p.key_base_year = key_base_year
    p.training_start_year, p.training_end_year = START_YEAR, END_YEAR
    p.lulc_simplified_paths = dict(paths['lulc'])
    p.aoi_lulc_simplified_paths = dict(paths['lulc'])
    p.base_year_lulc_path = paths['lulc'][key_base_year]
    p.aoi_ha_per_cell_fine_path = paths['ha_fine']
    p.aoi_ha_per_cell_coarse_path = paths['ha_coarse']
    p.ha_per_cell_coarse_path = paths['ha_coarse']
    p.fine_blocks_list = [0, 0, 8, 8, 0, 0]
    p.coarse_blocks_list = [0, 0, 2, 2, 0, 0]
    p.global_fine_blocks_list = list(p.fine_blocks_list)
    p.global_coarse_blocks_list = list(p.coarse_blocks_list)
    p.processing_resolution = 1.0
    p.gaussian_sigmas_to_test = [1]
    p.static_regressor_paths = {'soil': paths['soil']}
    p.allow_contracting = 0
    p.num_generations = 1
    p.calibration_reporting_level = 0
    p.cython_reporting_level = 0
    p.output_writing_level = 0
    p.write_calibration_generation_arrays = 0
    p.write_projected_coarse_change_chunks = 0
    p.skip_created_downscaling_zones = 0
    p.calibration_parameters_override_dict = {}
    p.use_calibration_created_coefficients = 0
    p.is_magpie_run, p.is_gtap1_run = False, False
    p.luh_scenario_labels, p.policy_scenario_labels = [], []
    p.scenario_years = [START_YEAR]
    p.lulc_ndv = NDV
    return p


def write_starting_coefficients(p, out_path, protected_path, protected_coefficient=1.0):
    """Run the real local_data_regressors_starting_values builder, then append the protected multiplicative row."""
    from seals import seals_generate_base_data
    p.cur_dir = os.path.dirname(out_path)
    hb.create_directories(p.cur_dir)
    seals_generate_base_data.local_data_regressors_starting_values(p)
    df = pd.read_csv(p.local_data_regressors_starting_values_path)
    protected_row = {'spatial_regressor_name': 'protected', 'data_location': protected_path, 'type': 'multiplicative'}
    protected_row.update({'class_' + label: protected_coefficient for label in CHANGING_LABELS})
    df = pd.concat([df, pd.DataFrame([protected_row])], ignore_index=True)
    df.to_csv(p.local_data_regressors_starting_values_path, index=False)
    return p.local_data_regressors_starting_values_path


def calibration_tile(p, root_name='calibration'):
    """Directories as the calibration iterator lays them out: intermediate/calibration/<tile>/<task>."""
    tile_dir = os.path.join(p.intermediate_dir, root_name, '0_0')
    prepare_dir = os.path.join(tile_dir, 'calibration_prepare_lulc')
    zones_dir = os.path.join(tile_dir, 'calibration_zones')
    hb.create_directories(prepare_dir)
    hb.create_directories(zones_dir)
    return tile_dir, prepare_dir, zones_dir


def run_calibration(p):
    """Run the real calibration_prepare_lulc and calibration_zones tasks on the tile; return the zones dir."""
    from seals import seals_main
    tile_dir, prepare_dir, zones_dir = calibration_tile(p)
    p.cur_dir_parent_dir = tile_dir
    p.calibration_prepare_lulc_dir = prepare_dir
    p.projected_coarse_change_dir = prepare_dir
    p.cur_dir = prepare_dir
    seals_main.calibration_prepare_lulc(p)
    p.cur_dir = zones_dir
    seals_main.calibration_zones(p)
    return zones_dir


def run_projection(p, coefficients_path, requests_by_label, year, previous_year, root_name='allocation', prepare=False):
    """Run the real allocation task for one step from previous_year with the given coarse requests (ha) and coefficients.

    prepare=True passes the table through seals_utils.prepare_allocation_coefficients first, as allocation_zones does.
    The default reads it as is, which is how the before/after evidence (validation/capture_outputs.py) was made.
    """
    from seals import seals_main
    tile_dir = os.path.join(p.intermediate_dir, root_name, '0_0')
    cur_dir = os.path.join(tile_dir, 'allocation')
    change_dir = os.path.join(tile_dir, 'coarse_change')
    hb.create_directories(cur_dir)
    p.exogenous_label, p.climate_label, p.model_label, p.counterfactual_label = 'ssp2', 'rcp45', 'fixture', 'bau'
    p.scenario_label = 'fixture'
    p.year, p.previous_year = year, previous_year
    p.years = [year]
    p.projected_coarse_change_dir = change_dir
    from seals import seals_utils
    for path, label in zip(seals_utils.projected_coarse_change_paths(p), p.changing_class_labels):
        write_raster(path, np.asarray(requests_by_label[label], dtype=np.float64), COARSE)
    p.calibration_parameters_source = coefficients_path
    p.combined_calibration_parameters_df = pd.read_csv(coefficients_path)
    if prepare:
        # As allocation_zones: rebuild the presence constraints and re-root the layers for this run.
        p.combined_calibration_parameters_df = seals_utils.prepare_allocation_coefficients(p, p.combined_calibration_parameters_df, coefficients_path)
    p.cur_dir_parent_dir = tile_dir
    p.cur_dir = cur_dir
    seals_main.allocation(p)
    name = 'lulc_esa_seals7_ssp2_rcp45_fixture_bau_%d.tif' % year
    return os.path.join(cur_dir, name)
