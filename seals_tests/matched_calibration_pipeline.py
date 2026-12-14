"""Synthetic world run through the REAL calibration task chain, for projection-matched calibration tests.

24 x 24 fine cells (1/12 degree) in 2 x 2 coarse cells (1 degree), which are also the four 1-degree processing tiles.
Nothing here pre-bakes a task's output: the run loads its scenarios CSV with hb.initialize_scenarios and
seals_initialize_project.initialize_project, then executes generated_kernels, lulc_binaries, lulc_convolutions,
local_data_regressors_starting_values, coarse_observed_ha_difference, the calibration iterator (with its pruning),
calibration_prepare_lulc, calibration_zones and combined_trained_coefficients on a ProjectFlow. Projection parity then
runs the combined table through seals_utils.prepare_allocation_coefficients (what allocation_zones calls) and the real
allocation task, with requests written as GeoTIFFs.

The fixture stands in only for the tasks that need real base data (project_aoi, lulc_clip, lulc_simplifications): it
writes the simplified maps, pixel areas and one static regressor, and sets the attributes those tasks would set.

Tiles (coarse row, coarse col):
    (0, 0) forest to cropland and grassland, othernat to cropland; water, other and urban cells carry the highest soil
           score, so a fit that ignored the presence constraints would place on them.
    (0, 1) a count-neutral swap of one cropland and one grassland pixel between rows of different area: zero change in
           pixel counts, nonzero per-pixel net hectares.
    (1, 0) no change.
    (1, 1) urban and cropland expansion into othernat, with two cells missing in both years and one missing at the start.
"""
import os

import numpy as np
import pandas as pd
from osgeo import gdal, osr

import hazelbean as hb

NDV = 255
START_YEAR, END_YEAR = 2000, 2015
FINE, COARSE = 1.0 / 12.0, 1.0
TOP, LEFT = 2.0, 10.0
N = 24
U, C, G, F, O, W, X = 1, 2, 3, 4, 5, 6, 7
CHANGING_LABELS = ['urban', 'cropland', 'grassland', 'forest', 'othernat']
BASE_DATA_DIR = os.path.join(os.path.expanduser('~'), 'Files', 'base_data')
LULC_CORRESPONDENCE = os.path.join(BASE_DATA_DIR, 'seals', 'default_inputs', 'esa_seals7_correspondence.csv')
COARSE_CORRESPONDENCE = os.path.join(BASE_DATA_DIR, 'seals', 'default_inputs', 'luh2-14_seals7_correspondence.csv')


def maps():
    """The start and end class maps (uint8, NDV = 255)."""
    start = np.full((N, N), F, dtype=np.uint8)
    # Tile (0, 0)
    start[0:6, 8:12] = C
    start[0:2, 0:2] = U
    start[9:12, 0:3] = W
    start[9:12, 9:12] = X
    start[6:9, 4:8] = O
    # Tile (0, 1)
    start[0:12, 12:24] = G
    start[8:12, 12:16] = C
    # Tile (1, 0): forest and othernat, unchanged
    start[12:24, 0:12] = F
    start[18:24, 6:12] = O
    # Tile (1, 1)
    start[12:24, 12:24] = O
    start[12:15, 20:24] = U
    start[18:24, 12:16] = C
    start[21:24, 21:24] = W
    start[16, 16:18] = NDV
    start[16, 18] = NDV        # missing at the start only: not placeable, observed at the end

    end = start.copy()
    end[0:6, 6:8] = C          # forest -> cropland, next to cropland
    end[6:8, 4:6] = C          # othernat -> cropland
    end[10:12, 5:7] = G        # forest -> grassland
    end[11, 15] = G            # count-neutral swap in tile (0, 1): row 11 (smaller) loses a cropland pixel...
    end[0, 20] = C             # ...row 0 (larger) gains one
    end[15, 20:24] = U         # othernat -> urban
    end[16:18, 12:16] = C      # othernat -> cropland
    end[16, 18] = O
    return start, end


def hectares_per_fine_cell():
    """Unequal pixel areas: rows shrink like latitude and two columns are larger."""
    ha = np.repeat(np.linspace(90.0, 70.0, N)[:, None], N, axis=1)
    ha[:, 5] *= 1.25
    ha[:, 17] *= 1.25
    return ha


def soil():
    """A static additive regressor; water, other and urban cells score highest."""
    start, _ = maps()
    r, c = np.mgrid[0:N, 0:N]
    score = ((r * 7 + c * 3) % 5).astype(np.float64)
    score[np.isin(start, [W, X, U])] = 10.0
    return score


def write_raster(path, array, cell_size, ndv=None, data_type=gdal.GDT_Float64):
    """GeoTIFF on the fixture grid (top-left at LEFT, TOP), EPSG:4326."""
    hb.create_directories(os.path.dirname(path))
    ds = gdal.GetDriverByName('GTiff').Create(path, array.shape[1], array.shape[0], 1, data_type)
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


def build_world(root, end_override=None):
    """Write the simplified maps, pixel areas and soil under root/data and return their paths."""
    start, end = maps()
    if end_override is not None:
        end = end_override(end.copy())
    data = os.path.join(root, 'data')
    paths = {'lulc': {START_YEAR: write_raster(os.path.join(data, 'lulc_esa_seals7_%d.tif' % START_YEAR), start, FINE, NDV, gdal.GDT_Byte),
                      END_YEAR: write_raster(os.path.join(data, 'lulc_esa_seals7_%d.tif' % END_YEAR), end, FINE, NDV, gdal.GDT_Byte)}}
    ha = hectares_per_fine_cell()
    paths['ha_fine'] = write_raster(os.path.join(data, 'ha_per_cell_fine.tif'), ha, FINE)
    paths['ha_coarse'] = write_raster(os.path.join(data, 'ha_per_cell_coarse.tif'), ha.reshape(2, 12, 2, 12).sum(axis=(1, 3)), COARSE)
    paths['soil'] = write_raster(os.path.join(data, 'soil.tif'), soil(), FINE)
    return paths


def write_scenarios_csv(path, paths, methods=('',)):
    """A calibration scenarios CSV: one baseline row per entry of methods (its calibration_allocation_method cell)."""
    rows = []
    for c, method in enumerate(methods):
        rows.append({'scenario_label': 'baseline_fixture_%d' % c, 'scenario_type': 'baseline', 'aoi': 'fixture',
                     'exogenous_label': 'baseline', 'climate_label': 'rcp45', 'model_label': 'fixture', 'counterfactual_label': '',
                     'years': '%d %d' % (START_YEAR, END_YEAR), 'baseline_reference_label': '',
                     'base_years': '%d %d' % (START_YEAR, END_YEAR), 'key_base_year': END_YEAR,
                     'comparison_counterfactual_labels': '', 'time_dim_adjustment': '', 'coarse_projections_input_path': '3600',
                     'lulc_src_label': 'esa', 'lulc_simplification_label': 'seals7', 'lulc_correspondence_path': LULC_CORRESPONDENCE,
                     'coarse_src_label': 'luh2-14', 'coarse_simplification_label': 'seals7', 'coarse_correspondence_path': COARSE_CORRESPONDENCE,
                     'lc_class_varname': 'all_variables', 'dimensions': 'time', 'calibration_parameters_source': 'calibration_task',
                     'base_year_lulc_path': paths['lulc'][END_YEAR], 'calibration_allocation_method': method})
    hb.create_directories(os.path.dirname(path))
    pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')
    return path


def fine_processed_inputs(p):
    """Stand-in parent for the fine-input tasks: the fixture writes the simplified maps itself."""
    return p


def build_task_tree(p):
    """The calibration part of build_complete_run_task_tree, minus the base-data tasks the fixture stands in for."""
    from seals import seals_generate_base_data, seals_main, seals_process_coarse_timeseries
    p.fine_processed_inputs_task = p.add_task(fine_processed_inputs)
    p.generated_kernels_task = p.add_task(seals_generate_base_data.generated_kernels, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_binaries_task = p.add_task(seals_generate_base_data.lulc_binaries, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_convolutions_task = p.add_task(seals_generate_base_data.lulc_convolutions, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.local_data_regressors_starting_values_task = p.add_task(seals_generate_base_data.local_data_regressors_starting_values)
    p.coarse_observed_ha_difference_task = p.add_task(seals_process_coarse_timeseries.coarse_observed_ha_difference)
    p.calibration_task = p.add_iterator(seals_main.calibration, run_in_parallel=0, skip_existing=0)
    p.calibration_prepare_lulc_task = p.add_task(seals_main.calibration_prepare_lulc, parent=p.calibration_task, skip_existing=0)
    p.calibration_zones_task = p.add_task(seals_main.calibration_zones, parent=p.calibration_task, skip_existing=0)
    p.combined_trained_coefficients_task = p.add_task(seals_main.combined_trained_coefficients)


def make_project(root, paths, methods=('',), attribute_method=None, **settings):
    """A configured calibration ProjectFlow on the fixture world, through the real scenario loading and initializer.

    settings are set on p after initialize_project; additional_protected_class_labels and allow_contracting among them
    must be set before execute, which they are.
    """
    from seals import seals_initialize_project
    p = hb.ProjectFlow(project_dir=os.path.join(root, 'project'), run_mode='check')
    p.run_in_parallel = 0
    # An empty base data folder: a machine's real base data may hold key_base_year convolutions, which lulc_convolutions
    # would then find and not generate here.
    p.base_data_dir = os.path.join(root, 'base_data')
    build_task_tree(p)
    scenarios_path = write_scenarios_csv(os.path.join(root, 'scenarios.csv'), paths, methods)
    hb.initialize_scenarios(p, scenarios_path)
    if attribute_method is not None:
        p.calibration_allocation_method = attribute_method  # set by a run file after the scenarios are loaded
    seals_initialize_project.initialize_project(p)
    # What project_aoi, lulc_clip and lulc_simplifications would set for this AOI.
    p.bb = [LEFT, TOP - N * FINE, LEFT + N * FINE, TOP]
    p.lulc_simplified_paths = dict(paths['lulc'])
    p.aoi_lulc_simplified_paths = dict(paths['lulc'])
    p.aoi_ha_per_cell_fine_path = paths['ha_fine']
    p.aoi_ha_per_cell_coarse_path = paths['ha_coarse']
    p.ha_per_cell_coarse_path = paths['ha_coarse']
    p.static_regressor_paths = {'soil': paths['soil']}
    # Small run settings.
    p.gaussian_sigmas_to_test = [1]
    p.num_generations = 1
    p.processing_resolution = 1.0
    p.subset_of_blocks_to_run = None
    p.run_only_first_element_of_each_iterator = 0
    p.allow_contracting = 0
    p.calibration_reporting_level = 0
    p.is_magpie_run, p.is_gtap1_run = False, False
    p.luh_scenario_labels, p.policy_scenario_labels = [], []
    p.lulc_ndv = NDV
    for key, value in settings.items():
        setattr(p, key, value)
    return p


def calibration_tiles(p):
    """{tile id: trained coefficients path} for the tiles the run calibrated."""
    calibration_dir = os.path.join(p.intermediate_dir, 'calibration')
    out = {}
    for tile in sorted(os.listdir(calibration_dir)):
        path = os.path.join(calibration_dir, tile, 'calibration_zones', 'trained_coefficients_zone_' + tile + '.csv')
        if os.path.exists(path):
            out[tile] = path
    return out


def tile_blocks(p, tile):
    """(fine block, coarse block) of a 1-degree tile id in the AOI rasters."""
    global_processing = hb.pyramids.get_global_block_list_from_resolution_and_bb(1.0, 1.0, p.bb)
    fine = hb.pyramids.get_subglobal_block_list_from_resolution_and_bb(1.0, FINE, p.bb)
    coarse = hb.pyramids.get_subglobal_block_list_from_resolution_and_bb(1.0, COARSE, p.bb)
    for c, block in enumerate(global_processing):
        if '%d_%d' % (block[0], block[1]) == tile:
            return fine[c], coarse[c]
    raise KeyError(tile)


def project_tile(p, tile, requests_by_label, data_type=gdal.GDT_Float64, allow_contracting=None, root_name='allocation'):
    """Allocate one tile from the start map with the run's combined coefficients, through prepare_allocation_coefficients
    and the real allocation task. requests_by_label: {changing label: coarse request array (ha)}, written as GeoTIFFs of
    data_type. Returns the projected map of the tile."""
    from seals import seals_main, seals_utils
    q = hb.ProjectFlow(project_dir=p.project_dir, run_mode='check')
    for key in ('base_data_dir', 'fine_processed_inputs_dir', 'lulc_src_label', 'lulc_simplification_label', 'all_class_labels',
                'all_class_indices', 'class_labels', 'changing_class_labels', 'changing_class_indices', 'gaussian_sigmas_to_test',
                'aoi_ha_per_cell_fine_path', 'aoi_ha_per_cell_coarse_path', 'processing_resolution', 'cython_reporting_level',
                'additional_protected_class_labels', 'lulc_simplified_paths', 'aoi_lulc_simplified_paths', 'bb'):
        if hasattr(p, key):
            setattr(q, key, getattr(p, key))
    q.run_this = 1
    q.key_base_year = START_YEAR
    q.base_year_lulc_path = p.lulc_simplified_paths[START_YEAR]
    q.allow_contracting = p.allow_contracting if allow_contracting is None else allow_contracting
    fine_block, coarse_block = tile_blocks(p, tile)
    q.fine_blocks_list, q.coarse_blocks_list = list(fine_block), list(coarse_block)
    q.global_fine_blocks_list, q.global_coarse_blocks_list = list(fine_block), list(coarse_block)
    q.output_writing_level, q.write_projected_coarse_change_chunks, q.write_calibration_generation_arrays = 0, 0, 0
    q.skip_created_downscaling_zones, q.use_calibration_created_coefficients = 0, 0
    q.calibration_parameters_override_dict = {}
    q.lulc_ndv = NDV
    tile_dir = os.path.join(q.intermediate_dir, root_name, tile)
    q.cur_dir_parent_dir = tile_dir
    q.cur_dir = os.path.join(tile_dir, 'allocation')
    hb.create_directories(q.cur_dir)
    q.exogenous_label, q.climate_label, q.model_label, q.counterfactual_label = 'ssp2', 'rcp45', 'fixture', 'bau'
    q.scenario_label = 'fixture'
    q.year, q.previous_year, q.years = END_YEAR, START_YEAR, [END_YEAR]
    q.projected_coarse_change_dir = os.path.join(tile_dir, 'coarse_change')
    # Production coarse change rasters cover the AOI; the tile's requests go in its own coarse cell.
    for path, label in zip(seals_utils.projected_coarse_change_paths(q), q.changing_class_labels):
        aoi_requests = np.zeros((N // 12, N // 12), dtype=np.float64)
        aoi_requests[coarse_block[1]:coarse_block[1] + coarse_block[3], coarse_block[0]:coarse_block[0] + coarse_block[2]] = requests_by_label[label]
        write_raster(path, aoi_requests, COARSE, data_type=data_type)
    q.calibration_parameters_source = p.combined_calibration_file_path
    combined = pd.read_csv(p.combined_calibration_file_path)
    q.combined_calibration_parameters_df = seals_utils.prepare_allocation_coefficients(q, combined, p.combined_calibration_file_path)
    seals_main.allocation(q)
    return hb.as_array(os.path.join(q.cur_dir, 'lulc_esa_seals7_ssp2_rcp45_fixture_bau_%d.tif' % END_YEAR)).astype(np.int64)


def tile_requests(zones_dir, data_type=None):
    """{changing label: coarse request array} from a tile's observed_net_requests_ha.csv, parsed round-trip exact."""
    table = pd.read_csv(os.path.join(zones_dir, 'observed_net_requests_ha.csv'), float_precision='round_trip')
    out = {}
    for label in CHANGING_LABELS:
        rows = table[table.class_label == label].sort_values(['coarse_row', 'coarse_col'])
        n_r, n_c = rows.coarse_row.max() + 1, rows.coarse_col.max() + 1
        out[label] = rows.request_passed_ha.values.reshape(n_r, n_c)
    return out


def tile_id(p, coarse_row, coarse_col):
    """The calibration tile id (directory name) of a coarse cell of the fixture."""
    global_processing = hb.pyramids.get_global_block_list_from_resolution_and_bb(1.0, 1.0, p.bb)
    fine = hb.pyramids.get_subglobal_block_list_from_resolution_and_bb(1.0, FINE, p.bb)
    for c, block in enumerate(fine):
        # Blocks are [col, row, width, height, ...] in fine cells.
        if block[1] // 12 == coarse_row and block[0] // 12 == coarse_col:
            return '%d_%d' % (global_processing[c][0], global_processing[c][1])
    raise KeyError((coarse_row, coarse_col))


def tile_slice(coarse_row, coarse_col):
    return slice(12 * coarse_row, 12 * coarse_row + 12), slice(12 * coarse_col, 12 * coarse_col + 12)


def run(root, methods=('projection',), end_override=None, **settings):
    """Build the world, configure and execute the real chain; return (p, paths)."""
    paths = build_world(str(root), end_override)
    p = make_project(str(root), paths, methods, **settings)
    p.execute()
    return p, paths
