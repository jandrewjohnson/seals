"""The real allocation_zones and allocation tasks through ProjectFlow, year after year, on a tiny synthetic grid.

One processing zone of 2 x 2 degrees: 8 x 8 fine pixels of 0.25 degrees and 2 x 2 coarse cells of 1 degree, so the block lists are the ones
hazelbean computes from the bounding box. allocation_zones drops a year whose coarse change is zero everywhere, exactly as in a full run, so
that year writes no tile. Allocation runs the real gridded kernel on the presence constraints prepare_allocation_coefficients builds.

The tests check that each year starts from the latest earlier accepted map and locks the pixels that map's own cumulative_change_happened
marks, and that a rerun which recomputes a map writes its masks again from that same pass."""
import os

import numpy as np
import pandas as pd
import pytest
import hazelbean as hb
from osgeo import gdal

from seals import seals_initialize_project, seals_main
import test_donor_restrictions as donor
from test_regional_demand_feasibility import ALL_LABELS, IDS, LABELS, NDV, build, write_raster

BASE_YEAR = 2017
SCENARIO = ('ssp2', 'rcp45', 'luh2-message', 'bau')
ZONE = '90_44'                       # the zone's column and row on the global 2-degree processing grid
TILE = 'lulc_esa_seals7_ssp2_rcp45_luh2-message_bau_{}.tif'
CHANGE = ('intermediate', 'coarse_change', 'coarse_simplified_ha_difference_from_previous_year') + SCENARIO

def top_cell_gain(hectares):
    """Coarse budgets in which only the top left cell changes: cropland gains from forest, which holds 12 pixels there."""
    budgets = {label: np.zeros((2, 2)) for label in LABELS}
    budgets['cropland'][0, 0], budgets['forest'][0, 0] = hectares, -hectares
    return budgets

def no_change():
    return {label: np.zeros((2, 2)) for label in LABELS}

def write_budgets(project_dir, year, previous_year, budgets):
    directory = os.path.join(project_dir, *CHANGE, str(year))
    for label, array in budgets.items():
        name = '%s_%d_%d_ha_diff_%s_%s_%s_%s.tif' % ((label, year, previous_year) + SCENARIO)
        write_raster(os.path.join(directory, name), array.astype(np.float64), 1.0, -9999.0, gdal.GDT_Float64)

def scenario_years(p):
    """Stand-in for the allocations iterator: one iteration per year of one scenario."""
    if p.run_this:
        years = p.years
        p.iterator_replacements = {
            'year': years, 'previous_year': [BASE_YEAR] + years[:-1],
            'projected_coarse_change_dir': [os.path.join(p.project_dir, *CHANGE, str(y)) for y in years],
            'cur_dir_parent_dir': [os.path.join(p.cur_dir, *SCENARIO, str(y)) for y in years]}
    return p

def run(root, budgets_by_year):
    """Run allocation_zones and allocation for every year in budgets_by_year, in order, reusing whatever an earlier run left in root."""
    years = sorted(budgets_by_year)
    paths = build(os.path.join(root, 'in'), {}, years=years)
    lulc = hb.as_array(paths['lulc'])
    preference_path = os.path.join(root, 'in', 'preference.tif')
    write_raster(preference_path, donor.suitability(lulc), 0.25, -9999.0, gdal.GDT_Float64)
    df = pd.read_csv(paths['coefficients'])
    df.loc[df['spatial_regressor_name'] == 'suitability', 'data_location'] = preference_path
    df.to_csv(paths['coefficients'], index=False)
    ha_coarse_path = os.path.join(root, 'in', 'ha_coarse.tif')
    write_raster(ha_coarse_path, np.full((2, 2), 16.0), 1.0, -9999.0, gdal.GDT_Float64)
    project_dir = os.path.join(root, 'project')
    previous = BASE_YEAR
    for year in years:
        write_budgets(project_dir, year, previous, budgets_by_year[year])
        previous = year

    p = hb.ProjectFlow(project_dir=project_dir)
    seals_initialize_project.set_advanced_options(p)
    p.output_writing_level = 1           # also writes change_happened and change_year
    p.gaussian_sigmas_to_test = []
    p.calibration_parameters_override_dict = {}
    p.key_base_year = BASE_YEAR
    p.base_years = [BASE_YEAR]
    p.years = years
    p.lulc_simplified_paths = p.aoi_lulc_simplified_paths = {BASE_YEAR: paths['lulc']}
    p.base_year_lulc_path = paths['lulc']
    p.aoi_ha_per_cell_fine_path, p.aoi_ha_per_cell_coarse_path = paths['ha'], ha_coarse_path
    p.fine_processed_inputs_dir = paths['fine_processed_inputs_dir']
    p.calibration_parameters_source = paths['coefficients']
    p.changing_class_indices, p.changing_class_labels, p.all_class_labels = IDS, LABELS, ALL_LABELS
    p.all_class_indices = list(range(1, len(ALL_LABELS) + 1))
    p.lulc_src_label, p.lulc_simplification_label = 'esa', 'seals7'
    p.exogenous_label, p.climate_label, p.model_label, p.counterfactual_label = SCENARIO
    p.scenario_label = '_'.join(SCENARIO)
    p.regional_projections_input_path = ''      # coarse change read from intermediate/coarse_change, as a run without regions does
    p.aoi, p.bb = 'fixture', [0.0, 0.0, 2.0, 2.0]
    p.processing_resolution, p.coarse_resolution, p.fine_resolution = 2.0, 1.0, 0.25
    iterator = p.add_iterator(scenario_years)
    zones = p.add_iterator(seals_main.allocation_zones, parent=iterator)
    p.add_task(seals_main.allocation, parent=zones)
    p.execute()
    return p

def tile_dir(root, year):
    return os.path.join(root, 'project', 'intermediate', 'scenario_years', *SCENARIO, str(year), 'allocation_zones', ZONE, 'allocation')

def read(root, year, name):
    path = os.path.join(tile_dir(root, year), name)
    return hb.as_array(path) if hb.path_exists(path) else None

def base(root):
    return hb.as_array(os.path.join(root, 'in', 'lulc_2017.tif'))

def test_a_year_without_change_writes_no_tile_and_the_next_year_keeps_the_earlier_lock(tmp_path):
    """2018 turns 4 forest pixels to cropland, 2019 changes nothing and is dropped, 2020 turns 4 more. 2020 must start from the 2018 map and
    lock the 2018 pixels, so its cumulative mask holds both years' changes and matches the map against the base."""
    root = str(tmp_path)
    run(root, {2018: top_cell_gain(4.0), 2019: no_change(), 2020: top_cell_gain(4.0)})
    assert read(root, 2019, TILE.format(2019)) is None
    map_2018, map_2020 = read(root, 2018, TILE.format(2018)), read(root, 2020, TILE.format(2020))
    lock_2018, lock_2020 = read(root, 2018, 'cumulative_change_happened.tif'), read(root, 2020, 'cumulative_change_happened.tif')
    assert lock_2018.sum() == 4 and lock_2020.sum() == 8
    assert np.all(lock_2020[lock_2018 == 1] == 1)
    assert np.all(map_2020[lock_2018 == 1] == map_2018[lock_2018 == 1])        # locked pixels did not change again
    assert np.array_equal(lock_2020 == 1, map_2020 != base(root))
    assert np.array_equal(read(root, 2020, 'change_happened.tif') == 1, map_2020 != map_2018)

def test_a_rerun_that_recomputes_a_map_writes_its_masks_again(tmp_path):
    """After a full run, 2020's map is removed and its demand doubled. The recomputed map, its change and its lock must come from one pass."""
    root = str(tmp_path)
    run(root, {2018: top_cell_gain(4.0), 2019: no_change(), 2020: top_cell_gain(2.0)})
    os.remove(os.path.join(tile_dir(root, 2020), TILE.format(2020)))
    run(root, {2018: top_cell_gain(4.0), 2019: no_change(), 2020: top_cell_gain(4.0)})
    map_2018, map_2020 = read(root, 2018, TILE.format(2018)), read(root, 2020, TILE.format(2020))
    assert (map_2020 != map_2018).sum() == 4
    assert np.array_equal(read(root, 2020, 'change_happened.tif') == 1, map_2020 != map_2018)
    assert np.array_equal(read(root, 2020, 'cumulative_change_happened.tif') == 1, map_2020 != base(root))
    assert np.array_equal(read(root, 2020, 'change_year.tif') == 2020, map_2020 != map_2018)

def test_a_rerun_of_an_early_year_never_starts_from_a_later_years_map(tmp_path):
    """2018 changes nothing, 2019 and 2020 change. Removing 2019's map and rerunning must start 2019 from the base map, not from 2020's
    map left by the first run."""
    root = str(tmp_path)
    budgets = {2018: no_change(), 2019: top_cell_gain(4.0), 2020: top_cell_gain(4.0)}
    run(root, budgets)
    os.remove(os.path.join(tile_dir(root, 2019), TILE.format(2019)))
    run(root, budgets)
    map_2019 = read(root, 2019, TILE.format(2019))
    assert (map_2019 != base(root)).sum() == 4
    assert np.array_equal(read(root, 2019, 'cumulative_change_happened.tif') == 1, map_2019 != base(root))

def test_a_map_without_its_lock_is_refused(tmp_path):
    """A later year cannot start from an earlier map whose lock is missing: the pixels that map changed would be free to change again."""
    root = str(tmp_path)
    budgets = {2018: top_cell_gain(4.0), 2019: top_cell_gain(4.0)}
    run(root, budgets)
    os.remove(os.path.join(tile_dir(root, 2018), 'cumulative_change_happened.tif'))
    os.remove(os.path.join(tile_dir(root, 2019), TILE.format(2019)))
    with pytest.raises(NameError, match='its lock, .*cumulative_change_happened.tif, is missing'):
        run(root, budgets)
