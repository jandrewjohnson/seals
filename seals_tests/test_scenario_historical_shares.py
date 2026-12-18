"""The historical-share options from a scenarios CSV to the allocated maps, with their aliases, history files and allocation provenance.

The chain is the real one: hb.initialize_scenarios, seals_initialize_project.initialize_project (which checks every row, its history file and
its correspondences), the real seals_main.allocations iterator, regional_demand_feasibility, allocation_zones with allocation, and
regional_transitions. Only set_derived_attributes is replaced, because it needs real base maps; the row check derives classes from the
fixture's own correspondence files with the code set_derived_attributes runs. All data are tiny synthetic rasters and CSVs under tmp_path.

The top-right coarse cell holds 12 grassland and 4 othernat pixels of 1 ha. Grassland and othernat each lose 2 ha and cropland and forest each
gain 2 ha, so the request fixes the totals and the from-to rule decides who gives to whom: history A sends grassland to cropland and othernat to
forest, history B the reverse.
"""
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest
import hazelbean as hb
from osgeo import gdal

from seals import seals_initialize_project, seals_main, seals_tasks, seals_utils
import test_donor_restrictions as donor
from test_allocation_task import no_change, BASE_YEAR, ZONE
from test_regional_demand_feasibility import ALL_LABELS, IDS, LABELS, NDV, build, write_raster

LABELS_4 = ('ssp2', 'rcp45', 'luh2-message')
YEAR = 2018
CELL = (0, 1)
HISTORY_A = {('grassland', 'cropland'): 900.0, ('othernat', 'forest'): 700.0, ('grassland', 'forest'): 10.0, ('forest', 'cropland'): 50.0}
HISTORY_B = {('grassland', 'forest'): 900.0, ('othernat', 'cropland'): 700.0, ('grassland', 'cropland'): 10.0, ('forest', 'cropland'): 50.0}

def swap_budgets():
    budgets = no_change()
    for label, hectares in (('grassland', -2.0), ('othernat', -2.0), ('cropland', 2.0), ('forest', 2.0)):
        budgets[label][CELL] = hectares
    return budgets

def refused_budgets():
    """Bottom-left cell: othernat loses 3 and cropland 1, forest gains 1 and grassland 3. Othernat may not become grassland there, so grassland
    can take at most cropland's 1: every class has land and receivers enough on its own, and only the pairs together cannot be met."""
    budgets = no_change()
    for label, hectares in (('othernat', -3.0), ('cropland', -1.0), ('forest', 1.0), ('grassland', 3.0)):
        budgets[label][1, 0] = hectares
    return budgets

def write_history(path, pairs, window=(2000, 2015), source='fixture_esa_2000_2015'):
    ids = dict(zip(LABELS, IDS))
    rows = [{'src_id': ids[a], 'dst_id': ids[b], 'src_label': a, 'dst_label': b, 'gross_ha': ha, 'window_start_year': window[0],
             'window_end_year': window[1], 'source_label': source} for (a, b), ha in pairs.items()]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')
    return path

def write_correspondences(directory):
    """seals7 at both resolutions: all seven classes fine, the five changing classes coarse."""
    os.makedirs(directory, exist_ok=True)
    lulc = pd.DataFrame({'src_id': range(1, 8), 'dst_id': range(1, 8), 'src_label': ALL_LABELS, 'dst_label': ALL_LABELS})
    coarse = pd.DataFrame({'src_id': range(1, 6), 'dst_id': IDS, 'src_label': ['luh_' + label for label in LABELS], 'dst_label': LABELS})
    paths = os.path.join(directory, 'lulc_correspondence.csv'), os.path.join(directory, 'coarse_correspondence.csv')
    lulc.to_csv(paths[0], index=False)
    coarse.to_csv(paths[1], index=False)
    return paths

def scenario_row(counterfactual, paths, **options):
    row = {'scenario_label': '_'.join(LABELS_4 + (counterfactual,)), 'scenario_type': 'baseline' if counterfactual == 'baseline' else 'bau',
           'exogenous_label': 'ssp2', 'climate_label': 'rcp45', 'model_label': 'luh2-message', 'counterfactual_label': counterfactual,
           'years': str(BASE_YEAR) if counterfactual == 'baseline' else str(YEAR), 'base_years': str(BASE_YEAR), 'key_base_year': BASE_YEAR,
           'baseline_reference_label': '' if counterfactual == 'baseline' else '_'.join(LABELS_4 + ('baseline',)),
           'calibration_parameters_source': paths['refusal_coefficients'] if counterfactual.startswith('refused') else paths['coefficients'],
           'base_year_lulc_path': paths['lulc'], 'regional_projections_input_path': '' if counterfactual == 'baseline' else paths['demand'],
           'lulc_correspondence_path': paths['lulc_correspondence'], 'coarse_correspondence_path': paths['coarse_correspondence'],
           'allocation_method': '', 'net_change_from_to_rule': '', 'historical_transitions_source': '', 'historical_proportional_smoothing': ''}
    row.update(options)
    return row

def prepare(root):
    """Inputs shared by every run under root, written once."""
    paths = build(os.path.join(root, 'in'), {}, years=[YEAR])
    lulc = hb.as_array(paths['lulc'])
    preference_path = os.path.join(root, 'in', 'preference.tif')
    write_raster(preference_path, donor.suitability(lulc), 0.25, -9999.0, gdal.GDT_Float64)
    df = pd.read_csv(paths['coefficients'])
    df.loc[df['spatial_regressor_name'] == 'suitability', 'data_location'] = preference_path
    df.to_csv(paths['coefficients'], index=False)
    # A layer of its own, since the presence-constraint rows are rebuilt by every run: othernat pixels may not become grassland.
    othernat_path = os.path.join(root, 'in', 'no_grassland_on_othernat.tif')
    write_raster(othernat_path, (lulc == 5).astype(np.float64), 0.25, -9999.0, gdal.GDT_Float64)
    forbid = dict(spatial_regressor_name='no_grassland_on_othernat', data_location=othernat_path, type='multiplicative', **{l: 1.0 for l in LABELS})
    forbid['grassland'] = 0.0
    paths['refusal_coefficients'] = os.path.join(root, 'in', 'refusal_coefficients.csv')
    pd.concat([df, pd.DataFrame([forbid])]).to_csv(paths['refusal_coefficients'], index=False)
    paths['ha_coarse'] = os.path.join(root, 'in', 'ha_coarse.tif')
    write_raster(paths['ha_coarse'], np.full((2, 2), 16.0), 1.0, -9999.0, gdal.GDT_Float64)
    paths['demand'] = os.path.join(root, 'in', 'regional_demand.csv')
    pd.DataFrame({'region_id': [1, 2]}).to_csv(paths['demand'], index=False)
    paths['lulc_correspondence'], paths['coarse_correspondence'] = write_correspondences(os.path.join(root, 'in', 'correspondences'))
    paths['history_a'] = write_history(os.path.join(root, 'in', 'histories', 'history_a.csv'), HISTORY_A)
    paths['history_b'] = write_history(os.path.join(root, 'in', 'histories', 'history_b.csv'), HISTORY_B, window=(2005, 2017), source='fixture_b')
    return paths

def write_budgets(paths, counterfactual, budgets, start_year=BASE_YEAR):
    directory = os.path.join(paths['regional_change_dir'], *LABELS_4, counterfactual, str(YEAR))
    for label, array in budgets.items():
        name = '%s_%d_%d_ha_diff_%s_%s_%s_%s.tif' % ((label, YEAR, start_year) + LABELS_4 + (counterfactual,))
        write_raster(os.path.join(directory, name), array.astype(np.float64), 1.0, -9999.0, gdal.GDT_Float64)

def initialize(root, paths, rows, monkeypatch, project='project'):
    csv_path = os.path.join(root, 'in', project + '_scenarios.csv')
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    monkeypatch.setattr(seals_utils, 'set_derived_attributes', lambda p: None)
    p = hb.ProjectFlow(project_dir=os.path.join(root, project))
    hb.initialize_scenarios(p, csv_path)
    seals_initialize_project.initialize_project(p)
    return p

def run(root, paths, scenarios, monkeypatch, project='project', reverse=False, baseline=None):
    """scenarios: {counterfactual: (budgets, options)}. Runs the real chain for one year and returns p. baseline: overrides for the baseline
    row. A projection row's own key_base_year option is the year its first interval starts from."""
    for counterfactual, (budgets, options) in scenarios.items():
        write_budgets(paths, counterfactual, budgets, int(options.get('key_base_year', BASE_YEAR)))
    names = list(scenarios)[::-1] if reverse else list(scenarios)
    rows = [scenario_row(c, paths, **scenarios[c][1]) for c in names] + [scenario_row('baseline', paths, **(baseline or {}))]
    p = initialize(root, paths, rows, monkeypatch, project)
    p.gaussian_sigmas_to_test = []
    p.output_writing_level = 1
    p.lulc_ndv = NDV
    start_years = {int(options.get('key_base_year', BASE_YEAR)) for _, options in scenarios.values()} | {BASE_YEAR}
    p.lulc_simplified_paths = p.aoi_lulc_simplified_paths = {year: paths['lulc'] for year in start_years}
    p.aoi_ha_per_cell_fine_path, p.aoi_ha_per_cell_coarse_path = paths['ha'], paths['ha_coarse']
    p.ha_per_cell_coarse_path = paths['ha_coarse']
    p.fine_processed_inputs_dir = paths['fine_processed_inputs_dir']
    p.regional_change_dir = paths['regional_change_dir']
    p.changing_class_indices, p.changing_class_labels, p.all_class_labels = IDS, LABELS, ALL_LABELS
    p.all_class_indices = list(range(1, len(ALL_LABELS) + 1))
    p.lulc_src_label, p.lulc_simplification_label = 'esa', 'seals7'
    p.aoi, p.bb = 'fixture', [0.0, 0.0, 2.0, 2.0]
    p.processing_resolution, p.coarse_resolution, p.fine_resolution = 2.0, 1.0, 0.25
    allocations = p.add_iterator(seals_main.allocations, skip_existing=0)
    check = p.add_iterator(seals_main.regional_demand_feasibility, parent=allocations, creates_dir=False, skip_existing=0)
    zones = p.add_iterator(seals_main.allocation_zones, parent=check, skip_existing=0)
    p.add_task(seals_main.allocation, parent=zones, skip_existing=0)
    p.add_task(seals_main.regional_transitions, parent=check, skip_existing=0)
    p.execute()
    return p

def year_dir(root, counterfactual, project='project'):
    return os.path.join(root, project, 'intermediate', 'allocations', *LABELS_4, counterfactual, str(YEAR))

def tile_path(root, counterfactual, name=None, project='project'):
    name = name or 'lulc_esa_seals7_%s_%s_%s_%s_%d.tif' % (LABELS_4 + (counterfactual, YEAR))
    return os.path.join(year_dir(root, counterfactual, project), 'allocation_zones', ZONE, 'allocation', name)

def tile(root, counterfactual, project='project'):
    return hb.as_array(tile_path(root, counterfactual, project=project))

def provenance(root, counterfactual, project='project'):
    with open(os.path.join(year_dir(root, counterfactual, project), seals_utils.ALLOCATION_PROVENANCE_FILE_NAME), encoding='utf-8') as f:
        return json.load(f)['settings']

def moved(root, counterfactual, project='project'):
    """{(from label, to label): pixels} in the top-right coarse cell."""
    start = hb.as_array(os.path.join(root, 'in', 'lulc_2017.tif'))[0:4, 4:8]
    after = tile(root, counterfactual, project)[0:4, 4:8]
    names = dict(zip(range(1, 8), ALL_LABELS))
    pairs = {}
    for a, b in zip(start[start != after], after[start != after]):
        pairs[(names[int(a)], names[int(b)])] = pairs.get((names[int(a)], names[int(b)]), 0) + 1
    return pairs

def history_options(path, **extra):
    return dict(allocation_method='net_change', net_change_from_to_rule='historical_joint_rounding', historical_transitions_source=path, **extra)

SCENARIOS = {
    'gridded': (lambda paths: (swap_budgets(), dict(allocation_method='gridded'))),
    'group': (lambda paths: (swap_budgets(), dict(allocation_method='net_change', net_change_from_to_rule='proportional_capacity'))),
    'controlled': (lambda paths: (swap_budgets(), dict(allocation_method='net_change', net_change_from_to_rule='proportional_joint_rounding'))),
    'hista': (lambda paths: (swap_budgets(), history_options(paths['history_a']))),
    'histb': (lambda paths: (swap_budgets(), history_options(paths['history_b'], historical_proportional_smoothing='0.05'))),
    'refused': (lambda paths: (refused_budgets(), dict(allocation_method='net_change', net_change_from_to_rule='proportional_joint_rounding'))),
}

def all_scenarios(paths):
    return {name: make(paths) for name, make in SCENARIOS.items()}

@pytest.mark.parametrize('reverse', [False, True])
def test_every_rule_reaches_its_own_maps_through_the_real_chain(tmp_path, monkeypatch, reverse):
    """Each row allocates with its own method, rule and history, whatever the row order. The histories decide the from-to split where the
    request alone does not, the provenance records each row's canonical settings, and a refused cell shows in the task's report."""
    root = str(tmp_path)
    paths = prepare(root)
    run(root, paths, all_scenarios(paths), monkeypatch, reverse=reverse)
    assert moved(root, 'hista') == {('grassland', 'cropland'): 2, ('othernat', 'forest'): 2}
    assert moved(root, 'histb') == {('grassland', 'forest'): 2, ('othernat', 'cropland'): 2}
    assert moved(root, 'controlled') == {('grassland', 'cropland'): 1, ('grassland', 'forest'): 1, ('othernat', 'cropland'): 1, ('othernat', 'forest'): 1}
    for name in ('group', 'controlled', 'hista', 'histb'):
        report = pd.read_csv(tile_path(root, name, 'net_change_allocation_report.csv'), encoding='utf-8-sig')
        assert report['met'].all(), name
    assert not hb.path_exists(tile_path(root, 'gridded', 'net_change_allocation_report.csv'))
    assert provenance(root, 'gridded') == {'allocation_method': 'gridded'}
    assert provenance(root, 'controlled') == {'allocation_method': 'net_change', 'net_change_from_to_rule': 'proportional_joint_rounding',
                                             'whole_pixel_rounding_experimental': False}
    sha_a = seals_utils.read_historical_transitions(paths['history_a'], IDS, LABELS, BASE_YEAR)[1]['sha256']
    assert provenance(root, 'hista') == {'allocation_method': 'net_change', 'net_change_from_to_rule': 'historical_joint_rounding',
                                        'whole_pixel_rounding_experimental': False, 'historical_proportional_smoothing': 0.05,
                                        'historical_transitions_sha256': sha_a, 'window_start_year': 2000, 'window_end_year': 2015,
                                        'source_label': 'fixture_esa_2000_2015'}
    assert provenance(root, 'histb')['window_end_year'] == 2017 and provenance(root, 'histb')['source_label'] == 'fixture_b'
    report = pd.read_csv(tile_path(root, 'refused', 'net_change_allocation_report.csv'), encoding='utf-8-sig')
    report = report.set_index(['coarse_row', 'coarse_col', 'class_label'])
    for label in ('othernat', 'cropland', 'forest', 'grassland'):
        assert not report.loc[(1, 0, label), 'met'] and report.loc[(1, 0, label), 'reason'].startswith('refused: '), label
    assert np.array_equal(tile(root, 'refused'), hb.as_array(paths['lulc']))

def test_smoothing_of_one_gives_the_controlled_proportional_map(tmp_path, monkeypatch):
    """historical_proportional_smoothing is the weight of the proportional shares: 1 gives proportional_joint_rounding exactly."""
    root = str(tmp_path)
    paths = prepare(root)
    run(root, paths, {'controlled': SCENARIOS['controlled'](paths),
                      'hist1': (swap_budgets(), history_options(paths['history_a'], historical_proportional_smoothing=1))}, monkeypatch)
    assert np.array_equal(tile(root, 'hist1'), tile(root, 'controlled'))

def test_aliases_give_the_same_maps_and_provenance_as_canonical_names(tmp_path, monkeypatch):
    root = str(tmp_path)
    paths = prepare(root)
    canonical = {'group': (swap_budgets(), dict(allocation_method='net_change', net_change_from_to_rule='proportional_capacity')),
                 'prop': (swap_budgets(), dict(allocation_method='net_change', net_change_from_to_rule='proportional')),
                 'hist': (swap_budgets(), history_options(paths['history_a']))}
    aliased = {'group': (swap_budgets(), dict(allocation_method='donor_to_recipient', net_change_from_to_rule='proportional_group_adjusted')),
               'prop': (swap_budgets(), dict(allocation_method='donor_to_recipient', net_change_from_to_rule='proportional_unadjusted')),
               'hist': (swap_budgets(), dict(history_options(paths['history_a']), net_change_from_to_rule='historical_repaired'))}
    run(root, paths, canonical, monkeypatch, project='canonical')
    run(root, paths, aliased, monkeypatch, project='aliased')
    for name in canonical:
        assert np.array_equal(tile(root, name, 'canonical'), tile(root, name, 'aliased')), name
        assert provenance(root, name, 'canonical') == provenance(root, name, 'aliased'), name

def test_a_rerun_with_only_an_alias_changed_reuses_the_maps(tmp_path, monkeypatch):
    root = str(tmp_path)
    paths = prepare(root)
    run(root, paths, {'group': (swap_budgets(), dict(allocation_method='net_change', net_change_from_to_rule='proportional_capacity'))}, monkeypatch)
    before = os.path.getmtime(tile_path(root, 'group'))
    run(root, paths, {'group': (swap_budgets(), dict(allocation_method='donor_to_recipient', net_change_from_to_rule='proportional_group_adjusted'))},
        monkeypatch)
    assert os.path.getmtime(tile_path(root, 'group')) == before

def test_maps_recorded_under_an_older_rule_name_are_reused(tmp_path, monkeypatch):
    """A provenance file written before the rules were renamed records proportional_repaired. It is the same rule, so the maps are kept."""
    root = str(tmp_path)
    paths = prepare(root)
    run(root, paths, {'group': (swap_budgets(), dict(allocation_method='net_change', net_change_from_to_rule='proportional_capacity'))}, monkeypatch)
    record_path = os.path.join(year_dir(root, 'group'), seals_utils.ALLOCATION_PROVENANCE_FILE_NAME)
    with open(record_path, encoding='utf-8') as f:
        record = json.load(f)
    record['settings']['net_change_from_to_rule'] = 'proportional_repaired'
    with open(record_path, 'w', encoding='utf-8') as f:
        json.dump(record, f)
    before = os.path.getmtime(tile_path(root, 'group'))
    run(root, paths, {'group': (swap_budgets(), dict(allocation_method='net_change', net_change_from_to_rule='proportional_capacity'))}, monkeypatch)
    assert os.path.getmtime(tile_path(root, 'group')) == before

@pytest.mark.parametrize('change', ['rule', 'history_content', 'smoothing', 'method'])
def test_a_rerun_with_other_settings_refuses_the_existing_maps(tmp_path, monkeypatch, change):
    root = str(tmp_path)
    paths = prepare(root)
    run(root, paths, {'hist': (swap_budgets(), history_options(paths['history_a']))}, monkeypatch)
    options = history_options(paths['history_a'])
    if change == 'rule':
        options = dict(allocation_method='net_change', net_change_from_to_rule='proportional_joint_rounding')
    elif change == 'history_content':
        write_history(paths['history_a'], {**HISTORY_A, ('forest', 'cropland'): 51.0})
    elif change == 'smoothing':
        options['historical_proportional_smoothing'] = 0.5
    else:
        options = dict(allocation_method='gridded')
    with pytest.raises(NameError, match='not reused'):
        run(root, paths, {'hist': (swap_budgets(), options)}, monkeypatch)

def test_maps_without_provenance_are_reused_only_for_the_default_allocator(tmp_path, monkeypatch):
    """Maps made before provenance was recorded: the default allocator reuses them as SEALS always did, any other setting refuses them."""
    root = str(tmp_path)
    paths = prepare(root)
    run(root, paths, {'cf': (swap_budgets(), dict(allocation_method='gridded'))}, monkeypatch)
    os.remove(os.path.join(year_dir(root, 'cf'), seals_utils.ALLOCATION_PROVENANCE_FILE_NAME))
    before = os.path.getmtime(tile_path(root, 'cf'))
    run(root, paths, {'cf': (swap_budgets(), dict(allocation_method=''))}, monkeypatch)
    assert os.path.getmtime(tile_path(root, 'cf')) == before
    assert not hb.path_exists(os.path.join(year_dir(root, 'cf'), seals_utils.ALLOCATION_PROVENANCE_FILE_NAME))
    with pytest.raises(NameError, match='have no allocation_provenance.json'):
        run(root, paths, {'cf': (swap_budgets(), dict(allocation_method='net_change', net_change_from_to_rule='proportional'))}, monkeypatch)

def test_a_stitched_map_with_other_settings_is_refused_before_it_is_reused(tmp_path, monkeypatch):
    root = str(tmp_path)
    paths = prepare(root)
    run(root, paths, {'cf': (swap_budgets(), dict(allocation_method='gridded'))}, monkeypatch)
    rows = [scenario_row('cf', paths, allocation_method='net_change', net_change_from_to_rule='proportional'), scenario_row('baseline', paths)]
    q = initialize(root, paths, rows, monkeypatch, project='project')
    q.allocations_dir = os.path.join(root, 'project', 'intermediate', 'allocations')
    q.changing_class_indices, q.changing_class_labels = IDS, LABELS
    q.lulc_src_label, q.lulc_simplification_label = 'esa', 'seals7'
    q.cur_dir = os.path.join(root, 'project', 'intermediate', 'stitched_lulc_simplified_scenarios')
    os.makedirs(q.cur_dir, exist_ok=True)
    stitched = os.path.join(q.cur_dir, 'lulc_esa_seals7_%s_%s_%s_cf_%d.tif' % (LABELS_4 + (YEAR,)))
    write_raster(stitched, np.ones((8, 8), np.int32), 0.25, 255, gdal.GDT_Int32)
    q.run_this = 1
    with pytest.raises(NameError, match='not reused'):
        seals_main.stitched_lulc_simplified_scenarios(q)
    q.cur_dir = os.path.join(root, 'project', 'intermediate')
    os.makedirs(os.path.join(q.cur_dir, 'stitched_lulc_simplified_scenarios'), exist_ok=True)
    assert not hasattr(q, 'seals_years')          # a CSV without seals_years: the task uses years
    with pytest.raises(NameError, match='not reused'):
        seals_tasks.seals(q)
    q.seals_years = [YEAR]
    with pytest.raises(NameError, match='not reused'):
        seals_tasks.seals(q)

def test_two_rows_writing_one_directory_with_different_settings_are_refused(tmp_path, monkeypatch):
    root = str(tmp_path)
    paths = prepare(root)
    rows = [scenario_row('cf', paths, allocation_method='net_change', net_change_from_to_rule='proportional'),
            dict(scenario_row('cf', paths, allocation_method='net_change', net_change_from_to_rule='proportional_joint_rounding'), years='2030'),
            scenario_row('baseline', paths)]
    with pytest.raises(NameError, match='write the same scenario directory'):
        initialize(root, paths, rows, monkeypatch)

def test_two_rows_writing_one_directory_with_aliases_of_one_setting_are_accepted(tmp_path, monkeypatch):
    root = str(tmp_path)
    paths = prepare(root)
    rows = [scenario_row('cf', paths, allocation_method='net_change', net_change_from_to_rule='proportional'),
            dict(scenario_row('cf', paths, allocation_method='donor_to_recipient', net_change_from_to_rule='proportional_unadjusted'), years='2030'),
            scenario_row('baseline', paths)]
    initialize(root, paths, rows, monkeypatch)

@pytest.mark.parametrize('options, message', [
    (dict(allocation_method='net_change', net_change_from_to_rule='historical_joint_rounding'), 'needs historical_transitions_source'),
    (dict(allocation_method='net_change', net_change_from_to_rule='proportional_joint_rounding', historical_transitions_source='HISTORY'), 'used only by'),
    (dict(allocation_method='gridded', historical_transitions_source='HISTORY'), 'used only by'),
    (dict(allocation_method='net_change', net_change_from_to_rule='proportional', historical_proportional_smoothing='0.5'), 'used only by'),
    (dict(allocation_method='net_change', net_change_from_to_rule='historical_joint_rounding', historical_transitions_source='HISTORY',
          historical_proportional_smoothing='1.5'), r'must be in \[0, 1\]'),
    (dict(allocation_method='net_change', net_change_from_to_rule='historical_joint_rounding', historical_transitions_source='HISTORY',
          historical_proportional_smoothing='lots'), 'must be a number'),
    (dict(allocation_method='net_change', net_change_from_to_rule='historical_joint_rounding', historical_transitions_source='histories/missing.csv'),
     'does not download'),
    (dict(allocation_method='net_change', net_change_from_to_rule='historical_group'), 'must be one of'),
    (dict(allocation_method='gain_only'), 'must be one of'),
])
def test_invalid_combinations_stop_initialize_project(tmp_path, monkeypatch, options, message):
    root = str(tmp_path)
    paths = prepare(root)
    options = {k: (paths['history_a'] if v == 'HISTORY' else v) for k, v in options.items()}
    rows = [scenario_row('cf', paths, **options), scenario_row('baseline', paths)]
    with pytest.raises(NameError, match=message):
        initialize(root, paths, rows, monkeypatch)

def test_a_relative_history_path_is_found_in_the_project_input_without_download(tmp_path, monkeypatch):
    root = str(tmp_path)
    paths = prepare(root)
    project_input = os.path.join(root, 'project', 'input', 'histories')
    write_history(os.path.join(project_input, 'h.csv'), HISTORY_A)
    rows = [scenario_row('cf', paths, **history_options('histories/h.csv')), scenario_row('baseline', paths)]
    p = initialize(root, paths, rows, monkeypatch)
    assert seals_utils.local_input_path(p, 'histories/h.csv') == os.path.normpath(os.path.join(project_input, 'h.csv'))

def test_a_missing_history_source_in_row_0_is_never_given_to_get_path(tmp_path, monkeypatch):
    """hb.initialize_scenarios hydrates row 0 and resolves only *_path columns with p.get_path. historical_transitions_source is not one, so a
    missing history file in the first row is refused by the local check and never looked for anywhere else."""
    root = str(tmp_path)
    paths = prepare(root)
    asked = []
    real_get_path = hb.ProjectFlow.get_path
    def recording_get_path(self, relative_path, *args, **kwargs):
        asked.append(str(relative_path))
        return real_get_path(self, relative_path, *args, **kwargs)
    monkeypatch.setattr(hb.ProjectFlow, 'get_path', recording_get_path)
    rows = [scenario_row('cf', paths, **history_options('histories/missing.csv')), scenario_row('baseline', paths)]
    with pytest.raises(NameError, match=r'scenarios row 1 .*does not download'):
        initialize(root, paths, rows, monkeypatch)
    assert not any('missing.csv' in path for path in asked)

def test_the_unreleased_historical_transitions_path_column_is_refused_with_its_new_name(tmp_path, monkeypatch):
    root = str(tmp_path)
    paths = prepare(root)
    options = history_options(paths['history_a'])
    options['historical_transitions_path'] = options.pop('historical_transitions_source')
    rows = [scenario_row('cf', paths, **options), scenario_row('baseline', paths)]
    for row in rows:
        row.pop('historical_transitions_source', None)
    rows[1]['historical_transitions_path'] = ''
    with pytest.raises(NameError, match='historical_transitions_source'):
        initialize(root, paths, rows, monkeypatch)

@pytest.mark.parametrize('edit, message', [
    (lambda df: df.assign(src_id=df['src_id'].replace(3, 6)), 'not one of this run'),
    (lambda df: df.assign(src_label=df['src_label'].replace('grassland', 'pasture')), 'does not match class'),
    (lambda df: pd.concat([df, df.iloc[[0]]]), 'more than once'),
    (lambda df: pd.concat([df, df.iloc[[0]].assign(dst_id=df['src_id'].iloc[0], dst_label=df['src_label'].iloc[0])]), 'staying the same class'),
    (lambda df: df.assign(gross_ha=-df['gross_ha']), 'finite number >= 0'),
    (lambda df: df.assign(gross_ha=np.nan), 'finite number >= 0'),
    (lambda df: df.assign(window_end_year=2018), 'start < end <= 2017'),
    (lambda df: df.assign(window_start_year=2015), 'start < end <= 2017'),
    (lambda df: df.assign(window_end_year=[2015, 2016, 2015, 2015]), 'same on every row'),
    (lambda df: df.assign(source_label=''), 'one nonempty label'),
    (lambda df: df.assign(note='x'), 'exactly the columns'),
    (lambda df: df.assign(src_id=2.5), 'whole numbers'),
])
def test_a_bad_history_file_stops_initialize_project(tmp_path, monkeypatch, edit, message):
    root = str(tmp_path)
    paths = prepare(root)
    df = pd.read_csv(paths['history_a'], encoding='utf-8-sig')
    edit(df).to_csv(paths['history_a'], index=False, encoding='utf-8-sig')
    rows = [scenario_row('cf', paths, **history_options(paths['history_a'])), scenario_row('baseline', paths)]
    with pytest.raises(NameError, match=message):
        initialize(root, paths, rows, monkeypatch)

def test_the_window_is_checked_against_the_baseline_row_not_the_projection_row(tmp_path, monkeypatch):
    """A projection row's own key_base_year may differ from its baseline row's. The baseline row's observed year is the bound."""
    root = str(tmp_path)
    paths = prepare(root)
    write_history(paths['history_a'], HISTORY_A, window=(2000, 2017))
    rows = [dict(scenario_row('cf', paths, **history_options(paths['history_a'])), key_base_year=2020),
            dict(scenario_row('baseline', paths), key_base_year=2015)]
    with pytest.raises(NameError, match='start < end <= 2015'):
        initialize(root, paths, rows, monkeypatch)

def test_rows_with_another_class_scheme_are_refused_before_anything_runs(tmp_path, monkeypatch):
    """Every task runs with row 1's changing classes, so a row whose correspondences give other classes stops initialize_project, whatever its
    allocator. Nothing is allocated."""
    root = str(tmp_path)
    paths = prepare(root)
    four = os.path.join(root, 'in', 'correspondences', 'coarse_four.csv')
    pd.read_csv(paths['coarse_correspondence']).iloc[:4].to_csv(four, index=False)       # othernat no longer changes
    scenarios = {'cf': (swap_budgets(), dict(allocation_method='gridded')),
                 'cf4': (swap_budgets(), dict(allocation_method='gridded', coarse_correspondence_path=four))}
    with pytest.raises(NameError, match=r'row 2 .*share one class scheme'):
        run(root, paths, scenarios, monkeypatch)
    assert not os.path.isdir(os.path.join(root, 'project', 'intermediate', 'allocations'))

def test_rows_with_other_files_giving_the_same_classes_run(tmp_path, monkeypatch):
    root = str(tmp_path)
    paths = prepare(root)
    copy = os.path.join(root, 'in', 'correspondences', 'coarse_copy.csv')
    pd.read_csv(paths['coarse_correspondence']).to_csv(copy, index=False)
    run(root, paths, {'cf': (swap_budgets(), history_options(paths['history_a'])),
                      'cfcopy': (swap_budgets(), history_options(paths['history_a'], coarse_correspondence_path=copy))}, monkeypatch)
    assert np.array_equal(tile(root, 'cf'), tile(root, 'cfcopy'))

def test_allocation_checks_the_history_against_the_referenced_baseline_year(tmp_path, monkeypatch):
    """The projection row starts from 2015 and its baseline row is observed in 2017. A window ending in 2017 is valid for that baseline, and
    allocation reads it against 2017, the year initialize_project checked, not the row's own key_base_year."""
    root = str(tmp_path)
    paths = prepare(root)
    write_history(paths['history_b'], HISTORY_B, window=(2005, 2017), source='fixture_b')
    # The fixture's 2017 predictor layers stand for the 2015 ones the projection row starts from.
    for directory, _, file_names in list(os.walk(paths['fine_processed_inputs_dir'])):
        for file_name in file_names:
            source = os.path.join(directory, file_name)
            target = source.replace(str(BASE_YEAR), '2015')
            if target != source and not os.path.exists(target):
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copyfile(source, target)
    run(root, paths, {'cf': (swap_budgets(), history_options(paths['history_b'], key_base_year=2015))}, monkeypatch)
    assert provenance(root, 'cf')['window_end_year'] == 2017
    assert moved(root, 'cf') == {('grassland', 'forest'): 2, ('othernat', 'cropland'): 2}

def test_the_row_check_derives_the_classes_set_derived_attributes_would(tmp_path):
    paths = prepare(str(tmp_path))
    import types
    p = types.SimpleNamespace(lulc_correspondence_path=paths['lulc_correspondence'], coarse_correspondence_path=paths['coarse_correspondence'])
    ids, labels = seals_utils.row_changing_classes(p, pd.Series(dtype=object))
    assert (ids, labels) == (IDS, LABELS)

def test_a_missing_donor_in_the_history_is_allowed_and_listed(tmp_path):
    paths = prepare(str(tmp_path))
    matrix, info = seals_utils.read_historical_transitions(paths['history_a'], IDS, LABELS, BASE_YEAR)
    assert info['classes_without_history'] == [1, 2]          # urban and cropland give nothing in history A
    assert matrix[LABELS.index('grassland'), LABELS.index('cropland')] == 900.0 and np.trace(matrix) == 0

@pytest.mark.parametrize('values, expected', [
    ({}, dict(allocation_method='gridded', net_change_from_to_rule=None, historical_transitions_source=None, historical_proportional_smoothing=None)),
    ({'allocation_method': 'donor_to_recipient', 'net_change_from_to_rule': 'proportional_group_adjusted'},
     dict(allocation_method='net_change', net_change_from_to_rule='proportional_capacity')),
    ({'allocation_method': 'net_change', 'net_change_from_to_rule': 'controlled_proportional_repaired'},
     dict(net_change_from_to_rule='proportional_joint_rounding')),
    ({'allocation_method': 'net_change', 'net_change_from_to_rule': 'historical_repaired', 'historical_transitions_source': 'h.csv'},
     dict(net_change_from_to_rule='historical_joint_rounding', historical_proportional_smoothing=0.05)),
    ({'allocation_method': 'net_change', 'net_change_from_to_rule': 'historical_joint_rounding', 'historical_transitions_source': 'h.csv',
      'historical_proportional_smoothing': '0'}, dict(historical_proportional_smoothing=0.0)),
])
def test_options_resolve_to_canonical_values(values, expected):
    options = seals_utils.resolve_allocation_options(values)
    for name, value in expected.items():
        assert options[name] == value, name

def test_a_boolean_smoothing_weight_is_refused():
    with pytest.raises(NameError, match='must be a number'):
        seals_utils.resolve_allocation_options({'allocation_method': 'net_change', 'net_change_from_to_rule': 'historical_joint_rounding',
                                                'historical_transitions_source': 'h.csv', 'historical_proportional_smoothing': True})

def test_provenance_ignores_settings_that_do_not_change_maps():
    base = seals_utils.resolve_allocation_options({'allocation_method': 'gridded', 'net_change_from_to_rule': 'proportional'})
    strict = seals_utils.resolve_allocation_options({'allocation_method': 'gridded', 'regional_targets_must_be_met': True,
                                                     'whole_pixel_rounding_experimental': True})
    assert seals_utils.allocation_provenance(base) == seals_utils.allocation_provenance(strict) == {'allocation_method': 'gridded'}
