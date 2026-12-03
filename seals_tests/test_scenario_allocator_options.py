"""Allocator options set per row of a scenarios CSV reach that row's allocation children, and nothing leaks from another row.

Each test goes through the real path: the CSV is read by hb.initialize_scenarios, seals_initialize_project.initialize_project hydrates and
checks it, and the real seals_main.allocations iterator hands each scenario and year to a child task. The child records the options the
allocation consumers read from p. Only seals_utils.set_derived_attributes is replaced, because it needs correspondence files and sets nothing
these options touch. The grids are two tiny synthetic rasters, so no real map is read.
"""
import ast
import glob
import json
import os

import numpy as np
import pandas as pd
import pytest
import hazelbean as hb
from osgeo import gdal

from seals import seals_initialize_project, seals_main, seals_utils
from test_regional_demand_feasibility import write_raster

OPTIONS = ['allocation_method', 'net_change_from_to_rule', 'whole_pixel_rounding_experimental', 'regional_targets_must_be_met']
DEFAULTS = ('gridded', None, False, False)

def record_options(p):
    """Child of allocations: write the values this child's p carries, exactly as the allocation consumers find them on p.

    Values are written as repr strings, so the string 'False' and the bool False stay different."""
    if p.run_this:
        record = {'counterfactual': p.counterfactual_label, 'year': int(p.year), 'resolved': [repr(getattr(p, name, None)) for name in OPTIONS]}
        with open(os.path.join(p.cur_dir, 'options.json'), 'w') as f:
            json.dump(record, f)
    return p

def literal(text):
    """The value a repr string stands for, or the string itself when it is not a Python literal (a numpy bool, say)."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text

def scenario_row(counterfactual, scenario_type='bau', years='2020 2030', **options):
    row = {'scenario_label': 'ssp2_rcp45_luh2-message_' + counterfactual, 'scenario_type': scenario_type, 'exogenous_label': 'ssp2',
           'climate_label': 'rcp45', 'model_label': 'luh2-message', 'counterfactual_label': counterfactual, 'years': years,
           'base_years': '2017', 'key_base_year': 2017, 'calibration_parameters_source': 'coefficients.csv', 'regional_projections_input_path': ''}
    row.update(options)
    return row

def baseline_row(**options):
    return scenario_row('baseline', scenario_type='baseline', years='2017', **options)

def initialize(root, rows, monkeypatch, columns=None):
    """Write the CSV, then run hb.initialize_scenarios and the real seals initialize_project. columns limits the CSV to those columns."""
    os.makedirs(root, exist_ok=True)
    lulc_path, ha_coarse_path = os.path.join(root, 'in', 'lulc_2017.tif'), os.path.join(root, 'in', 'ha_coarse.tif')
    write_raster(lulc_path, np.ones((8, 8), dtype=np.int32), 0.25, 255, gdal.GDT_Int32)
    write_raster(ha_coarse_path, np.full((2, 2), 16.0), 1.0, -9999.0, gdal.GDT_Float64)
    df = pd.DataFrame(rows)
    if columns is not None:
        df = df[columns]
    csv_path = os.path.join(root, 'in', 'scenarios.csv')
    df.to_csv(csv_path, index=False)
    monkeypatch.setattr(seals_utils, 'set_derived_attributes', lambda p: None)
    p = hb.ProjectFlow(project_dir=os.path.join(root, 'project'))
    hb.initialize_scenarios(p, csv_path)
    seals_initialize_project.initialize_project(p)
    p.base_year_lulc_path, p.ha_per_cell_coarse_path = lulc_path, ha_coarse_path
    return p

def execute(p, parallel=False):
    """Run the real allocations iterator with record_options as its child, and return {(counterfactual, year): resolved options}."""
    allocations = p.add_iterator(seals_main.allocations, run_in_parallel=parallel, skip_existing=0)
    p.add_task(record_options, parent=allocations, skip_existing=0)
    p.num_workers = 2
    p.execute()
    records = {}
    for path in glob.glob(os.path.join(p.intermediate_dir, 'allocations', '**', 'options.json'), recursive=True):
        with open(path) as f:
            record = json.load(f)
        records[(record['counterfactual'], record['year'])] = tuple(literal(value) for value in record['resolved'])
    return records

NET = dict(allocation_method='net_change', net_change_from_to_rule='proportional', whole_pixel_rounding_experimental=1,
           regional_targets_must_be_met=True)
GRIDDED = dict(allocation_method='gridded', net_change_from_to_rule='', whole_pixel_rounding_experimental=0,
               regional_targets_must_be_met='False')
EXPECTED = {'bau': ('net_change', 'proportional', True, True), 'policy': ('gridded', None, False, False)}

@pytest.mark.parametrize('order', ['as_written', 'reversed'])
@pytest.mark.parametrize('parallel', [False, True])
def test_each_scenario_child_gets_its_own_rows_options(tmp_path, monkeypatch, order, parallel):
    """Two scenarios choose different allocators, rules and flags, and a baseline row with blanks comes last. In either row order, serial
    or parallel, each scenario's children get that scenario's options, and none gets the other's or the baseline's blanks."""
    rows = [scenario_row('bau', **NET), scenario_row('policy', **GRIDDED)]
    if order == 'reversed':
        rows = rows[::-1]
    rows.append(baseline_row(allocation_method='', net_change_from_to_rule='', whole_pixel_rounding_experimental='',
                             regional_targets_must_be_met=''))
    p = initialize(str(tmp_path), rows, monkeypatch)
    records = execute(p, parallel=parallel)
    assert sorted(records) == [('bau', 2020), ('bau', 2030), ('policy', 2020), ('policy', 2030)]
    for (counterfactual, year), resolved in records.items():
        assert resolved == EXPECTED[counterfactual], (counterfactual, year)

def test_initialization_keeps_the_first_rows_csv_selection(tmp_path, monkeypatch):
    """Row 0's options, hydrated by hb.initialize_scenarios, survive initialize_project instead of being reset to the defaults."""
    p = initialize(str(tmp_path), [scenario_row('bau', **NET), scenario_row('policy', **GRIDDED)], monkeypatch)
    assert (p.allocation_method, p.net_change_from_to_rule, p.whole_pixel_rounding_experimental, p.regional_targets_must_be_met) == \
        EXPECTED['bau']

def test_blank_cells_take_the_defaults(tmp_path, monkeypatch):
    blank = dict(allocation_method='', net_change_from_to_rule='', whole_pixel_rounding_experimental='', regional_targets_must_be_met='')
    p = initialize(str(tmp_path), [scenario_row('bau', **blank), scenario_row('policy', **NET)], monkeypatch)
    records = execute(p)
    assert records[('bau', 2020)] == DEFAULTS and records[('policy', 2030)] == EXPECTED['bau']

def test_a_csv_without_the_columns_keeps_the_legacy_defaults(tmp_path, monkeypatch):
    columns = list(scenario_row('bau'))
    p = initialize(str(tmp_path), [scenario_row('bau'), scenario_row('policy')], monkeypatch, columns=columns)
    assert set(execute(p).values()) == {DEFAULTS}

def test_without_columns_a_run_file_setting_reaches_every_child(tmp_path, monkeypatch):
    """Without a CSV column, what the run file sets on p after initialize_project applies to every row, as before."""
    columns = list(scenario_row('bau'))
    p = initialize(str(tmp_path), [scenario_row('bau'), scenario_row('policy')], monkeypatch, columns=columns)
    p.allocation_method, p.net_change_from_to_rule, p.regional_targets_must_be_met = 'net_change', 'proportional_repaired', True
    assert set(execute(p).values()) == {('net_change', 'proportional_repaired', False, True)}

@pytest.mark.parametrize('options, message', [
    (dict(allocation_method='net_change'), 'needs net_change_from_to_rule'),
    (dict(allocation_method='netchange'), 'allocation_method in scenarios row 2 .* must be one of gridded, net_change'),
    (dict(net_change_from_to_rule='proportionl'), 'net_change_from_to_rule in scenarios row 2'),
    (dict(whole_pixel_rounding_experimental='yes'), 'whole_pixel_rounding_experimental in scenarios row 2 .* must be True or False'),
    (dict(regional_targets_must_be_met=2), 'regional_targets_must_be_met in scenarios row 2'),
])
def test_invalid_options_stop_the_run_at_initialization(tmp_path, monkeypatch, options, message):
    """A bad value in any row, not only the first, stops initialize_project with the row, the column and the accepted values."""
    with pytest.raises(NameError, match=message):
        initialize(str(tmp_path), [scenario_row('policy', **GRIDDED), scenario_row('bau', **options)], monkeypatch)

@pytest.mark.parametrize('net_change_row', [1, 2])
def test_csv_net_change_without_a_rule_column_stops_at_initialization(tmp_path, monkeypatch, net_change_row):
    """The CSV selects net_change in its first or a later row but has no net_change_from_to_rule column. initialize_project stops, naming
    the CSV, the row and the missing column, rather than defaulting a donor rule or waiting for a run-file setting it never reaches."""
    rows = [scenario_row('policy', allocation_method='gridded'), scenario_row('bau', allocation_method='gridded')]
    rows[net_change_row - 1]['allocation_method'] = 'net_change'
    with pytest.raises(NameError, match='row ' + str(net_change_row) + r' .*scenarios\.csv needs a net_change_from_to_rule column'):
        initialize(str(tmp_path), rows, monkeypatch)

def test_with_method_and_rule_in_the_csv_omitted_flags_still_take_run_file_settings(tmp_path, monkeypatch):
    """Partial columns: the CSV gives the method and rule per row and no flag columns, so the run file can still set the flags after
    initialize_project, and they reach every child alongside each row's own method and rule."""
    rows = [scenario_row('bau', allocation_method='net_change', net_change_from_to_rule='proportional'),
            scenario_row('policy', allocation_method='gridded', net_change_from_to_rule='')]
    p = initialize(str(tmp_path), rows, monkeypatch)
    p.whole_pixel_rounding_experimental, p.regional_targets_must_be_met = 0, 'True'
    records = execute(p)
    assert records[('bau', 2020)] == records[('bau', 2030)] == ('net_change', 'proportional', False, True)
    assert records[('policy', 2020)] == records[('policy', 2030)] == ('gridded', None, False, True)

def test_an_error_in_the_first_row_names_the_csv(tmp_path, monkeypatch):
    with pytest.raises(NameError, match=r'allocation_method in scenarios row 1 \(ssp2_rcp45_luh2-message_bau\) of .*scenarios\.csv must be one of'):
        initialize(str(tmp_path), [scenario_row('bau', allocation_method='netchange'), scenario_row('policy')], monkeypatch)

@pytest.mark.parametrize('value, expected', [(True, True), (False, False), (1, True), (0, False), (1.0, True), (0.0, False),
                                             ('True', True), ('false', False), ('FALSE', False), ('1', True), ('0', False),
                                             (np.bool_(True), True), (None, False), (float('nan'), False), ('', False)])
def test_flags_parse_strictly(value, expected):
    """The string 'False' is False here. bool('False') is True, which is how a CSV string used to switch rounding on."""
    options = seals_utils.resolve_allocation_options({'allocation_method': 'net_change', 'net_change_from_to_rule': 'proportional',
                                                      'whole_pixel_rounding_experimental': value})
    assert options['whole_pixel_rounding_experimental'] is expected
