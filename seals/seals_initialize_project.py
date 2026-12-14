# initialize_project defines the run() command for the whole project, which takes the project object as its only function.

import os
import sys

import hazelbean as hb
import os, sys
import hazelbean as hb
from hazelbean import cloud_utils
import pandas as pd

from seals import seals_main
from seals import seals_utils
from seals import seals_generate_base_data
from seals import seals_process_coarse_timeseries
from seals import seals_visualization_tasks
from seals import config
from seals import seals_tasks


def initialize_scenarios(p, input_path):
    """Load the scenarios CSV with hb.initialize_scenarios, after checking that every history file it names is on local disk.

    hb.initialize_scenarios hydrates row 0 with p.get_path, which may download a file it cannot find locally. SEALS never downloads a
    history file, so this reads the CSV first and refuses any historical_transitions_path that is not a local file, in whatever row.
    initialize_project refuses a CSV that names a history file and was not loaded through here. Use it in place of hb.initialize_scenarios
    in any SEALS run file.

    Args:
        p: ProjectFlow object.
        input_path: filename (resolved via input/ then base_data) or full path to the scenarios CSV.

    Returns:
        The loaded DataFrame (also stored as p.scenarios_df).
    """
    csv_path = input_path if os.path.exists(str(input_path)) else p.get_path(input_path)
    seals_utils.check_history_paths_are_local(p, pd.read_csv(csv_path), csv_path)
    hb.initialize_scenarios(p, csv_path)
    p.history_paths_checked_for = p.scenario_definitions_path
    return p.scenarios_df

def initialize_project(p):
    """Seals' model initializer for the new run-file anatomy: call after hb.initialize_parameters / hb.initialize_scenarios.

    Bundles seals' model-specific setup so run files declare the seals stage with this one call
    (mirrors gtappy_initialize_project.initialize_project). See the EE Spec ProjectFlow conventions.
    """
    # Ordering rule (EE Spec, ProjectFlow conventions): definitions loads come first.
    # set_derived_attributes below reads scenario row-0 hydrated attributes, so a seals
    # project must have its scenarios file initialized before this call.
    if not hasattr(p, 'scenarios_df'):
        raise RuntimeError('seals initialize_project(p) was called before the scenarios file was initialized: p.scenarios_df does not exist. Call seals_initialize_project.initialize_scenarios(p, p.scenario_definitions_filename) BEFORE any model initialize_project call (EE Spec ordering rule).')

    set_advanced_options(p)
    # Every row's allocator options are checked now, so a bad value or a net_change row without a from-to rule stops the run before it starts.
    seals_utils.check_scenario_allocation_options(p)
    seals_utils.set_allocation_options(p)  # row 0's values, now known to be valid, resolved onto p

    # Derived attributes (resolutions, correspondence dicts, class indices) from the hydrated scenario row.
    seals_utils.set_derived_attributes(p)

    # The calibration window is the baseline row's base years: fit from the first to the key base year.
    p.training_start_year = p.base_years[0]
    p.training_end_year = p.key_base_year
    p.scenario_years = [p.training_start_year]  # Legacy name: calibration builds its ha_difference filenames from the first entry.

    # Which allocator scores calibration candidates: blank or absent = 'change_matrix' (the default); 'projection' fits with the
    # projection allocator on observed net requests. Resolved once here from the scenarios CSV column calibration_allocation_method
    # (one non-blank value per project root) and kept on p.calibration_allocation_method_resolved, so per-row re-hydration in
    # later scenario loops cannot switch it.
    seals_utils.resolve_calibration_allocation_method(p)

    # calibration_parameters_override_dict can be used in specific scenarios to e.g. not allow expansion
    # of cropland into forest by overwriting the default calibration. Consumed by seals_main, so seals
    # owns its definition (custody moved here from gtappy's initializers). Set project-specific
    # overrides in the run file AFTER this call.
    p.calibration_parameters_override_dict = {}

    p.L = hb.get_logger(p.project_name)
    hb.log('Created ProjectFlow object at ' + p.project_dir + '\n    from script ' + p.calling_script + '\n    with base_data set at ' + p.base_data_dir)


def set_advanced_options(p):

    p.build_overviews_and_stats = 0  # For later fast-viewing, this can be enabled to write ovr files and geotiff stats files. NYI anywhere.
    p.force_to_global_bb = 0
    p.plotting_level = 0

    p.cython_reporting_level = 0
    p.calibration_cython_reporting_level = 0
    p.output_writing_level = 0  # >=2 writes chunk-baseline lulc
    p.write_projected_coarse_change_chunks = 0  # in the SEALS allocation, for troubleshooting, it can be useful to see what was the coarse allocation input.
    p.write_calibration_generation_arrays = 0  # in the SEALS allocation, for troubleshooting, it can be useful to see what was the coarse allocation input.

    p.years_to_convolve_override = None # Because convolving a lulc map is so computationally expensive, you may set this option to manually set which year of convolutions to use. If this is None (the default), it will convolve the base year.

    p.num_workers = None  # None sets it to max available. Otherwise, set to an integer.

    # Determine if overviews should be written.
    p.write_global_lulc_overviews_and_tifs = True

    # Specifies which sigmas should be used in a gaussian blur of the class-presence tifs in order to regress on adjacency.
    # Note this will have a huge impact on performance as full-extent gaussian blurs for each class will be generated for
    # each sigma.
    # TODOO Figure out how this relates to the coefficients csv. I could probably derive these values from that csv.
    p.gaussian_sigmas_to_test = [1, 5]

    # There are still multiple ways to do the allocation. Unless we input a fully-defined
    # change matrix, there will always be ambiguities. One way of lessening them is to
    # switch from the default allocation method (just do positive allocation requests)
    # to one that also increases the total goal when some other class
    # goes on it. Allowing it leads to a greater amount of the requested allocation
    # happening, but it can lead to funnylooking total-flip cells.
    p.allow_contracting = 0
    # The allocator options, defaults in seals_utils.ALLOCATION_OPTION_DEFAULTS. Each may be a scenarios CSV column, set per row:
    # - allocation_method: 'gridded' (default) places positive coarse change only, with seals_allocation_gridded_input. 'net_change' places
    #   gains and losses together with seals_utils.allocate_net_change and needs net_change_from_to_rule, which has no default: the split of
    #   losses among gains is a choice ('proportional' or 'proportional_repaired').
    # - whole_pixel_rounding_experimental: experimental, off by default and not signed off. With net_change, adjacent_coarse_budgets rounds
    #   the routed budgets to whole pixels per region (two integer programs per region). It uses each cell's mean pixel, so it does not
    #   conserve realized hectares where the pixels a class changes differ in area from that mean.
    # - regional_targets_must_be_met: when True, regional_transitions stops the run where a region misses a GTAP target by more than one
    #   pixel. It always reports it.
    # A CSV column is authoritative for every row, and a blank cell takes the default. Without a column, every row takes the value set here,
    # or what the run file sets on p after initialize_project. One exception: a CSV row that selects net_change must give its from-to rule
    # in a net_change_from_to_rule column, because initialize_project checks it before a run file can set one. Flags accept True/False or
    # 1/0. The row-0 values the CSV hydrated are kept, and initialize_project checks every row, row 0 included, against the CSV.
    columns = p.scenarios_df.columns if hasattr(p, 'scenarios_df') else []
    for name, default in seals_utils.ALLOCATION_OPTION_DEFAULTS.items():
        if name not in columns:
            setattr(p, name, default)
    if not hasattr(p, 'scenarios_df'):
        seals_utils.set_allocation_options(p)

    # Change how many generations of training to allow. A generation is an exhaustive search so relatievely few generations are required to get to a point
    # where no more improvements can be found.
    p.num_generations = 1

    # If True, will load that which was calculated in the calibration run.
    p.use_calibration_created_coefficients = 0


    # Sometimes runs fail mid run. This checks for that and picks up where there is a completed file for that zone.
    # However doing so can cause confusing cache-invalidation situations for troubleshooting so it's off by default.
    p.skip_created_downscaling_zones = 0

    # For testing,it may be useful to just run the first element of each iterator for speed.
    p.run_only_first_element_of_each_iterator = 0



    # On the stitched_lulc_simplified_scenarios task, optionally clip it to the aoi. Be aware that this
    # means you can no longer user it in Pyramid-style operations (basically all besides zonal stats).
    p.clip_to_aoi = 1

    # Read by the calibration tasks with no fallback. These are the values for a plain SEALS calibration; a MAgPIE or GTAP-linked project overrides them.
    p.is_magpie_run = False
    p.is_gtap1_run = False
    p.luh_scenario_labels = []
    p.calibration_reporting_level = 0  # Passed to the cython calibration; 0 is silent.

    ### ------------------- SET UNUSED ATTRIBUTES TO NONE ------------------- ###

    if not hasattr(p, 'subset_of_blocks_to_run'):
        p.subset_of_blocks_to_run = None # No subset

    if not hasattr(p, 'aggregation_method_string'):
        p.aggregation_method_string = '' # No subset


# Runtime scenarios-CSV generation was removed (2026-08): like gtappy, seals assumes the
# CSV ships in the run file's tracked input_template/ (read in place, after input/) or
# resolves via p.get_path, which raises a structured error naming what is missing. The
# generate-from-nothing capability returns typed and validated as
# generate_scenarios_csv_from_model_spec when the model-spec registry lands (see
# earth_economy_devstack/docs/model_spec.qmd). The legacy branch inside
# initialize_scenario_definitions below remains only for the unconverted seals project fleet.
def initialize_scenario_definitions(p):
    # TODOO NOTE: This has some dumb legacy code that needs to get fixed where it doesn't just TRUST that the get_path function works.
    # If the scenarios csv doesn't exist, generate it and put it in the input_dir
    if not hb.path_exists(p.scenario_definitions_path):
        
        # Check if p has attribute
        if not hasattr(p, 'scenario_definitions_filename'):
            p.scenario_definitions_filename = 'scenarios.csv'

        # Before generating a new scenarios file, check if there's not one in the base data with the matching name.
        possible_path = p.get_path('seals', 'default_inputs', p.scenario_definitions_filename, raise_error_if_fail=False)
        if hb.path_exists(possible_path):
            hb.path_copy(possible_path, p.scenario_definitions_path)

        # If theres truly nothing in the base data, generate it for the default.
        else:
            # There are multiple scenario_csv generator functions. Here we use the default.
            seals_utils.set_attributes_to_dynamic_default(p) # Default option

            # Once the attributes are set, generate the scenarios csv and put it in the input_dir.
            seals_utils.generate_scenarios_csv_and_put_in_input_dir(p)

        # After writing, read it it back in, cause this is how other attributes might be modified
        p.scenarios_df = pd.read_csv(p.scenario_definitions_path)
    else:
        # Read in the scenarios csv and assign the first row to the attributes of this object (in order to setup additional
        # project attributes like the resolutions of the fine scale and coarse scale data)
        p.scenarios_df = pd.read_csv(p.scenario_definitions_path)
        # CCS QUESTION 3 let's make this rely on the standard input_template approach, and also follow the practice of the project_dir is just the parent of the repo root
    # Set p attributes from df (but only the first row, cause its for initialization)
    for index, row in p.scenarios_df.iterrows():

        # NOTE! This also downloads any files references in the csv
        seals_utils.assign_df_row_to_object_attributes(p, row)
        break # Just get first for initialization.

    # calibration_parameters_override_dict can be used in specific scenarios to e.g., not allow expansion of cropland into forest by overwriting the default calibration. Note that I haven't set exactly how this
    # will work if it is specific to certain zones or a single-zone that overrides all. The latter would probably be easier.
    # If the DF has a value, override. If it is None or "", keep from parameters source.
    p.calibration_parameters_override_dict = {}
    # p.calibration_parameters_override_dict['rcp45_ssp2'][2030]['BAU'] = os.path.join(p.input_dir, 'calibration_overrides', 'prevent_cropland_expansion_into_forest.xlsx')

    # SEALS is based on an extremely comprehensive region classification system defined in the following geopackage.
    global_regions_vector_ref_path = os.path.join('cartographic', 'ee', 'ee_r264_correspondence.gpkg')
    p.global_regions_vector_path = p.get_path(global_regions_vector_ref_path)  # Define this even for subglobal runs, 
    
    # if not hb.path_exists(p.regions_vector_path):
    #     # p.regions_vector_path = p.get_path(global_regions_vector_ref_path)
    #     p.global_regions_vector_path = p.get_path(global_regions_vector_ref_path)    
    
    # Some variables need further processing into attributes, like parsing a correspondence csv into a dict.
    seals_utils.set_derived_attributes(p)


def build_task_tree_by_name(p, task_tree_name):
    full_task_tree_name = 'build_' + task_tree_name + '_task_tree'
    target_function = globals()[full_task_tree_name]
    print('Launching SEALS. Building task tree: ' + task_tree_name)

    target_function(p)


def build_complete_run_task_tree(p):
    """Calibration followed by the standard projection: fit coefficients on an observed period, then allocate with them."""

    # Define the project AOI
    p.project_aoi_task = p.add_task(seals_tasks.project_aoi)

    ##### FINE PROCESSED INPUTS #####
    p.fine_processed_inputs_task = p.add_task(seals_generate_base_data.fine_processed_inputs)
    p.generated_kernels_task = p.add_task(seals_generate_base_data.generated_kernels, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_clip_task = p.add_task(seals_generate_base_data.lulc_clip, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_simplifications_task = p.add_task(seals_generate_base_data.lulc_simplifications, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_binaries_task = p.add_task(seals_generate_base_data.lulc_binaries, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_convolutions_task = p.add_task(seals_generate_base_data.lulc_convolutions, parent=p.fine_processed_inputs_task, creates_dir=False)

    ##### CALIBRATION #####
    p.local_data_regressors_starting_values_task = p.add_task(seals_generate_base_data.local_data_regressors_starting_values)
    p.coarse_observed_ha_difference_task = p.add_task(seals_process_coarse_timeseries.coarse_observed_ha_difference)
    p.calibration_task = p.add_iterator(seals_main.calibration, run_in_parallel=p.run_in_parallel, skip_existing=0)
    p.calibration_prepare_lulc_task = p.add_task(seals_main.calibration_prepare_lulc, parent=p.calibration_task, skip_existing=0)
    p.calibration_zones_task = p.add_task(seals_main.calibration_zones, parent=p.calibration_task, skip_existing=0)
    p.calibration_plots_task = p.add_task(seals_main.calibration_plots, parent=p.calibration_task, skip_existing=0)
    p.combined_trained_coefficients_task = p.add_task(seals_main.combined_trained_coefficients)

    ##### COARSE CHANGE #####
    p.coarse_change_task = p.add_task(seals_process_coarse_timeseries.coarse_change, skip_existing=0)
    p.extraction_task = p.add_task(seals_process_coarse_timeseries.coarse_extraction, parent=p.coarse_change_task, run=1, skip_existing=0)
    p.coarse_simplified_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_proportion, parent=p.coarse_change_task, skip_existing=0)
    p.coarse_interpolated_states_task = p.add_task(seals_process_coarse_timeseries.coarse_interpolated_states, parent=p.coarse_change_task, skip_existing=0)
    p.coarse_simplified_ha_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_ha, parent=p.coarse_change_task, skip_existing=0)
    p.coarse_simplified_ha_difference_from_previous_year_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_ha_difference_from_previous_year, parent=p.coarse_change_task, skip_existing=0)

    ##### REGIONAL
    p.regional_change_task = p.add_task(seals_process_coarse_timeseries.regional_change)

    ##### ALLOCATION #####
    p.allocations_task = p.add_iterator(seals_main.allocations, skip_existing=0)
    # Parent of allocation_zones, an iterator of one year, so each year is checked after the previous one allocated.
    p.regional_demand_feasibility_task = p.add_iterator(seals_main.regional_demand_feasibility, parent=p.allocations_task, creates_dir=False, skip_existing=0)
    p.allocation_zones_task = p.add_iterator(seals_main.allocation_zones, run_in_parallel=p.run_in_parallel, skip_existing=0,
                                             parent=p.regional_demand_feasibility_task)
    p.regional_transitions_task = p.add_task(seals_main.regional_transitions, parent=p.regional_demand_feasibility_task, skip_existing=0)
    p.allocation_task = p.add_task(seals_main.allocation, parent=p.allocation_zones_task, skip_existing=0)

    ##### STITCH ZONES #####
    p.stitched_lulc_simplified_scenarios_task = p.add_task(seals_main.stitched_lulc_simplified_scenarios)

    ##### VIZUALIZE EXISTING DATA #####
    p.visualization_task = p.add_task(seals_visualization_tasks.visualization)
    p.lulc_pngs_task = p.add_task(seals_visualization_tasks.lulc_pngs, parent=p.visualization_task)


def build_standard_task_tree(p):

    # Define the project AOI
    p.project_aoi_task = p.add_task(seals_tasks.project_aoi)

    ##### FINE PROCESSED INPUTS #####
    p.fine_processed_inputs_task = p.add_task(seals_generate_base_data.fine_processed_inputs)
    p.generated_kernels_task = p.add_task(seals_generate_base_data.generated_kernels, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_clip_task = p.add_task(seals_generate_base_data.lulc_clip, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_simplifications_task = p.add_task(seals_generate_base_data.lulc_simplifications, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_binaries_task = p.add_task(seals_generate_base_data.lulc_binaries, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_convolutions_task = p.add_task(seals_generate_base_data.lulc_convolutions, parent=p.fine_processed_inputs_task, creates_dir=False)

    ##### COARSE CHANGE #####
    p.coarse_change_task = p.add_task(seals_process_coarse_timeseries.coarse_change, skip_existing=0)
    p.extraction_task = p.add_task(seals_process_coarse_timeseries.coarse_extraction, parent=p.coarse_change_task, run=1, skip_existing=0)
    p.coarse_simplified_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_proportion, parent=p.coarse_change_task, skip_existing=0)
    p.coarse_interpolated_states_task = p.add_task(seals_process_coarse_timeseries.coarse_interpolated_states, parent=p.coarse_change_task, skip_existing=0)
    p.coarse_simplified_ha_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_ha, parent=p.coarse_change_task, skip_existing=0)
    p.coarse_simplified_ha_difference_from_previous_year_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_ha_difference_from_previous_year, parent=p.coarse_change_task, skip_existing=0)

    ##### REGIONAL
    p.regional_change_task = p.add_task(seals_process_coarse_timeseries.regional_change)

    ##### ALLOCATION #####
    p.allocations_task = p.add_iterator(seals_main.allocations, skip_existing=0)
    # Parent of allocation_zones, an iterator of one year, so each year is checked after the previous one allocated.
    p.regional_demand_feasibility_task = p.add_iterator(seals_main.regional_demand_feasibility, parent=p.allocations_task, creates_dir=False, skip_existing=0)
    p.allocation_zones_task = p.add_iterator(seals_main.allocation_zones, run_in_parallel=p.run_in_parallel, skip_existing=0,
                                             parent=p.regional_demand_feasibility_task)
    p.regional_transitions_task = p.add_task(seals_main.regional_transitions, parent=p.regional_demand_feasibility_task, skip_existing=0)
    p.allocation_task = p.add_task(seals_main.allocation, parent=p.allocation_zones_task, skip_existing=0)

    ##### STITCH ZONES #####
    p.stitched_lulc_simplified_scenarios_task = p.add_task(seals_main.stitched_lulc_simplified_scenarios)

    ##### VIZUALIZE EXISTING DATA #####
    p.visualization_task = p.add_task(seals_visualization_tasks.visualization)
    p.lulc_pngs_task = p.add_task(seals_visualization_tasks.lulc_pngs, parent=p.visualization_task)
    # p.html_report_task = p.add_task(seals_visualization_tasks.html_report, parent=p.visualization_task)

    
def build_ken_task_tree(p):
    """
    DEPRECATED: kept for reference only; nothing in the stack calls it. Its ecosystem-service tasks (InVEST carbon and
    pollination, the pollination shock, the biodiversity index, multi-vector summaries) came from an ecosystem_services
    module that no longer exists, so they were removed (2026-10-02); the tree that remains is the standard seals pipeline.

    Key Modifications:
    REMOVED 1) Use alternative basemap for coarse change calculations (coarse_simplified_ha_difference_from_previous_year_with_alt_basemap)
    2) Add tasks to generate pollination shock
    """

    # Define the project AOI
    p.project_aoi_task = p.add_task(seals_tasks.project_aoi)

    ##### FINE PROCESSED INPUTS #####    
    p.fine_processed_inputs_task = p.add_task(seals_generate_base_data.fine_processed_inputs)
    p.generated_kernels_task = p.add_task(seals_generate_base_data.generated_kernels, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_clip_task = p.add_task(seals_generate_base_data.lulc_clip, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_simplifications_task = p.add_task(seals_generate_base_data.lulc_simplifications, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_binaries_task = p.add_task(seals_generate_base_data.lulc_binaries, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_convolutions_task = p.add_task(seals_generate_base_data.lulc_convolutions, parent=p.fine_processed_inputs_task, creates_dir=False)

    ##### COARSE CHANGE #####
    p.coarse_change_task = p.add_task(seals_process_coarse_timeseries.coarse_change, skip_existing=0)
    p.extraction_task = p.add_task(seals_process_coarse_timeseries.coarse_extraction, parent=p.coarse_change_task, run=1, skip_existing=0)
    p.coarse_simplified_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_proportion, parent=p.coarse_change_task, skip_existing=0)
    p.coarse_simplified_ha_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_ha, parent=p.coarse_change_task, skip_existing=0)
    p.coarse_simplified_ha_difference_from_previous_year_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_ha_difference_from_previous_year, parent=p.coarse_change_task, skip_existing=0)

    ##### REGIONAL 
    p.regional_change_task = p.add_task(seals_process_coarse_timeseries.regional_change)     

    ##### ALLOCATION #####
    p.allocations_task = p.add_iterator(seals_main.allocations)
    p.allocation_zones_task = p.add_iterator(seals_main.allocation_zones, run_in_parallel=p.run_in_parallel, parent=p.allocations_task)
    p.allocation_task = p.add_task(seals_main.allocation, parent=p.allocation_zones_task, skip_existing=1)

    ##### STITCH ZONES #####
    p.stitched_lulc_simplified_scenarios_task = p.add_task(seals_main.stitched_lulc_simplified_scenarios)

    ##### VISUALIZE EXISTING DATA #####
    p.visualization_task = p.add_task(seals_visualization_tasks.visualization)
    p.lulc_pngs_task = p.add_task(seals_visualization_tasks.lulc_pngs, parent=p.visualization_task)
    


def build_standard_with_postprocessing_task_tree(p):

    # Define the project AOI
    p.project_aoi_task = p.add_task(seals_tasks.project_aoi)

    ##### FINE PROCESSED INPUTS #####
    p.fine_processed_inputs_task = p.add_task(seals_generate_base_data.fine_processed_inputs)
    p.generated_kernels_task = p.add_task(seals_generate_base_data.generated_kernels, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_clip_task = p.add_task(seals_generate_base_data.lulc_clip, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_simplifications_task = p.add_task(seals_generate_base_data.lulc_simplifications, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_binaries_task = p.add_task(seals_generate_base_data.lulc_binaries, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_convolutions_task = p.add_task(seals_generate_base_data.lulc_convolutions, parent=p.fine_processed_inputs_task, creates_dir=False)

    ##### COARSE CHANGE #####
    p.coarse_change_task = p.add_task(seals_process_coarse_timeseries.coarse_change, skip_existing=0)
    p.extraction_task = p.add_task(seals_process_coarse_timeseries.coarse_extraction, parent=p.coarse_change_task, run=1, skip_existing=0)
    p.coarse_simplified_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_proportion, parent=p.coarse_change_task, skip_existing=0)
    p.coarse_simplified_ha_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_ha, parent=p.coarse_change_task, skip_existing=0)
    p.coarse_simplified_ha_difference_from_previous_year_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_ha_difference_from_previous_year, parent=p.coarse_change_task, skip_existing=0)

    ##### REGIONAL
    p.regional_change_task = p.add_task(seals_process_coarse_timeseries.regional_change)

    ##### ALLOCATION #####
    p.allocations_task = p.add_iterator(seals_main.allocations, skip_existing=1)
    # Parent of allocation_zones, an iterator of one year, so each year is checked after the previous one allocated.
    p.regional_demand_feasibility_task = p.add_iterator(seals_main.regional_demand_feasibility, parent=p.allocations_task, creates_dir=False, skip_existing=0)
    p.allocation_zones_task = p.add_iterator(seals_main.allocation_zones, run_in_parallel=p.run_in_parallel, skip_existing=1,
                                             parent=p.regional_demand_feasibility_task)
    p.regional_transitions_task = p.add_task(seals_main.regional_transitions, parent=p.regional_demand_feasibility_task, skip_existing=0)
    p.allocation_task = p.add_task(seals_main.allocation, parent=p.allocation_zones_task, skip_existing=1)

    ##### STITCH ZONES #####
    p.stitched_lulc_simplified_scenarios_task = p.add_task(seals_main.stitched_lulc_simplified_scenarios)

    ##### VIZUALIZE EXISTING DATA #####
    p.visualization_task = p.add_task(seals_visualization_tasks.visualization)
    p.lulc_pngs_task = p.add_task(seals_visualization_tasks.lulc_pngs, parent=p.visualization_task)
    p.coarse_change_with_class_change_underneath_task = p.add_task(seals_visualization_tasks.coarse_change_with_class_change_underneath, parent=p.visualization_task)
    # p.show_lulc_class_change_difference_task = p.add_task(seals_visualization_tasks.show_lulc_class_change_difference, parent=p.visualization_task)
    # p.coarse_fine_with_report_task = p.add_task(seals_visualization_tasks.coarse_fine_with_report, parent=p.visualization_task)
    
    
    # START HERE: Many of the visualizations require extra extra things be generated. Separate the global-post-processing run from one that assumes a slower but comprehensive one is run.
    # START HERE: It did calculate  the change matrix but it seems to be inverted. figure out why.
    
    # For each class, plot the coarse and fine data
    p.plot_full_change_matrices_task = p.add_task(seals_main.full_change_matrices, parent=p.visualization_task)
    
    # For each class, plot the coarse and fine data
    p.full_change_matrices_pngs_task = p.add_task(seals_visualization_tasks.full_change_matrices_pngs, parent=p.visualization_task)
    



def build_custom_coarse_algorithm_task_tree(p):

    # Define the project AOI
    p.project_aoi_task = p.add_task(seals_tasks.project_aoi)

    ##### FINE PROCESSED INPUTS #####
    p.fine_processed_inputs_task = p.add_task(seals_generate_base_data.fine_processed_inputs)
    p.generated_kernels_task = p.add_task(seals_generate_base_data.generated_kernels, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_clip_task = p.add_task(seals_generate_base_data.lulc_clip, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_simplifications_task = p.add_task(seals_generate_base_data.lulc_simplifications, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_binaries_task = p.add_task(seals_generate_base_data.lulc_binaries, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_convolutions_task = p.add_task(seals_generate_base_data.lulc_convolutions, parent=p.fine_processed_inputs_task, creates_dir=False)

    ##### COARSE CHANGE #####
    p.coarse_change_task = p.add_task(seals_process_coarse_timeseries.coarse_change, skip_existing=0)
    p.extraction_task = p.add_task(seals_process_coarse_timeseries.coarse_extraction, parent=p.coarse_change_task, run=1, skip_existing=0)
    p.coarse_simplified_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_proportion, parent=p.coarse_change_task, skip_existing=0)
    p.coarse_simplified_ha_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_ha, parent=p.coarse_change_task, skip_existing=0)
    p.coarse_simplified_ha_difference_from_previous_year_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_ha_difference_from_previous_year, parent=p.coarse_change_task, skip_existing=0)

    ##### CUSTOM COARSE ALGORITHM

    # Example of updating base_data with a promotion???
    ## Process the IUCN-specific data to be used in SEALS
    # p.biodiversity_task = p.add_task(seals_generate_base_data.biodiversity)
    # p.kbas_task = p.add_task(seals_generate_base_data.kba, parent=p.biodiversity_task)
    # p.star_task = p.add_task(seals_generate_base_data.star, parent=p.biodiversity_task)

    p.restoration_task = p.add_task(seals_main.restoration)
    p.protection_by_aezreg_to_meet_30by30_task = p.add_task(seals_main.protection_by_aezreg_to_meet_30by30, parent=p.restoration_task)
    p.luh_seals_baseline_adjustment_task = p.add_task(seals_main.luh_seals_baseline_adjustment, parent=p.restoration_task)
    p.coarse_simplified_projected_ha_difference_from_previous_year_task = p.add_task(seals_main.coarse_simplified_projected_ha_difference_from_previous_year, parent=p.restoration_task)

    ##### ALLOCATION #####
    p.allocations_task = p.add_iterator(seals_main.allocations)
    # Parent of allocation_zones, an iterator of one year, so each year is checked after the previous one allocated.
    p.regional_demand_feasibility_task = p.add_iterator(seals_main.regional_demand_feasibility, parent=p.allocations_task, creates_dir=False, skip_existing=0)
    p.allocation_zones_task = p.add_iterator(seals_main.allocation_zones, run_in_parallel=p.run_in_parallel, parent=p.regional_demand_feasibility_task)
    p.regional_transitions_task = p.add_task(seals_main.regional_transitions, parent=p.regional_demand_feasibility_task, skip_existing=0)
    p.allocation_task = p.add_task(seals_main.allocation, parent=p.allocation_zones_task, skip_existing=1)

    ##### STITCH ZONES #####
    p.stitched_lulc_simplified_scenarios_task = p.add_task(seals_main.stitched_lulc_simplified_scenarios)

    ##### VIZUALIZE EXISTING DATA #####
    p.visualization_task = p.add_task(seals_visualization_tasks.visualization)
    p.lulc_pngs_task = p.add_task(seals_visualization_tasks.lulc_pngs, parent=p.visualization_task)
