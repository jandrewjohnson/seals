import itertools, logging, os, math, sys, json, glob
from osgeo import gdal
import numpy as np
import scipy
import scipy.stats as st
import scipy.ndimage
import hazelbean as hb
from hazelbean import config as hb_config
from hazelbean import globals as hb_globals
import pandas as pd
import geopandas as gpd
# from hazelbean.ui import model, inputs
from collections import OrderedDict

import geopandas as gpd
import hazelbean as hb
# import geoecon as ge
import matplotlib
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import scipy
import scipy.ndimage
import scipy.stats as st
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable
from osgeo import gdal

# from seals import seals_initialize_project


logging.basicConfig(level=logging.WARNING)
# hb.ui.model.LOGGER.setLevel(logging.WARNING)
# hb.ui.inputs.LOGGER.setLevel(logging.WARNING)

L = hb_config.get_logger('seals_utils')
L.setLevel(logging.INFO)


logging.getLogger('Fiona').setLevel(logging.WARNING)
logging.getLogger('fiona.collection').setLevel(logging.WARNING)

np.seterr(divide='ignore', invalid='ignore')

dev_mode = True

def recompile_cython(env_name):

    # Recompile if needed and configured.
    recompile_cython = 0
    if recompile_cython:
        import subprocess

        ### NOTE HACK the commented out code was added to make it work for 8601
        # try:
        #     if hb.check_conda_env_exists(env_name):
        #         env_name_to_use = env_name
        #     else:
        #         # script_conda_env = sys.prefix
        #         env_name_to_use = sys.prefix
        # except:
        #     env_name_to_use = None
        env_name_to_use = None
        if env_name is None:
            L.critical('You gave a cython environment for recompilation (' + env_name + '), but it does not exist.')
        else:
            env_name_to_use = env_name
        old_cwd = os.getcwd()
        script_dir = os.path.dirname(os.path.abspath(__file__))
        os.chdir(script_dir)

        cython_command = "python compile_cython_functions.py build_ext -i clean"
        if env_name_to_use:
            cython_command = "conda activate " + env_name_to_use + " && " + cython_command
            process = subprocess.Popen(cython_command, shell=True, stdout=subprocess.PIPE)
            output, err = process.communicate()
            if err:
                raise Exception(err)

            # returned = os.system(cython_command)
        else:
            process = subprocess.Popen(cython_command, shell=True, stdout=subprocess.PIPE)
            output, err = process.communicate()
            if err:
                raise Exception(err)

        if err:
            print('Cythonization failed. This means that you will not be able to import the cython functions if you have edited them. You can still run the model parts of the model, so this will not fully stop execution.')
        process.terminate()
        os.chdir(old_cwd)


def calc_fit_of_projected_against_observed_loss_function(baseline_path, projected_path, observed_path, similarity_class_ids, loss_function_type='l1', save_dir=None):
    """Compare allocation success of baseline to projected against some observed using a l2 loss function
    If similarity_class_ids is given, only calculates score based on the given values (otherwise considers all).
    """

    baseline_af = hb.ArrayFrame(baseline_path)
    projected_af = hb.ArrayFrame(projected_path)
    observed_af = hb.ArrayFrame(observed_path)

    overall_similarity_plot = np.zeros(baseline_af.shape, dtype=np.float64)

    class_similarity_scores = []
    class_similarity_plots = []

    for id in similarity_class_ids:
        similarity_plot = np.zeros(baseline_af.shape, dtype=np.float64)

        baseline_binary = np.where(baseline_af.data.astype(np.float64) == id, 1.0, 0.0)
        projected_binary = np.where(projected_af.data.astype(np.float64) == id, 1.0, 0.0)
        observed_binary = np.where(observed_af.data.astype(np.float64) == id, 1.0, 0.0)

        pb_difference = projected_binary - baseline_binary
        ob_difference = observed_binary - baseline_binary

        pb_expansions = np.where(baseline_binary == 0, projected_binary, 0)
        ob_expansions = np.where(baseline_binary == 0, observed_binary, 0)
        pb_contractions = np.where((baseline_binary == 1) & (projected_binary == 0), 1, 0)
        ob_contractions = np.where((baseline_binary == 1) & (observed_binary == 0), 1, 0)

        hb.show(baseline_binary, save_dir=save_dir)
        hb.show(projected_binary, save_dir=save_dir)
        hb.show(observed_binary, save_dir=save_dir)
        hb.show(pb_expansions, save_dir=save_dir)
        hb.show(ob_expansions, save_dir=save_dir)
        hb.show(pb_contractions, save_dir=save_dir)
        hb.show(ob_contractions, save_dir=save_dir)

        # l1_direct = abs(pb_expansions - ob_expansions) + abs(pb_conctractions - ob_contractions)
        # hb.show(l2a, save_dir=save_dir)

        sgm = 3
        pb_expansions_blurred = scipy.ndimage.filters.gaussian_filter(pb_expansions, sigma=sgm)
        ob_expansions_blurred = scipy.ndimage.filters.gaussian_filter(ob_expansions, sigma=sgm)
        pb_contractions_blurred = scipy.ndimage.filters.gaussian_filter(pb_contractions, sigma=sgm)
        ob_contractions_blurred = scipy.ndimage.filters.gaussian_filter(ob_contractions, sigma=sgm)

        l1_gaussian = abs(pb_expansions_blurred - ob_expansions_blurred) + abs(pb_contractions_blurred - ob_contractions_blurred)
        class_similarity_plots.append(l1_gaussian)
        class_similarity_scores.append(np.sum(l1_gaussian))

        overall_similarity_plot += l1_gaussian


    overall_similarity_score = sum(class_similarity_scores)
    return overall_similarity_score, overall_similarity_plot, class_similarity_scores, class_similarity_plots

def calc_fit_of_projected_against_observed(baseline_uri, projected_uri, observed_uri, similarity_class_ids=None):
    """Compare allocation success of baseline to projected against some observed.
    If similarity_class_ids is given, only calculates score based on the given values (otherwise considers all).

    """
    observed = hb.ArrayFrame(observed_uri)
    projected = hb.ArrayFrame(projected_uri)
    baseline = hb.ArrayFrame(baseline_uri)

    observed_array = observed.data
    projected_array = projected.data
    baseline_array = baseline.data

    observed_ids, observed_counts = np.unique(observed_array, return_counts=True)
    projected_ids, projected_counts = np.unique(projected_array, return_counts=True)
    baseline_ids, baseline_counts = np.unique(baseline_array, return_counts=True)

    if not similarity_class_ids:
        # Define ids to test as Union of observed and projected and baseline
        similarity_class_ids = set(list(observed_ids) + list(projected_ids) + list(baseline_ids))

    changes_by_class = []
    sum_metrics_to = []
    sum_metrics_from = []
    n_predictions_to = []
    n_predictions_from = []
    class_from_scores = []
    similarity_plots = []
    for class_counter, class_id in enumerate(similarity_class_ids):
        L.debug('Calculating similarity for class ' + str(class_id))

        observed_changes_to = np.where((observed_array == class_id) & (baseline_array != class_id), 1, 0)
        observed_changes_from = np.where((observed_array != class_id) & (baseline_array == class_id), 1, 0)

        projected_changes_to = np.where((projected_array == class_id) & (baseline_array != class_id), 1, 0)
        projected_changes_from = np.where((projected_array != class_id) & (baseline_array == class_id), 1, 0)

        sum_metric, n_predictions, observed_not_projected_to_metric, projected_not_observed_to_metric = calc_similarity_of_two_arrays(observed_changes_to, projected_changes_to)

        if n_predictions:
            avg = sum_metric / n_predictions
        else:
            avg = 0

        L.debug('TO sum_metric: ' + str(sum_metric) + ' n_predictions: ' + str(n_predictions) + ' avg: ' + str(avg))

        sum_metrics_to.append(sum_metric)
        n_predictions_to.append(n_predictions)

        sum_metric, n_predictions, observed_not_projected_from_metric, projected_not_observed_from_metric = calc_similarity_of_two_arrays(observed_changes_from,
                                                                                                                                          projected_changes_from)

        if n_predictions:
            avg = sum_metric / n_predictions
        else:
            avg = 0

        L.debug('FROM sum_metric: ' + str(sum_metric) + ' n_predictions: ' + str(n_predictions) + ' avg: ' + str(avg))

        similarity_plots.append(observed_not_projected_to_metric + projected_not_observed_to_metric + observed_not_projected_from_metric + projected_not_observed_from_metric)

        sum_metrics_from.append(sum_metric)
        n_predictions_from.append(n_predictions)

    overall_similarity = 0
    if sum(n_predictions_to) or sum(n_predictions_from):
        overall_similarity = (sum(sum_metrics_to) + sum(sum_metrics_from)) / (sum(n_predictions_to) + sum(n_predictions_from))

    return overall_similarity, similarity_plots


def calc_similarity_of_two_arrays(a1, a2):
    a1_not_a2_flipped_array = np.where((a1 == 1) & (a2 == 0), 0, 1)
    a2_not_a1_flipped_array = np.where((a2 == 1) & (a1 == 0), 0, 1)

    a1_has_values = np.any(a1_not_a2_flipped_array == 0)
    a2_has_values = np.any(a2_not_a1_flipped_array == 0)

    if a1_has_values:
        if a2_has_values:
            a1_not_a2_distance = scipy.ndimage.morphology.distance_transform_edt(a1_not_a2_flipped_array.astype(np.float64)) ** 2
            a1_not_a2_metric = np.where(a2 == 1, a1_not_a2_distance, 0).astype(np.float64)
            a2_not_a1_distance = scipy.ndimage.morphology.distance_transform_edt(a2_not_a1_flipped_array.astype(np.float64)) ** 2
            a2_not_a1_metric = np.where(a1 == 1, a2_not_a1_distance, 0).astype(np.float64)
        else:
            L.debug('Projected zero change, but there was observed change. It is unclear to assess the similarity of these metrics.')
            a1_not_a2_distance = scipy.ndimage.morphology.distance_transform_edt(a1_not_a2_flipped_array.astype(np.float64)) ** 2
            a1_not_a2_metric = np.where(a2 == 1, a1_not_a2_distance, 0).astype(np.float64)
            a2_not_a1_metric = np.zeros(a1_has_values.shape)
    else:
        if a2_has_values:
            L.debug('Observed zero change, but there was projected change. It is unclear to assess the similarity of these metrics.')
            a1_not_a2_metric = np.zeros(a1_has_values.shape).astype(np.float64)
            a2_not_a1_distance = scipy.ndimage.morphology.distance_transform_edt(a2_not_a1_flipped_array.astype(np.float64)) ** 2
            a2_not_a1_metric = np.where(a1 == 1, a2_not_a1_distance, 0).astype(np.float64)
        else:
            L.debug('Projected and observed zero change. It is unclear to assess the similarity of these metrics.')
            a1_not_a2_metric = np.zeros(a1_has_values.shape).astype(np.float64)
            a2_not_a1_metric = np.zeros(a1_has_values.shape).astype(np.float64)

    if a1_has_values:
        if a2_has_values:
            sum_metric = np.sum(a1_not_a2_metric) + np.sum(a2_not_a1_metric)
            n_predictions = np.count_nonzero(a1_not_a2_metric) + np.count_nonzero(a2_not_a1_metric)
            # nd.show(a1_not_a2_metric, title='a1_not_a2_metric')
            # nd.show(a2_not_a1_metric, title='a2_not_a1_metric')
        else:
            sum_metric = np.sum(a1_not_a2_metric)
            n_predictions = np.count_nonzero(a1_not_a2_metric)
    else:
        if a2_has_values:
            sum_metric = np.sum(a2_not_a1_metric)
            n_predictions = np.count_nonzero(a2_not_a1_metric)
        else:
            sum_metric = 0
            n_predictions = 0

    return sum_metric, n_predictions, a1_not_a2_metric, a2_not_a1_metric


def get_classes_net_changes_from_lulc_comparison(lulc_1_uri, lulc_2_uri):
    af1 = hb.ArrayFrame(lulc_1_uri)
    af2 = hb.ArrayFrame(lulc_2_uri)
    array1 = af1.data
    array2 = af2.data
    n_cells = np.count_nonzero(array1)
    unique_items_1, counts_1 = np.unique(array1, return_counts=True)
    unique_items_2, counts_2 = np.unique(array2, return_counts=True)
    return_odict = OrderedDict()

    for i in range(len(unique_items_1)):
        a = (counts_1[i] / n_cells) * ((counts_2[i] - counts_1[i]) / counts_1[i])
        if not (i == 0 and a == 0):
            return_odict[unique_items_1[i]] = a

    return return_odict

def normalize_array(array, low=0, high=1, log_transform=True):
    # TODOO Could be made faster by giving pre-known minmix values
    if log_transform:
        min = np.min(array)
        max = np.max(array)
        to_add = float(min * -1.0 + 1.0)
        array = array + to_add

        array = np.log(array)

    min = np.min(array)
    max = np.max(array)

    normalizer = (high - low) / (max - min)

    output_array = (array - min) * normalizer

    return output_array

def distance_from_blurred_threshold(input_array, sigma, threshold, decay):
    """
    Blur the input with a guassian using sigma (higher sigma means more blueas of the blur above the threshold,
    return 1 - blurred so thtat values near zero indicate strong presence. In areas r). In arbelow the threshold, return


    The positive attribute of this func is it gives an s-curve relationship between 0 and 1 with a smoothed discontinuity
    around the threshold while never converging too close to 1 even at extreme distances without requiring slow calculation
    of a large footrint convolution.
    """

    blurred = scipy.ndimage.filters.gaussian_filter(input_array, sigma).astype(np.float32)

    blurred_below = np.where(blurred < threshold, 1, 0).astype(np.float32)  # NOTE opposite logic because EDT works only where true.

    if np.any(blurred_below == 0):
        distance = scipy.ndimage.morphology.distance_transform_edt(blurred_below).astype(np.float32)
    else:
        # Interesting choice here that I wasn't sure about how to address:
        # In the event that there are NO significant shapes, and thus blurred_below is all ones, what should be the distance?
        L.warning('WARNING NOTHING came up as above the blurring threshold!')

        # CRITICAL CHANGE, shouldnt it be zeros?
        metric = np.zeros(blurred.shape)
        return metric

    outside = 1.0 - (1.0 / ((1 + float(decay)) ** (distance) + (1.0 / float(threshold) - 1)))  # 1 -  eponential distance decay from blur above threshold minus scalar that makes it match the level of
    inside = np.ones(blurred.shape).astype(np.float32) - blurred  # lol. just use 1 - the blurred value when above the threshold.

    metric = np.where(blurred_below == 1, outside, inside).astype(np.float32)

    metric = np.where(metric > 0.9999999, 1, metric)
    metric = np.where(metric < 0.0000001, 0, metric)
    metric = 1 - metric

    return metric


def calc_change_vector_of_change_matrix(change_matrix):
    k = [0] * change_matrix.shape[0]
    for i in range(change_matrix.shape[0]):
        for j in range(change_matrix.shape[1]):
            if i != j:
                k[i] -= change_matrix[i, j]
                k[j] += change_matrix[i, j]
    return k

# from pygeo.geoprocessing import convolve_2d
from pygeoprocessing import convolve_2d


def fft_gaussian(signal_path, kernel_path, target_path, target_nodata=-9999.0, compress=False, n_threads=1):
    """
    Blur the input with a guassian using sigma (higher sigma means more blur). In areas of the blur above the threshold,
    return 1 - blurred so thtat values near zero indicate strong presence. In areas below the threshold, return


    The positive attribute of this func is it gives an s-curve relationship between 0 and 1 with a smoothed discontinuity
    around the threshold while never converging too close to 1 even at extreme distances without requiring slow calculation
    of a large footrint convolution.
    """
    signal_path_band = (signal_path, 1)
    kernel_path_band = (kernel_path, 1)

    if compress:
        gtiff_creation_options = hb.DEFAULT_GTIFF_CREATION_OPTIONS
    else:
        gtiff_creation_options = hb.DEFAULT_GTIFF_CREATION_OPTIONS

    raster_driver_creation_tuple = ('GTiff', gtiff_creation_options)
    convolve_2d(
        signal_path_band, kernel_path_band, target_path,
        ignore_nodata_and_edges=False, mask_nodata=False, normalize_kernel=False,
        target_datatype=gdal.GDT_Float32,
        target_nodata=target_nodata,
        raster_driver_creation_tuple=raster_driver_creation_tuple)


def get_array_from_two_dim_first_order_kernel_function(radius, starting_value, halflife):
    diameter = radius * 2
    x = np.linspace(-radius, radius + 1, diameter)
    y = np.linspace(-radius, radius + 1, diameter)

    X, Y = np.meshgrid(x, y)
    output_array = np.zeros((int(diameter), int(diameter)))

    for i in range(int(diameter)):
        for j in range(int(diameter)):
            x = i - radius
            y = j - radius
            output_array[i, j] = two_dim_first_order_kernel_function(x, y, starting_value, halflife)

    return output_array


def two_dim_first_order_kernel_function(x, y, starting_value, halflife):
    steepness = 4 / halflife  # Chosen to have a decent level of curvature difference across interval
    return regular_sigmoidal_first_order((x ** 2 + y ** 2) ** 0.5, left_value=starting_value, inflection_point=halflife, steepness=steepness)


def regular_sigmoidal_first_order(x,
                                  left_value=1.0,
                                  inflection_point=5.0,
                                  steepness=1.0,
                                  magnitude=1.0,
                                  scalar=1.0,
                                  ):
    return scalar * sigmoidal_curve(x, left_value, inflection_point, steepness, magnitude)


def sigmoidal_curve(x, left_value, inflection_point, steepness, magnitude, e=hb_globals.e):
    return left_value / ((1. / magnitude) + e ** (steepness * (x - inflection_point)))



### UNUSED
def generate_gaussian_kernel(kernlen=21, nsig=3):
    """Returns a 2D Gaussian kernel array. kernlen determines the size (always choose ODD numbers unless you're baller cause of asymmetric results.
    nsig is the signma blur. HAving it too small makes the blur not hit zero before the edge."""

    interval = (2 * nsig + 1.) / (kernlen)
    x = np.linspace(-nsig - interval / 2., nsig + interval / 2., kernlen + 1)
    kern1d = np.diff(st.norm.cdf(x))
    kernel_raw = np.sqrt(np.outer(kern1d, kern1d))
    kernel = kernel_raw / kernel_raw.sum()

    return kernel


def vector_to_kernel(input_vector, output_path=None, match_path=None):
    """Returns a 2D Gaussian kernel array."""
    kernel_raw = np.sqrt(np.outer(input_vector, input_vector))
    kernel = kernel_raw / kernel_raw.sum()

    if output_path is not None:
        hb.save_array_as_geotiff(kernel, output_path, match_path)
        res = -180.0 / float(len(input_vector)) * 2.0
        dummy_geotransform = (-180.0, res, 0.0, 90.0, 0.0, -res)

        hb.save_array_as_geotiff(kernel, output_path, data_type=7, ndv=-9999.0,
                                 geotransform_override=dummy_geotransform, projection_override=hb.common_projection_wkts['wgs84'], n_cols_override=kernel.shape[1],
                                 n_rows_override=kernel.shape[0])

    return kernel


def regular_sigmoidal_second_order(x,
                                   left_value_1=-1.0,
                                   inflection_point_1=5.0,
                                   steepness_1=1.0,
                                   magnitude_1=1.0,
                                   scalar_1=1.0,
                                   left_value_2=1.,
                                   inflection_point_2=15.0,
                                   steepness_2=1.0,
                                   magnitude_2=1.0,
                                   scalar_2=1.0,
                                   ):
    """
    Magnitude, needs to be 1 for last order.
    """

    return scalar_1 * sigmoidal_curve(x, left_value_1, inflection_point_1, steepness_1, magnitude_1) + \
           scalar_2 * sigmoidal_curve(x, left_value_2, inflection_point_2, steepness_2, magnitude_2)


def regular_sigmoidal_third_order(x,
                                  left_value_1=1.0,
                                  inflection_point_1=5.0,
                                  steepness_1=1.0,
                                  magnitude_1=1.0,
                                  scalar_1=1.0,
                                  left_value_2=-1.,
                                  inflection_point_2=15.0,
                                  steepness_2=1.0,
                                  magnitude_2=1.0,
                                  scalar_2=1.0,
                                  left_value_3=1.0,
                                  inflection_point_3=25.0,
                                  steepness_3=1.0,
                                  magnitude_3=1.0,
                                  scalar_3=1.0,
                                  ):
    return scalar_1 * sigmoidal_curve(x, left_value_1, inflection_point_1, steepness_1, magnitude_1) + \
           scalar_2 * sigmoidal_curve(x, left_value_2, inflection_point_2, steepness_2, magnitude_2) + \
           scalar_3 * sigmoidal_curve(x, left_value_3, inflection_point_3, steepness_3, magnitude_3)

def one_dim_first_order_kernel_function(x, starting_value, halflife):
    steepness = 4 / halflife # Chosen to have a decent level of curvature difference across interval
    return regular_sigmoidal_first_order(x, left_value=starting_value, inflection_point=halflife, steepness=steepness)


def two_dim_distance_on_function_with_2_args(x, y, input_function, starting_value, halflife):
    return input_function((x ** 2 + y ** 2) ** 0.5, starting_value, halflife)


def carbon(lulc_path, carbon_zones_path, carbon_table_path, output_path):
    lookup_table_df = pd.read_csv(carbon_table_path, index_col=0)
    lookup_table = np.float32(lookup_table_df.values)
    row_names = {int(v): int(c) for c, v in enumerate(lookup_table_df.index)}
    col_names = {int(v): int(c) for c, v in enumerate(lookup_table_df.columns)}


    # HACK! I wasn't able to get gtap_invest to rebuild the cython on my new computer. so I just copied this into seals.
    # import gtap_invest
    # import gtap_invest.global_invest
    # import gtap_invest.global_invest.carbon_biophysical
    from seals import seals_cython_functions as seals_cython_functions
    # from seals_cython_functions import write_carbon_table_to_array
    base_raster_path_band = [(lulc_path, 1), (carbon_zones_path, 1), (lookup_table, 'raw'), (row_names, 'raw'), (col_names, 'raw')]
    hb.raster_calculator_hb(base_raster_path_band, seals_cython_functions.write_carbon_table_to_array, output_path, 6, -9999, hb.DEFAULT_GTIFF_CREATION_TUPLE_OPTIONS_HB)


def calculate_carbon_naively(luh_ag_expansion_ha_path,
                             luh_grassland_expansion_ha_path,
                             luh_urban_expansion_ha_path,
                             carbon_per_ha_fine_path,
                             ha_per_cell_fine_path,
                             ha_per_cell_coarse_path,
                             fine_resolution_arcseconds,
                             coarse_resolution_arcseconds, ):
    ## Load cropland change in hectares
    ### WARNING!! To make a tight manuscript deadline, I hacked the shape of the arrays to fit with eg [:, 0:-90] . Need to still make this general for any bb.
    luh_ag_expansion_ha_array = hb.as_array(luh_ag_expansion_ha_path)
    luh_ag_expansion_ha_array = luh_ag_expansion_ha_array[:, 0:-1]

    luh_grassland_expansion_ha_array = hb.as_array(luh_grassland_expansion_ha_path)
    luh_grassland_expansion_ha_array = luh_grassland_expansion_ha_array[:, 0:-1]

    luh_urban_expansion_ha_array = hb.as_array(luh_urban_expansion_ha_path)
    luh_urban_expansion_ha_array = luh_urban_expansion_ha_array[:, 0:-1]

    ## Load  cell-hectare conversion tifs.
    ha_per_cell_fine = hb.as_array(ha_per_cell_fine_path)[:, 0:-90]
    ha_per_cell_coarse = hb.as_array(ha_per_cell_coarse_path)[:, 0:-1]

    ## Load carbon fine

    carbon_per_ha_fine = hb.as_array(carbon_per_ha_fine_path)

    ## Convert to per-cell
    carbon_per_cell_fine = carbon_per_ha_fine * ha_per_cell_fine


    ## Aggregate carbon PER CELL to coarse resolution
    upscale_factor = int(coarse_resolution_arcseconds / fine_resolution_arcseconds)
    carbon_per_cell_upscaled = hb.upscale_retaining_sum(carbon_per_cell_fine.astype(np.float64), upscale_factor)

    carbon_per_ha_upscaled = carbon_per_cell_upscaled / ha_per_cell_coarse

    nat_to_ag_conversion_loss =  1 - 5.0 / (69.0) # Comes from the ratio of forested to ag land in carbon zone 618 following Ruesch and Gibbs 2008.
    nat_to_grassland_conversion_loss =  1 - 6.0 / (69.0) # Comes from the ratio of forested to ag land in carbon zone 618 following Ruesch and Gibbs 2008.
    nat_to_urban_conversion_loss =  1 - 0.0 / (69.0) # Comes from the ratio of forested to ag land in carbon zone 618 following Ruesch and Gibbs 2008.

    carbon_loss_from_ag_per_cell = nat_to_ag_conversion_loss * carbon_per_cell_upscaled * (luh_ag_expansion_ha_array / ha_per_cell_coarse)
    carbon_loss_from_grassland_per_cell = nat_to_grassland_conversion_loss * carbon_per_cell_upscaled * (luh_grassland_expansion_ha_array / ha_per_cell_coarse)



    carbon_loss_from_urban_per_cell = nat_to_urban_conversion_loss * carbon_per_cell_upscaled * (luh_urban_expansion_ha_array / ha_per_cell_coarse)

    # Hack to make just urb crop
    carbon_loss_from_grassland_per_cell = carbon_loss_from_grassland_per_cell * 0.0
    carbon_loss_from_urban_per_cell = carbon_loss_from_urban_per_cell * 0.0

    carbon_per_cell_after_loss = carbon_per_cell_upscaled - carbon_loss_from_ag_per_cell - carbon_loss_from_grassland_per_cell - carbon_loss_from_urban_per_cell


    return carbon_per_cell_after_loss, carbon_per_ha_upscaled, carbon_per_cell_fine


def assign_defaults_from_model_spec(input_object, model_spec_dict):

    # Next version will be replaced by seals_model_spec version.

    for k, v in model_spec_dict.items():
        if not hasattr(input_object, k):
            setattr(input_object, k, v)


def assign_df_row_to_object_attributes(input_object, input_row):
    # Thin shim. The per-row value grammar (cat-ears, [list]/{dict} literals, path
    # detection, year/dimensions parsing, nan handling) is owned by hazelbean now and
    # is shared with gtappy and the vertical parser -- this eliminates the duplication
    # the old TODO complained about. See hb.assign_to_object. The SEALS-specific tail
    # below (model_spec defaults + seals_years override) stays here on purpose.
    hb.assign_row_to_object_attributes(input_object, input_row)

    model_spec = {}
    model_spec['regional_projections_input_path'] = ''
    assign_defaults_from_model_spec(input_object, model_spec)

    # If seals_years is set and this is a non-baseline scenario, override p.years with p.seals_years.
    # This lets SEALS iterate over a coarser year grid (e.g. MAgPIE's 5-year timesteps) while GTAP
    # tasks keep using annual p.years (GTAP uses gtappy_utils.assign_df_row_to_object_attributes,
    # not this SEALS version, so GTAP tasks are unaffected by this override).
    seals_years = getattr(input_object, 'seals_years', None)
    scenario_type = getattr(input_object, 'scenario_type', None)
    if (isinstance(seals_years, list) and len(seals_years) > 0
            and all(isinstance(y, int) for y in seals_years)
            and scenario_type is not None and str(scenario_type) != 'baseline'):
        input_object.years = seals_years

# The allocator options a scenarios CSV may set per row, with the values a row gets when its cell is blank or the column is absent.
# A historical_joint_rounding row without historical_proportional_smoothing takes PRIOR_SHARE_NUMERICS['alpha']; every other row leaves it blank.
ALLOCATION_OPTION_DEFAULTS = {'allocation_method': 'gridded', 'net_change_from_to_rule': None,
                              'whole_pixel_rounding_experimental': False, 'regional_targets_must_be_met': False,
                              'historical_transitions_source': None, 'historical_proportional_smoothing': None}
ALLOCATION_METHODS = ('gridded', 'net_change')
NET_CHANGE_FROM_TO_RULES = ('proportional', 'proportional_capacity', 'proportional_joint_rounding', 'historical_joint_rounding')
# Other spellings of the same method or rule. Each is replaced by its canonical value before p, a provenance file or a task sees it, so the
# spelling alone never changes a result or invalidates a cache.
ALLOCATION_METHOD_ALIASES = {'donor_to_recipient': 'net_change'}
# capacity: the donor-recipient split is adjusted to the pixels each pair can actually supply. joint_rounding: the pair counts are rounded to
# whole pixels together, keeping each donor's and each recipient's pixel total, before the capacity adjustment.
NET_CHANGE_FROM_TO_RULE_ALIASES = {'proportional_unadjusted': 'proportional',
                                   'proportional_repaired': 'proportional_capacity', 'proportional_group_adjusted': 'proportional_capacity',
                                   'proportional_controlled': 'proportional_joint_rounding',
                                   'controlled_proportional_repaired': 'proportional_joint_rounding',
                                   'historical_controlled': 'historical_joint_rounding', 'historical_repaired': 'historical_joint_rounding'}
HISTORICAL_TRANSITIONS_COLUMNS = ('src_id', 'dst_id', 'src_label', 'dst_label', 'gross_ha', 'window_start_year', 'window_end_year', 'source_label')
ALLOCATION_PROVENANCE_FILE_NAME = 'allocation_provenance.json'

def canonical_from_to_rule(rule):
    """The canonical name of a from-to rule given by its name or an alias. Anything else comes back unchanged, for the caller to refuse."""
    return NET_CHANGE_FROM_TO_RULE_ALIASES.get(rule, rule)

def _is_blank_option(value):
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    return isinstance(value, str) and value.strip().lower() in ('', 'nan', 'none')

def _parse_option_flag(name, value, where):
    """True or False from a bool, 0 or 1, or the strings true, false, 1 and 0 in any case. Anything else stops the run."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ('true', '1', '1.0', 'false', '0', '0.0'):
        return value.strip().lower() in ('true', '1', '1.0')
    raise NameError(name + where + ' must be True or False (or 1 or 0), not ' + repr(value) + '.')

def _choices(canonical, aliases):
    return ', '.join(canonical) + ' (or ' + ', '.join(name + ' for ' + aliases[name] for name in aliases) + ')'

def resolve_allocation_options(values, where=''):
    """Validate the allocator options, replace aliases by canonical values and fill blanks with their defaults.

    Args:
        values (dict): option name to raw value. A missing name, None, NaN or an empty string takes the default in ALLOCATION_OPTION_DEFAULTS.
        where (str): appended to error messages to say which scenario row or task the values came from.

    Returns:
        dict: every option in ALLOCATION_OPTION_DEFAULTS, canonical, with booleans as bool and the smoothing weight as float or None.

    Raises:
        NameError: an unknown method or from-to rule, a flag that is not true or false, net_change without a from-to rule, a history file or
            smoothing weight on any row that is not net_change with historical_joint_rounding, historical_joint_rounding without a history file, or a
            smoothing weight that is not a number in [0, 1].
    """
    options = {}
    for name, default in ALLOCATION_OPTION_DEFAULTS.items():
        value = values.get(name)
        options[name] = default if _is_blank_option(value) else value
    method = str(options['allocation_method']).strip()
    method = ALLOCATION_METHOD_ALIASES.get(method, method)
    if method not in ALLOCATION_METHODS:
        raise NameError('allocation_method' + where + ' must be one of ' + _choices(ALLOCATION_METHODS, ALLOCATION_METHOD_ALIASES) + ', not ' +
                        repr(options['allocation_method']) + '.')
    options['allocation_method'] = method
    if options['net_change_from_to_rule'] is not None:
        rule = canonical_from_to_rule(str(options['net_change_from_to_rule']).strip())
        if rule not in NET_CHANGE_FROM_TO_RULES:
            raise NameError('net_change_from_to_rule' + where + ' must be one of ' + _choices(NET_CHANGE_FROM_TO_RULES, NET_CHANGE_FROM_TO_RULE_ALIASES) +
                            ' or blank, not ' + repr(options['net_change_from_to_rule']) + '.')
        options['net_change_from_to_rule'] = rule
    for name in ('whole_pixel_rounding_experimental', 'regional_targets_must_be_met'):
        options[name] = _parse_option_flag(name, options[name], where)
    if method == 'net_change' and options['net_change_from_to_rule'] is None:
        raise NameError('allocation_method net_change' + where + ' needs net_change_from_to_rule, one of ' + ', '.join(NET_CHANGE_FROM_TO_RULES) +
                        '. The split of losses among gains has no default.')
    historical = method == 'net_change' and options['net_change_from_to_rule'] == 'historical_joint_rounding'
    path = options['historical_transitions_source']
    if historical and path is None:
        raise NameError('net_change_from_to_rule historical_joint_rounding' + where + ' needs historical_transitions_source, the CSV of gross historical '
                        'transitions it takes its shares from.')
    if path is not None and not historical:
        raise NameError('historical_transitions_source' + where + ' is used only by allocation_method net_change with net_change_from_to_rule '
                        'historical_joint_rounding. Leave it blank for this row, which would otherwise ignore it.')
    options['historical_transitions_source'] = None if path is None else str(path).strip()
    smoothing = options['historical_proportional_smoothing']
    if smoothing is not None:
        if not historical:
            raise NameError('historical_proportional_smoothing' + where + ' is used only by net_change_from_to_rule historical_joint_rounding. '
                            'Leave it blank for this row, which would otherwise ignore it.')
        try:
            if isinstance(smoothing, (bool, np.bool_)):
                raise ValueError
            smoothing = float(smoothing)
        except (TypeError, ValueError):
            raise NameError('historical_proportional_smoothing' + where + ' must be a number in [0, 1], not ' + repr(smoothing) + '.')
        if not (np.isfinite(smoothing) and 0.0 <= smoothing <= 1.0):
            raise NameError('historical_proportional_smoothing' + where + ' must be in [0, 1], not ' + repr(smoothing) + '. It is the weight of '
                            'the proportional shares: 0.05 keeps 95% of the historical shares, 1 gives proportional_joint_rounding.')
    elif historical:
        smoothing = float(PRIOR_SHARE_NUMERICS['alpha'])
    options['historical_proportional_smoothing'] = smoothing
    return options

def allocation_options(p, where=''):
    """The validated allocator options p carries now. Tasks read the options through this, never with bool() or getattr defaults of their own."""
    return resolve_allocation_options({name: getattr(p, name, None) for name in ALLOCATION_OPTION_DEFAULTS}, where)

def set_allocation_options(p, where=''):
    """Validate the options p carries, write the resolved values back onto p and return them."""
    options = allocation_options(p, where)
    for name, value in options.items():
        setattr(p, name, value)
    return options

def local_input_path(p, value):
    """The existing local file a path value names, or None. Never downloads.

    An absolute path must exist as given. A relative path is looked for, in this order, in the local directories p.get_path searches before
    any cloud bucket: cur_dir, intermediate_dir, input_dir, input_template_dir and base_data_dir.
    """
    if _is_blank_option(value):
        return None
    value = str(value).strip()
    if os.path.isabs(value):
        return os.path.normpath(value) if os.path.isfile(value) else None
    for name in ('cur_dir', 'intermediate_dir', 'input_dir', 'input_template_dir', 'base_data_dir'):
        directory = getattr(p, name, None)
        if directory and os.path.isfile(os.path.join(directory, value)):
            return os.path.normpath(os.path.join(directory, value))
    return None

def row_changing_classes(p, row, where=''):
    """The changing class ids and labels a scenarios row will run with, derived from its own correspondence files before any task runs.

    Each correspondence path is the row's own cell, or p's value when the row leaves it blank or the CSV has no such column. Both are resolved
    locally, and the classes come from set_class_indices_from_correspondences, the code set_derived_attributes runs.
    """
    import types
    dicts = {}
    for name in ('lulc_correspondence_path', 'coarse_correspondence_path'):
        value = row[name] if name in row.index and not _is_blank_option(row[name]) else getattr(p, name, None)
        path = local_input_path(p, value)
        if path is None:
            raise NameError(name + where + ' is needed to derive this row\'s changing classes before anything runs, but ' + repr(value)
                            + ' is not a local file. SEALS does not download it for this check.')
        dicts[name.replace('_path', '_dict')] = hb.utils.get_reclassification_dict_from_df(path, 'src_id', 'dst_id', 'src_label', 'dst_label')
    target = types.SimpleNamespace(**dicts)
    set_class_indices_from_correspondences(target)
    return [int(i) for i in target.changing_class_indices], [str(label) for label in target.changing_class_labels]

def scenario_baseline_year(p, row, where=''):
    """The observed base year a scenarios row starts from: the key_base_year of the baseline row its baseline_reference_label names, else its own.

    A history window must end by this year. It is never a later projection year, so no projected land cover can enter a history.
    """
    df = p.scenarios_df
    reference = row['baseline_reference_label'] if 'baseline_reference_label' in row.index else None
    source = row
    if not _is_blank_option(reference):
        matches = df[df['scenario_label'] == reference] if 'scenario_label' in df.columns else df.iloc[0:0]
        if len(matches) != 1 or str(matches.iloc[0].get('scenario_type', '')).strip() != 'baseline':
            raise NameError('baseline_reference_label' + where + ' must name exactly one baseline row, not ' + repr(reference) + '.')
        source = matches.iloc[0]
    value = source['key_base_year'] if 'key_base_year' in source.index else getattr(p, 'key_base_year', None)
    if isinstance(value, (list, tuple)):
        value = value[0] if len(value) else None
    if _is_blank_option(value):
        raise NameError('key_base_year' + where + ' is needed to check that the history window ends by the base year.')
    return int(float(str(value).split()[0]))

_HISTORICAL_TRANSITIONS_CACHE = {}

def read_historical_transitions(path, class_ids, class_labels, baseline_year, where=''):
    """Read and validate a historical transitions CSV and assemble it as the matrix historical_joint_rounding takes.

    The file is long format, utf-8 (with or without BOM), one row per source and destination class, with exactly the columns
    HISTORICAL_TRANSITIONS_COLUMNS. gross_ha are gross hectares, never netted against the reverse transition. Pairs not listed are 0. The
    window and source label must be the same on every row. A file is validated once per content hash, class list and base year.

    Args:
        path (str): local path of the CSV.
        class_ids (list): the run's changing class ids, in the order of the matrix.
        class_labels (list): their labels, which the file's labels must match.
        baseline_year (int): the observed base year. The window must end by it.
        where (str): appended to error messages.

    Returns:
        tuple: (n_classes, n_classes) float64 matrix, row class to column class, and a dict with the path, sha256, window, source label and the
            changing classes that give no hectares in the file (they fall back to proportional shares, and are logged).

    Raises:
        NameError: unknown or extra columns, an id that is not a changing class, a label that does not match its id, a duplicate pair, a
            diagonal row with hectares, hectares that are negative or not finite, a window that is not one pair of whole years with
            start < end <= baseline_year, or an empty source label.
    """
    import hashlib
    with open(path, 'rb') as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    key = (sha256, tuple(int(i) for i in class_ids), tuple(str(label) for label in class_labels), int(baseline_year))
    if key in _HISTORICAL_TRANSITIONS_CACHE:
        matrix, info = _HISTORICAL_TRANSITIONS_CACHE[key]
        return matrix.copy(), dict(info, path=path)
    where = where + ' (history file ' + str(path) + ')'
    df = pd.read_csv(path, encoding='utf-8-sig', dtype=str, keep_default_na=False)
    if set(df.columns) != set(HISTORICAL_TRANSITIONS_COLUMNS):
        raise NameError('The historical transitions file' + where + ' must have exactly the columns ' + ', '.join(HISTORICAL_TRANSITIONS_COLUMNS) +
                        ', not ' + ', '.join(df.columns) + '.')
    if len(df) == 0:
        raise NameError('The historical transitions file' + where + ' has no rows.')

    def whole_numbers(column):
        values = pd.to_numeric(df[column].str.strip(), errors='coerce').to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(values)) or np.any(values != np.round(values)):
            raise NameError(column + where + ' must be whole numbers on every row.')
        return values.astype(np.int64)

    src, dst = whole_numbers('src_id'), whole_numbers('dst_id')
    start_years, end_years = whole_numbers('window_start_year'), whole_numbers('window_end_year')
    gross = pd.to_numeric(df['gross_ha'].str.strip(), errors='coerce').to_numpy(dtype=np.float64)
    labels_by_id = {int(i): str(label) for i, label in zip(class_ids, class_labels)}
    for ids, labels, side in ((src, df['src_label'], 'src'), (dst, df['dst_label'], 'dst')):
        for i, label in zip(ids, labels.str.strip()):
            if int(i) not in labels_by_id:
                raise NameError(side + '_id ' + str(int(i)) + where + ' is not one of this run\'s changing classes ' + str(list(labels_by_id)) + '.')
            if label != labels_by_id[int(i)]:
                raise NameError(side + '_label ' + repr(label) + where + ' does not match class ' + str(int(i)) + ', which is ' +
                                repr(labels_by_id[int(i)]) + ' in this run\'s correspondence.')
    pairs = list(zip(src.tolist(), dst.tolist()))
    if len(set(pairs)) != len(pairs):
        raise NameError('The historical transitions file' + where + ' lists a source and destination pair more than once.')
    if not np.all(np.isfinite(gross)) or np.any(gross < 0):
        raise NameError('gross_ha' + where + ' must be a finite number >= 0 on every row.')
    if np.any((src == dst) & (gross != 0)):
        raise NameError('The historical transitions file' + where + ' gives hectares to a class staying the same class. Only transitions between '
                        'two classes are read.')
    if len(set(start_years.tolist())) != 1 or len(set(end_years.tolist())) != 1:
        raise NameError('window_start_year and window_end_year' + where + ' must be the same on every row: one file holds one window.')
    window_start, window_end = int(start_years[0]), int(end_years[0])
    if not window_start < window_end <= int(baseline_year):
        raise NameError('The history window ' + str(window_start) + '-' + str(window_end) + where + ' must satisfy start < end <= ' +
                        str(int(baseline_year)) + ', the observed base year, so no projected land cover enters the history.')
    source_labels = set(df['source_label'].str.strip())
    if len(source_labels) != 1 or '' in source_labels:
        raise NameError('source_label' + where + ' must be one nonempty label, the same on every row.')
    position = {int(i): k for k, i in enumerate(class_ids)}
    matrix = np.zeros((len(class_ids), len(class_ids)), dtype=np.float64)
    for (i, j), hectares in zip(pairs, gross):
        if i != j:
            matrix[position[i], position[j]] = hectares
    without = [int(i) for k, i in enumerate(class_ids) if matrix[k].sum() == 0]
    if without:
        hb.log('History file ' + str(path) + where + ' gives no hectares from classes ' + str(without) + '. Where they lose land they take '
               'proportional shares, and the allocation diagnostics list them in history_fallback_classes.')
    info = {'path': path, 'sha256': sha256, 'window_start_year': window_start, 'window_end_year': window_end, 'source_label': source_labels.pop(),
            'classes_without_history': without}
    _HISTORICAL_TRANSITIONS_CACHE[key] = (matrix, info)
    return matrix.copy(), dict(info)

def allocation_provenance(options, history_info=None):
    """The settings that decide what an allocation writes, as stored in allocation_provenance.json and compared before any map is reused.

    Only settings that act are recorded: the from-to rule and the whole-pixel flag only under net_change, the history only under
    historical_joint_rounding. The history is recorded by content hash, window and source label, so moving the file changes nothing.
    regional_targets_must_be_met is not recorded, because it only stops a run and never changes a map.
    """
    record = {'allocation_method': options['allocation_method']}
    if options['allocation_method'] == 'net_change':
        record['net_change_from_to_rule'] = options['net_change_from_to_rule']
        record['whole_pixel_rounding_experimental'] = bool(options['whole_pixel_rounding_experimental'])
        if options['net_change_from_to_rule'] == 'historical_joint_rounding':
            if history_info is None:
                raise NameError('historical_joint_rounding provenance needs the history file\'s information.')
            record['historical_proportional_smoothing'] = float(options['historical_proportional_smoothing'])
            record.update({'historical_transitions_sha256': history_info['sha256'], 'window_start_year': history_info['window_start_year'],
                           'window_end_year': history_info['window_end_year'], 'source_label': history_info['source_label']})
    return record

def uses_history(options):
    """True when resolved allocator options read a history file: net_change with historical_joint_rounding."""
    return options['allocation_method'] == 'net_change' and options['net_change_from_to_rule'] == 'historical_joint_rounding'

def historical_transitions_for(p, options):
    """The history matrix and its information for p's current scenario, or (None, None) when its rule takes no history.

    The window is checked against p.history_baseline_year, the base year of the baseline row the scenario refers to, which every task sets
    from the scenario's own row (scenario_baseline_year). It is the year check_scenario_allocation_options used, never the projection row's
    own key_base_year.
    """
    if not uses_history(options):
        return None, None
    path = local_input_path(p, options['historical_transitions_source'])
    if path is None:
        raise NameError('historical_transitions_source ' + repr(options['historical_transitions_source']) + ' is not a local file.')
    if getattr(p, 'history_baseline_year', None) is None:
        raise NameError('history_baseline_year is not set for ' + str(p.counterfactual_label) + '. Every task that reads a history sets it from '
                        'the scenario row with seals_utils.scenario_baseline_year.')
    return read_historical_transitions(path, p.changing_class_indices, p.changing_class_labels, int(p.history_baseline_year),
                                       ' for ' + str(p.counterfactual_label))

def check_allocation_provenance(p, year_dir, outputs_exist, where=''):
    """Before a task reuses or skips anything in year_dir, check that it was made with the settings p carries now, and record them if new.

    A recorded allocation_provenance.json must match. With no record: maps already there are reused only if p asks for the default allocator,
    exactly as SEALS always reused maps by file name, and nothing is recorded for them, since nothing shows what made them. Maps without a
    record are refused for any other settings. A year with no maps gets the record now, before its first map is written.

    Returns:
        dict: the current settings.
    """
    options = allocation_options(p, where)
    _, history_info = historical_transitions_for(p, options)
    current = allocation_provenance(options, history_info)
    path = os.path.join(year_dir, ALLOCATION_PROVENANCE_FILE_NAME)
    if hb.path_exists(path):
        with open(path, encoding='utf-8') as f:
            recorded = json.load(f)['settings']
        if recorded.get('net_change_from_to_rule') is not None:
            recorded['net_change_from_to_rule'] = canonical_from_to_rule(recorded['net_change_from_to_rule'])
        if recorded != current:
            raise NameError('The allocation outputs in ' + year_dir + where + ' were made with ' + json.dumps(recorded) + ', not the current ' +
                            json.dumps(current) + '. They are not reused. Use a fresh project root (run_mode full, or a new project_name), or '
                            'delete this scenario\'s allocation and stitched outputs.')
        return current
    if outputs_exist:
        if current == allocation_provenance(resolve_allocation_options({})):
            hb.log('Reusing allocation outputs in ' + year_dir + ' made before allocation provenance was recorded, for the default allocator, as '
                   'SEALS always reused them by file name.')
            return current
        raise NameError('The allocation outputs in ' + year_dir + where + ' have no ' + ALLOCATION_PROVENANCE_FILE_NAME + ', so nothing shows which '
                        'allocator made them, and the current settings ' + json.dumps(current) + ' are not the default. Use a fresh project root '
                        '(run_mode full, or a new project_name), or delete this scenario\'s allocation and stitched outputs.')
    os.makedirs(year_dir, exist_ok=True)
    record = {'settings': current, 'historical_transitions_source': None if history_info is None else history_info['path']}
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=1)
    return current

CLASS_SCHEME_COLUMNS = ('lulc_correspondence_path', 'coarse_correspondence_path')

def check_shared_class_scheme(p):
    """Refuse a scenarios CSV whose rows would run with different changing classes.

    Preprocessing, the coarse change rasters and the allocations iterator all use the classes set_derived_attributes derives from row 0's
    correspondence files, so every row must share them. Rows whose correspondence cells read the same as row 0's (a blank cell takes p's
    value) share them without any file being read. Otherwise each row's classes are derived from its own files, which must be local, and
    compared with row 0's. Different files that give the same classes are accepted."""
    df = p.scenarios_df
    if len(df) < 2:
        return
    def cell(row, name):
        value = row[name] if name in row.index and not _is_blank_option(row[name]) else getattr(p, name, None)
        return None if _is_blank_option(value) else str(value).strip().replace('\\', '/')
    rows = [row for _, row in df.iterrows()]
    first = tuple(cell(rows[0], name) for name in CLASS_SCHEME_COLUMNS)
    if all(tuple(cell(row, name) for name in CLASS_SCHEME_COLUMNS) == first for row in rows[1:]):
        return
    csv_name = str(getattr(p, 'scenario_definitions_path', 'the scenarios CSV'))
    reference = row_changing_classes(p, rows[0], ' in scenarios row 1 of ' + csv_name)
    for position, row in enumerate(rows[1:], start=2):
        where = ' in scenarios row ' + str(position) + ' of ' + csv_name
        classes = row_changing_classes(p, row, where)
        if classes != reference:
            raise NameError('Scenarios row ' + str(position) + ' of ' + csv_name + ' changes classes ' + str(classes[1]) + ' (ids ' + str(classes[0])
                            + '), but row 1 changes ' + str(reference[1]) + ' (ids ' + str(reference[0]) + '). Every task runs with row 1\'s '
                            'classes, so all rows of one scenarios CSV must share one class scheme. Use a separate scenarios CSV and project '
                            'for the other scheme.')

def check_scenario_allocation_options(p):
    """Validate the allocator options of every row of p.scenarios_df before anything runs.

    A column the CSV has is authoritative for every row, and a blank cell there takes the package default. An option the CSV has no
    column for takes the value p carries (the default, or what the run file set), the same for every row. A row that selects net_change
    must also give its from-to rule in the CSV: this runs inside initialize_project, before a run file could set one on p.

    A historical_joint_rounding row's history file is found locally (never downloaded) and validated against the changing classes of that row's
    own correspondence files and against its baseline row's base year. Two projection rows that write the same scenario directory must have
    the same allocation settings. calibration_allocation_method may only be blank or change_matrix."""
    if 'historical_transitions_path' in p.scenarios_df.columns:
        raise NameError(str(getattr(p, 'scenario_definitions_path', 'The scenarios CSV')) + ' has a historical_transitions_path column. Rename it '
                        'historical_transitions_source: the value is the local filepath of a history CSV, and a *_path column would be resolved '
                        'with p.get_path, which may look for it in the cloud bucket.')
    check_shared_class_scheme(p)
    columns = [name for name in ALLOCATION_OPTION_DEFAULTS if name in p.scenarios_df.columns]
    settings_by_directory = {}
    for position, (_, row) in enumerate(p.scenarios_df.iterrows()):
        values = {name: getattr(p, name, None) for name in ALLOCATION_OPTION_DEFAULTS if name not in columns}
        # The history path is read as written: hydrating it would let p.get_path look in a cloud bucket for a missing file.
        values.update({name: row[name] if name == 'historical_transitions_source' else hb.parse_attribute_value(p, name, row[name]) for name in columns})
        label = row['scenario_label'] if 'scenario_label' in row.index else row.get('counterfactual_label', '')
        where = ' in scenarios row ' + str(position + 1) + ' (' + str(label) + ') of ' + str(getattr(p, 'scenario_definitions_path', 'the scenarios CSV'))
        if ('allocation_method' in columns and 'net_change_from_to_rule' not in columns and not _is_blank_option(values['allocation_method'])
                and ALLOCATION_METHOD_ALIASES.get(str(values['allocation_method']).strip(), str(values['allocation_method']).strip()) == 'net_change'):
            raise NameError('allocation_method net_change' + where + ' needs a net_change_from_to_rule column in the same CSV, with ' +
                            ' or '.join(NET_CHANGE_FROM_TO_RULES) + ' in that row. A rule set on p after initialize_project is not read for a '
                            'method the CSV selects, and the split of losses among gains has no default.')
        options = resolve_allocation_options(values, where)
        history_info = None
        if options['allocation_method'] == 'net_change' and options['net_change_from_to_rule'] == 'historical_joint_rounding':
            path = local_input_path(p, options['historical_transitions_source'])
            if path is None:
                raise NameError('historical_transitions_source ' + repr(options['historical_transitions_source']) + where + ' is not a local file in '
                                'the project input directories or base_data. SEALS does not download history files.')
            class_ids, class_labels = row_changing_classes(p, row, where)
            _, history_info = read_historical_transitions(path, class_ids, class_labels, scenario_baseline_year(p, row, where), where)
        if str(row.get('scenario_type', '')).strip() != 'baseline':
            directory = tuple(str(row.get(name, '')) for name in ('exogenous_label', 'climate_label', 'model_label', 'counterfactual_label'))
            settings = allocation_provenance(options, history_info)
            if directory in settings_by_directory and settings_by_directory[directory][1] != settings:
                raise NameError('Scenarios rows ' + str(settings_by_directory[directory][0]) + ' and ' + str(position + 1) + ' of ' +
                                str(getattr(p, 'scenario_definitions_path', 'the scenarios CSV')) + ' write the same scenario directory ' +
                                '/'.join(directory) + ' with different allocation settings: ' + json.dumps(settings_by_directory[directory][1]) +
                                ' and ' + json.dumps(settings) + '. Give each its own counterfactual_label.')
            settings_by_directory.setdefault(directory, (position + 1, settings))

def set_class_indices_from_correspondences(target):
    """Set the class index and label lists set_derived_attributes derives from the two correspondence dicts already on target.

    target is p, or any object carrying lulc_correspondence_dict and coarse_correspondence_dict, so the scenario-CSV check can derive a
    row's changing classes exactly as the run will. The body is the block set_derived_attributes ran inline, unchanged."""
    ## Load the indices and labels from the COARSE correspondence. We need this go get waht calsses are changing.
    if target.coarse_correspondence_dict is not None:

        coarse_dst_ids = target.coarse_correspondence_dict['dst_ids']
        target.coarse_correspondence_class_indices = sorted([int(i) for i in coarse_dst_ids])

        coarse_dst_ids_to_labels = target.coarse_correspondence_dict['dst_ids_to_labels']
        target.coarse_correspondence_class_labels = [str(coarse_dst_ids_to_labels[i]) for i in target.coarse_correspondence_class_indices]


    if target.lulc_correspondence_dict is not None:
        lulc_dst_ids = target.lulc_correspondence_dict['dst_ids']
        target.lulc_correspondence_class_indices = sorted([int(i) for i in lulc_dst_ids])

        lulc_dst_ids_to_labels = target.lulc_correspondence_dict['dst_ids_to_labels']
        target.lulc_correspondence_class_labels = [str(lulc_dst_ids_to_labels[i]) for i in target.lulc_correspondence_class_indices]

    # Define the nonchanging class indices as anything in the lulc simplification classes that is not in the coarse simplification classes
    target.nonchanging_class_indices = [int(i) for i in target.lulc_correspondence_class_indices if i not in target.coarse_correspondence_class_indices] # These are the indices of classes THAT CANNOT EXPAND/CONTRACT

    # Classes a project wants protected beyond the non-changing ones: classes nothing may
    # expand onto even though they do have a coarse demand. Empty by default. The no-demand
    # classes are derived above; anything further is a scenario statement rather than a
    # property of the correspondences, so it has to be named. Urban is the standing example,
    # since it expands but built land is not un-built.

    target.changing_coarse_correspondence_class_indices = [int(i) for i in target.coarse_correspondence_class_indices if i not in target.nonchanging_class_indices] # These are the indices of classes THAT CAN EXPAND/CONTRACT
    target.changing_coarse_correspondence_class_labels = [str(target.coarse_correspondence_dict['dst_ids_to_labels'][i]) for i in target.changing_coarse_correspondence_class_indices if i not in target.nonchanging_class_indices]
    target.changing_lulc_correspondence_class_indices = [int(i) for i in target.lulc_correspondence_class_indices if i not in target.nonchanging_class_indices] # These are the indices of classes THAT CAN EXPAND/CONTRACT
    target.changing_lulc_correspondence_class_labels = [str(target.lulc_correspondence_dict['dst_ids_to_labels'][i]) for i in target.changing_lulc_correspondence_class_indices if i not in target.nonchanging_class_indices]

    # From the changing/nonchanging class sets as defined in the lulc correspondence AND the coarse correspondence.
    target.changing_class_indices = target.changing_coarse_correspondence_class_indices + [i for i in target.changing_lulc_correspondence_class_indices if i not in target.changing_coarse_correspondence_class_indices]
    target.changing_class_labels = target.changing_coarse_correspondence_class_labels + [i for i in target.changing_lulc_correspondence_class_labels if i not in target.changing_coarse_correspondence_class_labels]

    target.all_class_indices = target.coarse_correspondence_class_indices + [i for i in target.lulc_correspondence_class_indices if i not in target.coarse_correspondence_class_indices]
    target.all_class_labels = target.coarse_correspondence_class_labels + [i for i in target.lulc_correspondence_class_labels if i not in target.coarse_correspondence_class_labels]
    target.class_labels = target.all_class_labels

def set_derived_attributes(p):

    # Resolutions come from the fine and coarse maps
    p.fine_resolution = hb.get_cell_size_from_path(p.base_year_lulc_path)
    p.fine_resolution_arcseconds = hb.pyramid_compatible_resolution_to_arcseconds[p.fine_resolution]
    
    # Check for explicit coarse resolution from scenarios.csv column.
    # Regional (non-global) NetCDFs need this because auto-detection assumes
    # global extent (180/num_lat_cells) and computes wrong values.
    explicit_coarse_resolution = getattr(p, 'coarse_resolution_arcseconds', None)
    if explicit_coarse_resolution is not None:
        p.coarse_resolution_arcseconds = float(explicit_coarse_resolution)
        p.coarse_resolution = hb.pyramid_compatible_resolutions[p.coarse_resolution_arcseconds]
    elif hb.path_exists(p.coarse_projections_input_path):
        p.coarse_resolution = hb.get_cell_size_from_path(p.coarse_projections_input_path)
        p.coarse_resolution_arcseconds = hb.pyramid_compatible_resolution_to_arcseconds[p.coarse_resolution]
    else:
        p.coarse_resolution_arcseconds = float(p.coarse_projections_input_path)
        p.coarse_resolution = hb.pyramid_compatible_resolutions[p.coarse_resolution_arcseconds]

    p.fine_resolution_degrees = hb.pyramid_compatible_resolutions[p.fine_resolution_arcseconds]
    p.coarse_resolution_degrees = hb.pyramid_compatible_resolutions[p.coarse_resolution_arcseconds]
    p.fine_resolution = p.fine_resolution_degrees
    p.coarse_resolution = p.coarse_resolution_degrees



    # Set the derived-attributes too whenever the core attributes are set
    p.lulc_correspondence_path = p.get_path(p.lulc_correspondence_path)
    # p.lulc_correspondence_path = hb.get_first_extant_path(p.lulc_correspondence_path, [p.input_dir, p.base_data_dir])
    p.lulc_correspondence_dict = hb.utils.get_reclassification_dict_from_df(p.lulc_correspondence_path, 'src_id', 'dst_id', 'src_label', 'dst_label')


    p.coarse_correspondence_path = p.get_path(p.coarse_correspondence_path)
    # p.coarse_correspondence_path = hb.get_first_extant_path(p.coarse_correspondence_path, [p.input_dir, p.base_data_dir])
    p.coarse_correspondence_dict = hb.utils.get_reclassification_dict_from_df(p.coarse_correspondence_path, 'src_id', 'dst_id', 'src_label', 'dst_label')

    set_class_indices_from_correspondences(p)

    # Check if processing_resolution exists
    if not hasattr(p, 'processing_resolution'):
        p.processing_resolution = 1.0

    p.processing_resolution_arcseconds = p.processing_resolution * 3600.0 # MUST BE FLOAT

def generate_scenarios_csv_and_put_in_input_dir(p):
    # In the event that the scenarios csv was not set, this currently wouldn't yet be a scenarios_df
    # Yet, I still want to be able to iterate over it. So thus, I need to GENERATE the scenarios_df from the project_flow
    # attributes
    list_of_attributes_to_write = [

        'scenario_label',
        'scenario_type',
        'aoi',
        'exogenous_label',
        'climate_label',
        'model_label',
        'counterfactual_label',
        'years',
        'baseline_reference_label',
        'base_years',
        'key_base_year',
        'comparison_counterfactual_labels',
        'time_dim_adjustment',
        'coarse_projections_input_path',
        'lulc_src_label',
        'lulc_simplification_label',
        'lulc_correspondence_path',
        'coarse_src_label',
        'coarse_simplification_label',
        'coarse_correspondence_path',
        'lc_class_varname',
        'dimensions',
        'calibration_parameters_source',
        'base_year_lulc_path',
    ]


    data = {i: [] for i in list_of_attributes_to_write}

    # Add a baseline row. For the next scenario specific row it will actually take from the p attributes
    # however for the baseline row we have to override a few things (like setting years to the base years)
    data['scenario_label'].append('baseline_' + p.model_label)
    data['scenario_type'].append('baseline')
    data['aoi'].append(p.aoi)
    data['exogenous_label'].append('baseline')
    data['climate_label'].append(''	)
    data['model_label'].append(p.model_label)
    data['counterfactual_label'].append('')
    data['years'].append(' '.join([str(int(i)) for i in p.base_years]))
    data['baseline_reference_label'].append('' )
    data['base_years'].append(' '.join([str(int(i)) for i in p.base_years]))
    data['key_base_year'].append(p.key_base_year)
    data['comparison_counterfactual_labels'].append('')
    data['time_dim_adjustment'].append('add2015')
    data['coarse_projections_input_path'].append(p.coarse_projections_input_path)
    data['lulc_src_label'].append('esa')
    data['lulc_simplification_label'].append('seals7')
    data['lulc_correspondence_path'].append('seals/default_inputs/esa_seals7_correspondence.csv')
    data['coarse_src_label'].append('luh2-14')
    data['coarse_simplification_label'].append('seals7')
    data['coarse_correspondence_path'].append('seals/default_inputs/luh2-14_seals7_correspondence.csv')
    data['lc_class_varname'].append('all_variables')
    data['dimensions'].append('time')
    data['calibration_parameters_source'].append('seals/default_inputs/default_global_coefficients.csv')
    data['base_year_lulc_path'].append(p.base_year_lulc_path)


    # Add non baseline. Now that the baseline was added, we can now just iterate over the existing attributes
    for i in list_of_attributes_to_write:
        current_attribute = getattr(p, i)
        if type(current_attribute) is str:
            if current_attribute.startswith('['):
                current_attribute = ' '.join(list(current_attribute))
            elif os.path.isabs(current_attribute):
                current_attribute = hb.path_split_at_dir(current_attribute, os.path.split(p.base_data_dir)[1])[2].replace('\\\\', '\\').replace('\\', '/') # NOTE Awkward hack of assuming there is only 1 dir with the same name as base_data_dir

        elif type(current_attribute) is list:
            current_attribute = ' '.join([str(i) for i in current_attribute])

        data[i].append(current_attribute)

    p.scenarios_df = pd.DataFrame(data=data, columns=list_of_attributes_to_write)

    hb.create_directories(p.scenario_definitions_path)
    p.scenarios_df.to_csv(p.scenario_definitions_path, index=False)



def set_attributes_to_default(p):
    # Set all ProjectFlow attributes to SEALS default.
    # This is used if the user has never run something before, and therefore doesn't
    # have a scenario_definitions.csv in their input dir.
    # This function will set the attributes, and can be paired with
    # generate_scenarios_csv_and_put_in_input_dir to write the file.

    ###--- SET DEFAULTS ---###

    # String that uniquely identifies the scenario. Will be referenced by other scenarios for comparison.
    p.scenario_label = 'ssp2_rcp45_luh2-globio_bau'

    # Scenario type determines if it is historical (baseline) or future (anything else) as well
    # as what the scenario should be compared against. I.e., Policy minus BAU.
    p.scenario_type = 'bau'

    # Sets the area of interest. If set as a country-ISO3 code, all data will be generated based
    # that countries boundaries (as defined in the base data). Other options include setting it to
    # 'global' or a specific shapefile, or iso3 code. Good small examples include RWA, BTN
    p.aoi = 'RWA'

    # Exogenous label references some set of exogenous drivers like population, TFP growth, LUH2 pattern, SSP database etc
    p.exogenous_label = 'ssp2'

    # One of the climate RCPs
    p.climate_label = 'rcp45'

    # Indicator of which model led to the coarse projection
    p.model_label = 'luh2-message'

    # AKA policy scenario, or a label of something that you have tweaked to assess it's efficacy
    p.counterfactual_label = 'bau'

    # If is not a baseline scenario, these are years into the future. Duplicate the base_year variable below if it is a base year
    # From the csv, this is a space-separated list.
    p.years = [2100]

    # For calculating difference from base year, this references which baseline (must be consistent due to different
    # models having different depictions of the base year)
    p.baseline_reference_label = 'baseline_luh2-message'

    # Which year in the observed data constitutes the base year. There may be multiple if, for instance, you
    # want to use seals to downscale model outputs that update a base year to a more recent year base year
    # which would now be based on model results but is for an existing year. Paper Idea: Do this for validation.
    p.base_years = [2017]

    # Even with multiple years, we will designate one as the key base year, which will be used e.g.
    # for determining the resolution, extent, projection and other attributes of the fine resolution
    # lulc data. It must refer to a year that has observed LULC data to load.
    p.key_base_year = 2017


    # If set to one of the other policies, like BAU, this will indicate which scenario to compare the performance
    # of this scenario to. The tag 'no_policy' indicates that it should not be compared to anything.
    p.comparison_counterfactual_labels = 'no_policy'

    # Path to the coarse land-use change data. SEALS supports 2 types: a netcdf directory of geotiffs following
    # the documented structure.
    p.coarse_projections_input_path = "luh2/raw_data/rcp45_ssp2/multiple-states_input4mips_landstate_scenariomip_uofmd-message-ssp245-2-1-f_gn_2015-2100.nc"
    # p.coarse_projections_input_path = 'luh2/raw_data/rcp26_ssp1/multiple-states_input4mips_landstate_scenariomip_uofmd-image-ssp126-2-1-f_gn_2015-2100.nc'

    # Label of the LULC data being reclassified into the simplified form.
    p.lulc_src_label = 'esa'

    # Label of the new LULC simplified classification
    p.lulc_simplification_label = 'seals7'

    # Path to a csv that will map the a many-to-one reclassification of
    # the src LULC map to a simplified version
    # includes at least src_id, dst_id, src_label, dst_label
    p.lulc_correspondence_path = 'seals/default_inputs/esa_seals7_correspondence.csv'

    # Label of the coarse LUC data that will be reclassified and downscaled
    p.coarse_src_label = 'luh2-14'

    # Label of the new coarse LUC data
    p.coarse_simplification_label = 'seals7'

    # Path to a csv that includes at least src_id, dst_id, src_label, dst_label
    p.coarse_correspondence_path = 'seals/default_inputs/luh2-14_seals7_correspondence.csv'

    # Often NetCDF files can have the time dimension in something other than just the year. This string allows
    # for doing operations on the time dimension to match what is desired. e.g., multiply5 add2015
    p.time_dim_adjustment = 'add2015'

    # Because different NetCDF files have different arrangements (e.g. time is in the dimension
    # versus LU_class is in the dimension), this option allows you to specify where in the input
    # NC the information is. If 'all_variables', assumes the LU classes will be the different variables named
    # otherwise it can be a subset of variables, otherwise, if it is a named variable, e.g. LC_area_share
    # then assume that the lc_class variable is stored in the last-listed dimension (see p.dimensions)
    p.lc_class_varname = 'all_variables'

    # Lists which dimensions are stored in the netcdf in addition to lat and lon. Ideally
    # this is just time but sometimes there are more.  # From the csv, this is a space-separated list.
    p.dimensions = 'time'

    # # To speed up processing, select which classes you know won't change. For default seals7, this is
    # # the urban classes, the water classes, and the bare land class.
    # p.nonchanging_class_indices = [0, 6, 7]

    # Path to a csv which contains all of the pretrained regressor variables. Can also
    # be 'from_calibration' indicating that this run will actually create the calibration``
    # or it can be from a tile-designated file of location-specific regressor variables.
    p.calibration_parameters_source = 'seals/default_inputs/default_global_coefficients.csv'

    # Some data, set to default inputs here, are required to make the model run becayse they determine which classes, which resolutions, ...
    p.key_base_year_lulc_simplified_path = os.path.join('lulc', p.lulc_src_label, p.lulc_simplification_label, 'lulc_' + p.lulc_src_label + '_' + p.lulc_simplification_label + '_' + str(p.key_base_year) + '.tif')
    p.key_base_year_lulc_src_path = os.path.join('lulc', p.lulc_src_label, 'lulc_' + p.lulc_src_label  + '_' + str(p.key_base_year) + '.tif')

    # For convenience, set a synonym for the key_base_year_lulc_simplified_path
    p.base_year_lulc_path = p.key_base_year_lulc_src_path


# TODOO Figure out where is best to store these. For the latest gtap-invest version, I put them in utils as well, but not sure that makese sense
def set_attributes_to_dynamic_default(p):
    # Set all ProjectFlow attributes to SEALS default.
    # This is used if the user has never run something before, and therefore doesn't
    # have a scenario_definitions.csv in their input dir.
    # This function will set the attributes, and can be paired with
    # generate_scenarios_csv_and_put_in_input_dir to write the file.

    ###--- SET DEFAULTS ---###

    # String that uniquely identifies the scenario. Will be referenced by other scenarios for comparison.
    p.scenario_label = 'ssp2_rcp45_luh2-globio_bau'

    # Scenario type determines if it is historical (baseline) or future (anything else) as well
    # as what the scenario should be compared against. I.e., Policy minus BAU.
    p.scenario_type = 'bau'

    # Sets the area of interest. If set as a country-ISO3 code, all data will be generated based
    # that countries boundaries (as defined in the base data). Other options include setting it to
    # 'global' or a specific shapefile, or iso3 code. Good small examples include RWA, BTN
    p.aoi = 'RWA'

    # Exogenous label references some set of exogenous drivers like population, TFP growth, LUH2 pattern, SSP database etc
    p.exogenous_label = 'ssp2'

    # One of the climate RCPs
    p.climate_label = 'rcp45'

    # Indicator of which model led to the coarse projection
    p.model_label = 'luh2-message'

    # AKA policy scenario, or a label of something that you have tweaked to assess it's efficacy
    p.counterfactual_label = 'bau'

    # If is not a baseline scenario, these are years into the future. Duplicate the base_year variable below if it is a base year
    # From the csv, this is a space-separated list.
    p.years = [2045, 2075]

    # For calculating difference from base year, this references which baseline (must be consistent due to different
    # models having different depictions of the base year)
    p.baseline_reference_label = 'baseline_luh2-message'

    # Which year in the observed data constitutes the base year. There may be multiple if, for instance, you
    # want to use seals to downscale model outputs that update a base year to a more recent year base year
    # which would now be based on model results but is for an existing year. Paper Idea: Do this for validation.
    p.base_years = [2017]

    # Even with multiple years, we will designate one as the key base year, which will be used e.g.
    # for determining the resolution, extent, projection and other attributes of the fine resolution
    # lulc data. It must refer to a year that has observed LULC data to load.
    p.key_base_year = 2017


    # If set to one of the other policies, like BAU, this will indicate which scenario to compare the performance
    # of this scenario to. The tag 'no_policy' indicates that it should not be compared to anything.
    p.comparison_counterfactual_labels = 'no_policy'

    # Path to the coarse land-use change data. SEALS supports 2 types: a netcdf directory of geotiffs following
    # the documented structure.
    p.coarse_projections_input_path = "luh2/raw_data/rcp45_ssp2/multiple-states_input4mips_landstate_scenariomip_uofmd-message-ssp245-2-1-f_gn_2015-2100.nc"
    # p.coarse_projections_input_path = 'luh2/raw_data/rcp26_ssp1/multiple-states_input4mips_landstate_scenariomip_uofmd-image-ssp126-2-1-f_gn_2015-2100.nc'

    # Label of the LULC data being reclassified into the simplified form.
    p.lulc_src_label = 'esa'

    # Label of the new LULC simplified classification
    p.lulc_simplification_label = 'seals7'

    # Path to a csv that will map the a many-to-one reclassification of
    # the src LULC map to a simplified version
    # includes at least src_id, dst_id, src_label, dst_label
    p.lulc_correspondence_path = 'seals/default_inputs/esa_seals7_correspondence.csv'

    # Label of the coarse LUC data that will be reclassified and downscaled
    p.coarse_src_label = 'luh2-14'

    # Label of the new coarse LUC data
    p.coarse_simplification_label = 'seals7'

    # Path to a csv that includes at least src_id, dst_id, src_label, dst_label
    p.coarse_correspondence_path = 'seals/default_inputs/luh2-14_seals7_correspondence.csv'

    # Often NetCDF files can have the time dimension in something other than just the year. This string allows
    # for doing operations on the time dimension to match what is desired. e.g., multiply5 add2015
    p.time_dim_adjustment = 'add2015'

    # Because different NetCDF files have different arrangements (e.g. time is in the dimension
    # versus LU_class is in the dimension), this option allows you to specify where in the input
    # NC the information is. If 'all_variables', assumes the LU classes will be the different variables named
    # otherwise it can be a subset of variables, otherwise, if it is a named variable, e.g. LC_area_share
    # then assume that the lc_class variable is stored in the last-listed dimension (see p.dimensions)
    p.lc_class_varname = 'all_variables'

    # Lists which dimensions are stored in the netcdf in addition to lat and lon. Ideally
    # this is just time but sometimes there are more.  # From the csv, this is a space-separated list.
    p.dimensions = 'time'

    # # To speed up processing, select which classes you know won't change. For default seals7, this is
    # # the urban classes, the water classes, and the bare land class.
    # p.nonchanging_class_indices = [0, 6, 7]

    # Path to a csv which contains all of the pretrained regressor variables. Can also
    # be 'from_calibration' indicating that this run will actually create the calibration``
    # or it can be from a tile-designated file of location-specific regressor variables.
    p.calibration_parameters_source = 'seals/default_inputs/default_global_coefficients.csv'

    # Some data, set to default inputs here, are required to make the model run becayse they determine which classes, which resolutions, ...
    p.key_base_year_lulc_simplified_path = os.path.join('lulc', p.lulc_src_label, p.lulc_simplification_label, 'lulc_' + p.lulc_src_label + '_' + p.lulc_simplification_label + '_' + str(p.key_base_year) + '.tif')
    p.key_base_year_lulc_src_path = os.path.join('lulc', p.lulc_src_label, 'lulc_' + p.lulc_src_label  + '_' + str(p.key_base_year) + '.tif')

    # For convenience, set a synonym for the key_base_year_lulc_simplified_path
    p.base_year_lulc_path = p.key_base_year_lulc_src_path


def set_attributes_to_dynamic_default_with_different_inputs(p):
    # Set all ProjectFlow attributes to SEALS default.
    # This is used if the user has never run something before, and therefore doesn't
    # have a scenario_definitions.csv in their input dir.
    # This function will set the attributes, and can be paired with
    # generate_scenarios_csv_and_put_in_input_dir to write the file.

    ###--- SET DEFAULTS ---###

    # String that uniquely identifies the scenario. Will be referenced by other scenarios for comparison.
    p.scenario_label = 'ssp2_rcp45_luh2-globio_bau'

    # Scenario type determines if it is historical (baseline) or future (anything else) as well
    # as what the scenario should be compared against. I.e., Policy minus BAU.
    p.scenario_type = 'bau'

    # Sets the area of interest. If set as a country-ISO3 code, all data will be generated based
    # that countries boundaries (as defined in the base data). Other options include setting it to
    # 'global' or a specific shapefile, or iso3 code. Good small examples include RWA, BTN
    p.aoi = 'RWA'

    # Exogenous label references some set of exogenous drivers like population, TFP growth, LUH2 pattern, SSP database etc
    p.exogenous_label = 'ssp2'

    # One of the climate RCPs
    p.climate_label = 'rcp45'

    # Indicator of which model led to the coarse projection
    p.model_label = 'luh2-message'

    # AKA policy scenario, or a label of something that you have tweaked to assess it's efficacy
    p.counterfactual_label = 'bau'

    # If is not a baseline scenario, these are years into the future. Duplicate the base_year variable below if it is a base year
    # From the csv, this is a space-separated list.
    p.years = [2045, 2075]

    # For calculating difference from base year, this references which baseline (must be consistent due to different
    # models having different depictions of the base year)
    p.baseline_reference_label = 'baseline_luh2-message'

    # Which year in the observed data constitutes the base year. There may be multiple if, for instance, you
    # want to use seals to downscale model outputs that update a base year to a more recent year base year
    # which would now be based on model results but is for an existing year. Paper Idea: Do this for validation.
    p.base_years = [2015, 2017]

    # Even with multiple years, we will designate one as the key base year, which will be used e.g.
    # for determining the resolution, extent, projection and other attributes of the fine resolution
    # lulc data. It must refer to a year that has observed LULC data to load.
    p.key_base_year = 2017


    # If set to one of the other policies, like BAU, this will indicate which scenario to compare the performance
    # of this scenario to. The tag 'no_policy' indicates that it should not be compared to anything.
    p.comparison_counterfactual_labels = 'no_policy'

    # Path to the coarse land-use change data. SEALS supports 2 types: a netcdf directory of geotiffs following
    # the documented structure.
    p.coarse_projections_input_path = "luh2/raw_data/rcp45_ssp2/multiple-states_input4mips_landstate_scenariomip_uofmd-message-ssp245-2-1-f_gn_2015-2100.nc"
    # p.coarse_projections_input_path = 'luh2/raw_data/rcp26_ssp1/multiple-states_input4mips_landstate_scenariomip_uofmd-image-ssp126-2-1-f_gn_2015-2100.nc'

    # Label of the LULC data being reclassified into the simplified form.
    p.lulc_src_label = 'esa'

    # Label of the new LULC simplified classification
    p.lulc_simplification_label = 'seals7'

    # Path to a csv that will map the a many-to-one reclassification of
    # the src LULC map to a simplified version
    # includes at least src_id, dst_id, src_label, dst_label
    p.lulc_correspondence_path = 'seals/default_inputs/esa_seals7_correspondence.csv'

    # Label of the coarse LUC data that will be reclassified and downscaled
    p.coarse_src_label = 'luh2-14'

    # Label of the new coarse LUC data
    p.coarse_simplification_label = 'seals7'

    # Path to a csv that includes at least src_id, dst_id, src_label, dst_label
    p.coarse_correspondence_path = 'seals/default_inputs/luh2-14_seals7_correspondence.csv'

    # Often NetCDF files can have the time dimension in something other than just the year. This string allows
    # for doing operations on the time dimension to match what is desired. e.g., multiply5 add2015
    p.time_dim_adjustment = 'add2015'

    # Because different NetCDF files have different arrangements (e.g. time is in the dimension
    # versus LU_class is in the dimension), this option allows you to specify where in the input
    # NC the information is. If 'all_variables', assumes the LU classes will be the different variables named
    # otherwise it can be a subset of variables, otherwise, if it is a named variable, e.g. LC_area_share
    # then assume that the lc_class variable is stored in the last-listed dimension (see p.dimensions)
    p.lc_class_varname = 'all_variables'

    # Lists which dimensions are stored in the netcdf in addition to lat and lon. Ideally
    # this is just time but sometimes there are more.  # From the csv, this is a space-separated list.
    p.dimensions = 'time'

    # # To speed up processing, select which classes you know won't change. For default seals7, this is
    # # the urban classes, the water classes, and the bare land class.
    # p.nonchanging_class_indices = [0, 6, 7]

    # Path to a csv which contains all of the pretrained regressor variables. Can also
    # be 'from_calibration' indicating that this run will actually create the calibration``
    # or it can be from a tile-designated file of location-specific regressor variables.
    p.calibration_parameters_source = 'seals/default_inputs/default_global_coefficients.csv'

    # Some data, set to default inputs here, are required to make the model run becayse they determine which classes, which resolutions, ...
    p.key_base_year_lulc_simplified_path = os.path.join('lulc', p.lulc_src_label, p.lulc_simplification_label, 'lulc_' + p.lulc_src_label + '_' + p.lulc_simplification_label + '_' + str(p.key_base_year) + '.tif')
    p.key_base_year_lulc_src_path = os.path.join('lulc', p.lulc_src_label, 'lulc_' + p.lulc_src_label  + '_' + str(p.key_base_year) + '.tif')

    # For convenience, set a synonym for the key_base_year_lulc_simplified_path
    p.base_year_lulc_path = p.key_base_year_lulc_src_path



def set_attributes_to_dynamic_many_year_default(p):
    # Set all ProjectFlow attributes to SEALS default.
    # This is used if the user has never run something before, and therefore doesn't
    # have a scenario_definitions.csv in their input dir.
    # This function will set the attributes, and can be paired with
    # generate_scenarios_csv_and_put_in_input_dir to write the file.

    ###--- SET DEFAULTS ---###

    # String that uniquely identifies the scenario. Will be referenced by other scenarios for comparison.
    p.scenario_label = 'ssp2_rcp45_luh2-globio_bau'

    # Scenario type determines if it is historical (baseline) or future (anything else) as well
    # as what the scenario should be compared against. I.e., Policy minus BAU.
    p.scenario_type = 'bau'

    # Sets the area of interest. If set as a country-ISO3 code, all data will be generated based
    # that countries boundaries (as defined in the base data). Other options include setting it to
    # 'global' or a specific shapefile, or iso3 code. Good small examples include RWA, BTN
    p.aoi = 'RWA'

    # Exogenous label references some set of exogenous drivers like population, TFP growth, LUH2 pattern, SSP database etc
    p.exogenous_label = 'ssp2'

    # One of the climate RCPs
    p.climate_label = 'rcp45'

    # Indicator of which model led to the coarse projection
    p.model_label = 'luh2-message'

    # AKA policy scenario, or a label of something that you have tweaked to assess it's efficacy
    p.counterfactual_label = 'bau'

    # If is not a baseline scenario, these are years into the future. Duplicate the base_year variable below if it is a base year
    # From the csv, this is a space-separated list.
    p.years = [2020, 2025, 2030, 2035, 2040, 2045, 2050, 2055, 2060, 2065, 2070, 2075, 2080, 2085, 2090, 2095, 2100]

    # For calculating difference from base year, this references which baseline (must be consistent due to different
    # models having different depictions of the base year)
    p.baseline_reference_label = 'baseline_luh2-message'

    # Which year in the observed data constitutes the base year. There may be multiple if, for instance, you
    # want to use seals to downscale model outputs that update a base year to a more recent year base year
    # which would now be based on model results but is for an existing year. Paper Idea: Do this for validation.
    p.base_years = [2015, 2017]

    # Even with multiple years, we will designate one as the key base year, which will be used e.g.
    # for determining the resolution, extent, projection and other attributes of the fine resolution
    # lulc data. It must refer to a year that has observed LULC data to load.
    p.key_base_year = 2017


    # If set to one of the other policies, like BAU, this will indicate which scenario to compare the performance
    # of this scenario to. The tag 'no_policy' indicates that it should not be compared to anything.
    p.comparison_counterfactual_labels = 'no_policy'

    # Path to the coarse land-use change data. SEALS supports 2 types: a netcdf directory of geotiffs following
    # the documented structure.
    p.coarse_projections_input_path = "luh2/raw_data/rcp45_ssp2/multiple-states_input4mips_landstate_scenariomip_uofmd-message-ssp245-2-1-f_gn_2015-2100.nc"
    # p.coarse_projections_input_path = 'luh2/raw_data/rcp26_ssp1/multiple-states_input4mips_landstate_scenariomip_uofmd-image-ssp126-2-1-f_gn_2015-2100.nc'

    # Label of the LULC data being reclassified into the simplified form.
    p.lulc_src_label = 'esa'

    # Label of the new LULC simplified classification
    p.lulc_simplification_label = 'seals7'

    # Path to a csv that will map the a many-to-one reclassification of
    # the src LULC map to a simplified version
    # includes at least src_id, dst_id, src_label, dst_label
    p.lulc_correspondence_path = 'seals/default_inputs/esa_seals7_correspondence.csv'

    # Label of the coarse LUC data that will be reclassified and downscaled
    p.coarse_src_label = 'luh2-14'

    # Label of the new coarse LUC data
    p.coarse_simplification_label = 'seals7'

    # Path to a csv that includes at least src_id, dst_id, src_label, dst_label
    p.coarse_correspondence_path = 'seals/default_inputs/luh2-14_seals7_correspondence.csv'

    # Often NetCDF files can have the time dimension in something other than just the year. This string allows
    # for doing operations on the time dimension to match what is desired. e.g., multiply5 add2015
    p.time_dim_adjustment = 'add2015'

    # Because different NetCDF files have different arrangements (e.g. time is in the dimension
    # versus LU_class is in the dimension), this option allows you to specify where in the input
    # NC the information is. If 'all_variables', assumes the LU classes will be the different variables named
    # otherwise it can be a subset of variables, otherwise, if it is a named variable, e.g. LC_area_share
    # then assume that the lc_class variable is stored in the last-listed dimension (see p.dimensions)
    p.lc_class_varname = 'all_variables'

    # Lists which dimensions are stored in the netcdf in addition to lat and lon. Ideally
    # this is just time but sometimes there are more.  # From the csv, this is a space-separated list.
    p.dimensions = 'time'

    # # To speed up processing, select which classes you know won't change. For default seals7, this is
    # # the urban classes, the water classes, and the bare land class.
    # p.nonchanging_class_indices = [0, 6, 7]

    # Path to a csv which contains all of the pretrained regressor variables. Can also
    # be 'from_calibration' indicating that this run will actually create the calibration``
    # or it can be from a tile-designated file of location-specific regressor variables.
    p.calibration_parameters_source = 'seals/default_inputs/default_global_coefficients.csv'

    # Some data, set to default inputs here, are required to make the model run becayse they determine which classes, which resolutions, ...
    p.key_base_year_lulc_simplified_path = os.path.join('lulc', p.lulc_src_label, p.lulc_simplification_label, 'lulc_' + p.lulc_src_label + '_' + p.lulc_simplification_label + '_' + str(p.key_base_year) + '.tif')
    p.key_base_year_lulc_src_path = os.path.join('lulc', p.lulc_src_label, 'lulc_' + p.lulc_src_label  + '_' + str(p.key_base_year) + '.tif')

    # For convenience, set a synonym for the key_base_year_lulc_simplified_path
    p.base_year_lulc_path = p.key_base_year_lulc_src_path


def calc_observed_lulc_change_for_two_lulc_paths(lulc_1_path, lulc_2_path, coarse_ha_per_cell_path, classes_that_might_change, output_dir):

    lulc_paths = [lulc_1_path, lulc_2_path]


    # ha_per_cell_15m = hb.ArrayFrame(p.global_ha_per_cell_15m_path)

    # TODOO, current problems: Change vector method needs to be expanded to Change matrix, full from-to relationships
    # but when doing from-to, that only works when doing observed time-period validation. What would be the assumption for going into
    # the future? Possibly attempt to match prior change matrices, but only as a slight increase in probability? Secondly, why is my
    # search algorithm not itself finding the from-to relationships just by minimizing difference? Basically, need to take seriously deallocation.

    full_change_matrix_no_diagonal_path = os.path.join(output_dir, 'full_change_matrix_no_diagonal.tif')

    from hazelbean.calculation_core.cython_functions import \
        calc_change_matrix_of_two_int_arrays

    # if p.run_this and not os.path.exists(full_change_matrix_no_diagonal_path):
    # Clip all 30km change paths, then just use the last one to set the propoer (coarse) extent of the lulc.
    lulc_1 = hb.as_array(lulc_1_path)
    lulc_2 = hb.as_array(lulc_2_path)
    coarse_ha_per_cell = hb.as_array(coarse_ha_per_cell_path)

    # # Clip all 30km change paths, then just use the last one to set the propoer (coarse) extent of the lulc.
    # for c, path in enumerate(p.global_lulc_paths):
    #     hb.load_geotiff_chunk_by_cr_size(path, p.fine_blocks_list, output_path=p.lulc_paths[c])

    # lulc_afs = [hb.ArrayFrame(path) for path in p.lulc_paths]

    fine_cell_size = hb.get_cell_size_from_path(lulc_1_path)
    coarse_cell_size = hb.get_cell_size_from_path(coarse_ha_per_cell_path)



    fine_cells_per_coarse_cell = round((coarse_cell_size/ fine_cell_size) ** 2)
    aspect_ratio = int(lulc_1.shape[1] / coarse_ha_per_cell.shape[1])

    net_change_output_arrays = np.zeros((len(classes_that_might_change), coarse_ha_per_cell.shape[0], coarse_ha_per_cell.shape[1]))

    full_change_matrix = np.zeros((len(classes_that_might_change * coarse_ha_per_cell.shape[0]), len(classes_that_might_change) * coarse_ha_per_cell.shape[1]))
    full_change_matrix_no_diagonal = np.zeros((len(classes_that_might_change * coarse_ha_per_cell.shape[0]), len(classes_that_might_change) * coarse_ha_per_cell.shape[1]))

    for r in range(coarse_ha_per_cell.shape[0]):
        for c in range(coarse_ha_per_cell.shape[1]):

            t1_subarray = lulc_1[int(r * aspect_ratio): int((r + 1) * aspect_ratio), int(c * aspect_ratio): int((c + 1) * aspect_ratio)]
            t2_subarray = lulc_2[int(r * aspect_ratio): int((r + 1) * aspect_ratio), int(c * aspect_ratio): int((c + 1) * aspect_ratio)]
            # ha_per_coarse_cell_this_subarray = p.coarse_cell_size.data[r, c]

            change_matrix, counters = calc_change_matrix_of_two_int_arrays(t1_subarray.astype(np.int32), t2_subarray.astype(np.int32), classes_that_might_change)
            vector = calc_change_vector_of_change_matrix(change_matrix)

            ha_per_cell_this_subarray = coarse_ha_per_cell[r, c] / fine_cells_per_coarse_cell

            if vector:
                for i in classes_that_might_change:
                    net_change_output_arrays[i - 1, r, c] = vector[i - 1] * ha_per_cell_this_subarray
            else:
                net_change_output_arrays[i, r, c] = 0.0

            n_classes = len(classes_that_might_change)
            full_change_matrix[r * n_classes: (r + 1) * n_classes, c * n_classes: (c + 1) * n_classes] = change_matrix

            # Fill diagonal with zeros.
            for i in range(n_classes):
                change_matrix[i, i] = 0

            full_change_matrix_no_diagonal[r * n_classes: (r + 1) * n_classes, c * n_classes: (c + 1) * n_classes] = change_matrix

    for c, i in enumerate(classes_that_might_change):
        current_net_change_array_path = os.path.join(output_dir, str(i) + '_observed_change.tif')
        hb.save_array_as_geotiff(net_change_output_arrays[c], current_net_change_array_path, coarse_ha_per_cell_path)

    full_change_matrix_path = os.path.join(output_dir, 'full_change_matrix.tif')
    hb.save_array_as_geotiff(full_change_matrix, full_change_matrix_path, coarse_ha_per_cell_path, n_rows=coarse_ha_per_cell.shape[0] * n_classes, n_cols=coarse_ha_per_cell.shape[1] * n_classes)

    full_change_matrix_no_diagonal_path = os.path.join(output_dir, 'full_change_matrix_no_diagonal.tif')
    hb.save_array_as_geotiff(full_change_matrix_no_diagonal, full_change_matrix_no_diagonal_path, coarse_ha_per_cell_path, n_rows=coarse_ha_per_cell.shape[0] * n_classes, n_cols=coarse_ha_per_cell.shape[1] * n_classes)

    # p.projected_cooarse_change_files = hb.list_filtered_paths_nonrecursively(p.projected_coarse_change_dir, include_extensions='.tif')
    # for path in p.projected_cooarse_change_files:
    #     file_front_int = os.path.split(path)[1].split('_')[0]
    #     current_net_change_array_path = os.path.join(p.cur_dir, str(file_front_int) + '_projected_change.tif')

    #     # TODO Get rid of all this wasteful writing.
    #     hb.load_geotiff_chunk_by_bb(path, p.coarse_blocks_list, output_path=current_net_change_array_path)
    # for c, i in enumerate(p.classes_that_might_change):
    #     projected_change_global_path = os.path.join(p.projected_coarse_change_dir, str(i) )
    #     current_net_change_array_path = os.path.join(p.cur_dir, str(i) + '_projected_change.tif')
    #     # hb.save_array_as_geotiff(net_change_output_arrays[c], current_net_change_array_path, p.coarse_match.path)
    #     hb.load_geotiff_chunk_by_bb(p.global_ha_per_cell_15m_path, p.coarse_blocks_list, output_path=current_net_change_array_path)


    # full_change_matrix_path = os.path.join(p.cur_dir, 'full_change_matrix.tif')
    # hb.save_array_as_geotiff(full_change_matrix, full_change_matrix_path, p.coarse_match.path, n_rows=full_change_matrix.shape[1], n_cols=full_change_matrix.shape[1])
    # full_change_matrix_no_diagonal_path = os.path.join(p.cur_dir, 'full_change_matrix_no_diagonal.tif')
    # hb.save_array_as_geotiff(full_change_matrix_no_diagonal, full_change_matrix_no_diagonal_path, p.coarse_match.path, n_rows=full_change_matrix_no_diagonal.shape[1], n_cols=full_change_matrix_no_diagonal.shape[1])


# p.ha_per_cell_15m = None

def load_blocks_list(p, input_dir):
    possible_prefixes = [
        "coarse_",
        "fine_",
        "global_coarse_",
        "global_fine_",
        "global_processing_",
        "processing_",
    ]
    for prefix in possible_prefixes:
        file_root = prefix + 'blocks_list'
        possible_path = os.path.join(input_dir, file_root + '.csv')
        if hb.path_exists(possible_path):
            # Load the csv but add column headers just based on increasing integers using pandas
            blocks_list = list(hb.file_to_python_object(possible_path, '2d_list'))
            setattr(p, file_root, blocks_list)
        else:
            raise NameError('Unable to load block lists in dir: ' + input_dir)



def convert_regional_change_to_coarse(regional_change_vector_path, regional_change_classes_path, coarse_ha_per_cell_path, scenario_label, output_dir, output_filename_end, columns_to_process, regions_column_label, years, region_ids_raster_path=None,  distribution_algorithm='proportional', coarse_change_raster_path=None):
    # Converts a regional vector change map to a coarse gridded representation. 
    # - Regiona_change_vector_path is a gpkg with the boundaries of the regions that are changing.
    # - regional_change_classes_path is a csv with columns for each changing landuse class (in columns to process) that reports net change in hectares per polygon.
    # - Coarse_ha_per_cell_path is a raster that reports the number of hectares per cell in the coarse grid. Necessary to work with unprojected data, which is our assumed form.
    # - Output path is the path to save the output raster.
    # - Columns to process is a list of the columns headers in the gpkg that represent net changes in LU classes.
    # - distribution_algorithm is a string that indicates how to distribute the change across the cells. default is "proportional".
    # - Coarse_change_raster_path is an optional path that, if provided, will be combined with the regional change to produce a combined change raster.  
    
    # Read both inputs                          
    regional_change_vector = gpd.read_file(regional_change_vector_path)    
    regional_change_classes = pd.read_csv(regional_change_classes_path)
   
    # Merge them, but note awkwardness that there are two different merge types, on label and on id. 
    # BOTH are required because in gtappy we are concatenating AEZ and reg_id
    if str(regions_column_label).endswith('_label'):
        regional_change_vector[regions_column_label] = regional_change_vector[regions_column_label].astype(str).str.upper()
        regional_change_vector['region_label'] = regional_change_vector[regions_column_label]        
        regional_change_classes[regions_column_label] = regional_change_classes[regions_column_label].astype(str).str.upper()
        regional_change_classes['region_label'] = regional_change_classes[regions_column_label]        
        merged = hb.df_merge_quick(regional_change_vector, regional_change_classes, left_on='region_label', right_on='region_label', how='inner')
    elif str(regions_column_label).endswith('_id'):
        regional_change_vector[regions_column_label] = regional_change_vector[regions_column_label].astype(int)
        regional_change_vector['region_label'] = regional_change_vector[regions_column_label]
        regional_change_classes[regions_column_label] = regional_change_classes[regions_column_label].astype(int)
        regional_change_classes['region_label'] = regional_change_classes[regions_column_label]        
        merged = hb.df_merge_quick(regional_change_vector, regional_change_classes, left_on='region_label', right_on='region_label', how='inner')   
    else:
        raise NameError('Regions column label must end with _label or _id')

    
    if region_ids_raster_path is None:
        region_ids_raster_path = os.path.join(output_dir, 'region_ids.tif')
        
    merged_vector_output_path = os.path.join(os.path.split(region_ids_raster_path)[0], 'regional_change_with_ids_' + scenario_label + '.gpkg')
    

    merged.to_file(merged_vector_output_path, driver='GPKG')
    
    ### Rasterize the regions vector to a raster.
    
    # This is the one case where it's okay to infer a name. labels to ids always exist together
    regions_column_id = regions_column_label.replace('label', 'id')
    # Make the region_ids raster if it doesn't exist
    if not hb.path_exists(region_ids_raster_path):

        # TODOO NOTE that here we are not using all_touched. This is a fundamental problem with coarse reclassification. Lots of the polygon will be missed. Ideally, you use all_touched=False for
        # country-country borders but all_touched=True for country-coastline boarders. Or join with EEZs?
        hb.rasterize_to_match(merged_vector_output_path, coarse_ha_per_cell_path, region_ids_raster_path, burn_column_name=regions_column_id, burn_values=None, datatype=13, ndv=0, all_touched=False)

    ### Get the number of cells per zone. 
    
    # We need to know how big the zone is in terms of coarse cells so we can calculate how much of the total change happens in each coarse gridcell    
    # TODOOO: Think about how I should deal with giving the whole regional_change_vector or if I should have it subset out the line it needs, cause this is a utility function.
    n_cells_per_zone = hb.enumerate_raster_path(region_ids_raster_path)

    ### Define the allocation of the total to individual cells
    
    # Creates a dict for each zone_id: to_allocate, which will be reclassified onto the zone ids.
    # NOTE: This function is called once per year by regional_change(), with output_dir and
    # output_filename_end already set for that specific year. The year loop here is kept for
    # backward compatibility but we filter the merged data to the correct year when possible.
    # The caller passes `years` (all scenario years) — we use `output_filename_end` to infer
    # which year the caller wants.

    # Extract the target year from output_filename_end (format: _YYYY_PREVYYYY_ha_diff_...)
    import re as _re
    _year_match = _re.match(r'_(\d{4})_', output_filename_end)
    _target_year = int(_year_match.group(1)) if _year_match else None

    for year_c, year in enumerate(years):
        allocate_per_zone_dict = {}

        # Filter to target year if the CSV has a 'year' column (multi-year regional projections).
        # Without this filter, the inner loop overwrites allocate_per_zone_dict for each year's row,
        # and only the last year's values survive.
        if 'year' in merged.columns and _target_year is not None:
            merged_this_year = merged[merged['year'] == _target_year]
        else:
            merged_this_year = merged

        for column in columns_to_process:
            output_path = os.path.join(output_dir, column + output_filename_end)

            if not hb.path_exists(output_path):
                hb.log('Processing ' + column + ' for ' + scenario_label + ',  writing to ' + output_path)
                regions_column_id = regions_column_id.replace('label', 'id')


                for i, change in merged_this_year[column].items():
                    zone_id = int(merged_this_year[regions_column_id][i])
                    
                    if int(zone_id) in n_cells_per_zone:
                        n_cells = n_cells_per_zone[int(zone_id)] # BAD HACK, should be generalized to know ahead of time if it's an int or string
                    else:
                        n_cells = 0
                        
                    if n_cells > 0  and change != 0:
                        result = change / n_cells
                    else:
                        result = 0.0

                    if 'nan' in str(result).lower():
                        allocate_per_zone_dict[zone_id] = 0.0
                    else: 
                        allocate_per_zone_dict[zone_id] = result
                            
                print('Allocate per zone dict for ' + column + ': ' + str(allocate_per_zone_dict))
                hb.reclassify_raster_hb(region_ids_raster_path, allocate_per_zone_dict, output_path, output_data_type=7, match_path=None, invoke_full_callback=False, existing_values='zero', verbose=False)
                    
def combine_coarsified_regional_with_coarse_estimate(coarsified_path, coarse_estimate_path, combination_algorithm, output_path):
    ### ABANDONED?
    if combination_algorithm == 'local_sum':
        def local_sum(a, b):
            return a + b    
        hb.raster_calculator_flex([coarsified_path, coarse_estimate_path], local_sum, output_path)
    elif combination_algorithm == 'covariate_regavg_shift':
        def covariate_regavg_shift(a, b):
            return a + b
        hb.raster_calculator_flex([coarsified_path, coarse_estimate_path], covariate_regavg_shift, output_path)




# Columns a coefficient table carries that are not classes. Everything else is one, under
# either naming convention: older files name the column after the class, newer ones prefix
# it with class_.
NON_CLASS_COEFFICIENT_COLUMNS = frozenset(
    ['spatial_regressor_name', 'data_location', 'type', 'calibration_block_index'])


def coefficient_class_columns(coefficients_df):
    """The column names holding per-class values, under either naming convention."""
    return [c for c in coefficients_df.columns
            if c not in NON_CLASS_COEFFICIENT_COLUMNS and not str(c).startswith('Unnamed')]


def coefficient_class_labels(coefficients_df):
    """The class labels a coefficient table was fitted for, in column order."""
    return [c[len('class_'):] if str(c).startswith('class_') else c
            for c in coefficient_class_columns(coefficients_df)]


def check_coefficients_match_class_scheme(coefficients_df, changing_class_labels,
                                          coefficients_path=None):
    """Raise if a coefficient table was fitted under a different class scheme.

    A coefficient file only means anything alongside the correspondence it was fitted with.
    Class ids move between schemes, because SEALS requires the classes that can change to
    come first, so inserting one shifts every class after it. Reading a file under the wrong
    scheme therefore misassigns classes **silently** and produces a plausible-looking map
    rather than an error.

    Only membership is checked, not column order. The per-class columns are selected by name
    in the order the correspondence defines, so a file carrying the same classes in a
    different order is read correctly.
    """
    found = coefficient_class_labels(coefficients_df)
    expected = list(changing_class_labels)

    missing = [c for c in expected if c not in found]

    # Extra columns are not an error. The per-class columns are selected by name, so a file
    # carrying classes this run does not need is read correctly and the surplus ignored. That
    # is a real configuration: a coarse correspondence can route one class into another, so a
    # run legitimately needs fewer classes than the file it was fitted with.
    if not missing:
        return

    where = ' in ' + str(coefficients_path) if coefficients_path else ''
    reason = ('the correspondence expects %s, which the file does not carry'
              % ', '.join(missing))

    raise ValueError(
        'The trained coefficients%s were fitted for a different class scheme than the '
        'correspondence this run uses: %s.\n'
        '  correspondence: %s\n'
        '  coefficients:   %s\n'
        'Use the coefficient set fitted for this scheme, or point the scenario at the '
        'correspondence these coefficients were fitted with.'
        % (where, reason, ', '.join(expected) or '(none)', ', '.join(found) or '(none)'))


def assert_calibration_matches_processing_grid(coefficients_df, processing_block_ids,
                                              processing_resolution, coefficients_path,
                                              minimum_coverage=0.5):
    """Refuse a coefficient file whose block keys were fitted on a different grid than this run.

    The per-zone calibration key is the zone's own name -- its column and row on the processing grid
    -- with a constant suffix. Nothing in that string records WHICH grid it counts on, so a file
    fitted at one processing resolution and used at another still matches as a string, for the
    minority of names that happen to exist in both index spaces, and silently supplies coefficients
    belonging to a different part of the world. The zones that match nothing get an empty table, no
    spatial regressor, and therefore no allocation at all: their land-use demand is dropped without
    any error.

    That is exactly what happened on this project. Coefficients fitted at 1 degree (columns 0..359)
    were used by a run tiled at 4 degrees (columns 0..89): 56% of changing zones allocated nothing,
    and the 44% that matched drew coefficients from elsewhere -- a zone over Honduras took its
    parameters from a block on the Alaskan North Slope. Every map was affected and nothing failed.

    Two tests, and NEITHER proves the geography is right. Be precise about what each one shows.

    The first detects an incompatible index EXTENT: a calibration key whose column or row lies
    outside the run's own grid could not have been produced on that grid, so the file is fitted on a
    finer one. This catches the 1-degree-file-at-4-degrees case, which coverage alone misses badly --
    such a file still supplies keys for 87% of the 4-degree zones, because columns 0..89 are a subset
    of columns 0..359, and those keys match as strings while pointing somewhere else entirely.

    **The absence of out-of-range keys does NOT establish that the grids agree.** A file on a coarser
    grid, or on one anchored differently with the same extent, produces no out-of-range key and would
    pass. This test is a cheap necessary condition checked at load time, not a proof.

    The second catches the coarse or regional case, where too few of this run's zones find any key.

    Geographic correctness is established SEPARATELY, per zone, by comparing each tile's own bounds
    against the bounds its key implies on the calibration grid -- see the `--audit-all-lookups` pass
    in the reconciliation tooling, whose `same_location` result is the actual evidence. Keep the two
    apart: this guard stops an obviously incompatible file before a run burns hours; the audit is
    what shows the coefficients belonged to the places that used them.

    Args:
        coefficients_df (pd.DataFrame): the loaded coefficients; a table with no
            calibration_block_index column addresses every zone and is not checked.
        processing_block_ids (iterable): the zone names this run will use, as '<column>_<row>'.
        processing_resolution (float): degrees per processing block, for the message.
        coefficients_path (str): named in the message, because the remedy is a different file or a
            different resolution and the reader needs to know which file was read.
        minimum_coverage (float): the share of this run's zones that must find a key.

    Raises:
        NameError: naming the coverage, the implied grids and the two ways out.
    """
    import numpy as np

    if 'calibration_block_index' not in getattr(coefficients_df, 'columns', []):
        return None
    keys = {str(i) for i in coefficients_df['calibration_block_index'].dropna().unique()}
    zone_ids = [str(i) for i in processing_block_ids]
    if not keys or not zone_ids:
        return None
    wanted = {z + '_1_1' for z in zone_ids}
    matched = wanted & keys
    coverage = len(matched) / len(wanted)

    columns = [int(k.split('_')[0]) for k in keys]
    rows = [int(k.split('_')[1]) for k in keys]
    implied = 360.0 / (max(columns) + 1)
    run_max_column = int(360 / processing_resolution) - 1
    run_max_row = int(180 / processing_resolution) - 1
    outside = [k for k, c, r in zip(sorted(keys), columns, rows)
               if c > run_max_column or r > run_max_row]
    if outside:
        raise NameError(
            'The trained coefficients were fitted on a FINER processing grid than this run.\n'
            '  coefficients: %s\n'
            '  %d of %d keys lie outside this run\'s grid, e.g. %s\n'
            '  their columns reach %d, implying about %g degrees per block\n'
            '  this run is tiled at %g degrees, so no zone index can exceed %d_%d\n'
            '  %.1f%% of zones still find a key BY COINCIDENCE of naming, and those keys belong to\n'
            '  a different part of the world -- a key is a grid position with no grid attached.\n'
            'Either set p.processing_resolution to %g to match the calibration, or point\n'
            'calibration_parameters_source at a file fitted for %g degrees.'
            % (coefficients_path, len(outside), len(keys), outside[:3], max(columns), implied,
               processing_resolution, run_max_column, run_max_row, 100 * coverage, implied,
               processing_resolution))

    if coverage >= minimum_coverage:
        return coverage

    uncovered = sorted(z for z in zone_ids if z + '_1_1' not in keys)
    if minimum_coverage >= 1.0 and len(uncovered) < 0.02 * len(wanted):
        # The extent test above passed, so these keys are not from another grid. The table was
        # never fitted for these blocks, and a zone without coefficients allocates nothing.
        raise NameError(
            'The trained coefficients do not cover every tile this run will allocate.\n'
            '  coefficients: %s\n'
            '  %d of %d scheduled zones (%.4f%%) have no calibration key\n'
            '  uncovered zones: %s\n'
            'Their block indices lie inside this run\'s grid, so this is not a resolution\n'
            'mismatch -- the table was never fitted for them. A zone with no coefficients\n'
            'allocates nothing and drops its land-use demand silently. Fill these blocks\n'
            '(for example from the nearest fitted block) and point\n'
            'calibration_parameters_source at the filled table.'
            % (coefficients_path, len(uncovered), len(wanted), 100 * (1 - coverage), uncovered))

    raise NameError(
        'The trained coefficients were fitted on a different processing grid than this run.\n'
        '  coefficients: %s\n'
        '  their block columns run 0..%d, implying about %g degrees per block\n'
        '  this run is tiled at %g degrees, giving zone columns 0..%d\n'
        '  only %d of %d zones (%.1f%%) find a calibration key, below the required %.0f%%\n'
        'A key is a grid position with no grid attached, so the names still match for the few that\n'
        'coincide -- and those take coefficients from a different place. Either set\n'
        'p.processing_resolution to %g to match the calibration, or point\n'
        'calibration_parameters_source at a file fitted for %g degrees.'
        % (coefficients_path, max(columns), implied, processing_resolution,
           max(int(z.split('_')[0]) for z in zone_ids), len(matched), len(wanted),
           100 * coverage, 100 * minimum_coverage, implied, processing_resolution))


def protected_class_labels(all_class_labels, changing_class_labels,
                           additional_protected_class_labels=None):
    """The classes nothing may be allocated onto.

    Two different things, which is why no single rule produces the set:

    The non-changing classes are derived. A class is non-changing if it appears in the
    land-cover correspondence but not in the coarse one, meaning SEALS is given no budget
    for it. Letting another class expand onto one would shrink it with nothing authorising
    the loss, so the map would stop conserving area. That argument holds for any scheme, and
    it is also what lets a project add a no-expansion area, a solar plant say, purely by
    listing it in its own correspondence.

    Anything further is a scenario statement and has to be named. Urban is the standing
    example: it has a budget and does expand, so it is not non-changing, but built land is
    not un-built and the allocator places expansion only, so urban taken by another class
    could never be recovered.
    """
    protected = [c for c in all_class_labels if c not in set(changing_class_labels)]
    for label in (additional_protected_class_labels or []):
        if label not in protected:
            protected.append(label)
    return protected


def resolve_additional_protected_class_labels(p):
    """The classes this SCENARIO declares protected, from the scenario row or the project.

    Belongs in the scenario CSV rather than on the project, because protecting a class is a
    scenario statement, not a property of the correspondences. Protecting urban and not
    protecting it are two scenarios of one study, and with the setting on the project they
    cannot sit in one scenarios CSV -- the Brazil work had to stand up a second project purely
    to flip it, which is the level being wrong.

    assign_df_row_to_object_attributes already puts every scenario column on p, so a column
    named additional_protected_class_labels arrives here as a string. Accepts a list (project
    default), a space- or comma-separated string (scenario column), or blank/NaN for none.
    """
    value = getattr(p, 'additional_protected_class_labels', None)
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    text = str(value).strip()
    # A blank cell arrives as NaN through pandas.
    if not text or text.lower() in ('nan', 'none'):
        return []
    return [part.strip() for part in text.replace(',', ' ').split() if part.strip()]


def _stitched_check_record_path(projected_path):
    return projected_path + '.non_changing_check.json'


def _stitched_check_record(projected_path, base_path):
    """The record of a passed non-changing check: size and mtime of the two rasters it read."""
    record = {}
    for label, path in (('map', projected_path), ('base', base_path)):
        st = os.stat(path)
        record[label] = {'path': str(path), 'size': st.st_size, 'mtime': st.st_mtime}
    return record


def stitched_map_already_checked(projected_path, base_path):
    """True when the non-changing-classes check already passed on these very files (same size and
    mtime of map and base). A rebuilt or touched map is checked again; a missing record means the
    map predates the record and is checked once more."""
    record_path = _stitched_check_record_path(projected_path)
    if not os.path.exists(record_path):
        return False
    try:
        with open(record_path, encoding='utf-8') as f:
            old = json.load(f)
    except (OSError, ValueError):
        return False
    return old == _stitched_check_record(projected_path, base_path)


def record_stitched_map_checked(projected_path, base_path):
    """Write the record a passed check leaves beside the map."""
    with open(_stitched_check_record_path(projected_path), 'w', encoding='utf-8') as f:
        json.dump(_stitched_check_record(projected_path, base_path), f, indent=2)


def assert_non_changing_classes_unchanged(projected_path, base_path, all_class_labels,
                                          all_class_indices, changing_class_labels,
                                          additional_protected_class_labels=None):
    """Raise if the allocation moved land out of a class it was forbidden to touch.

    The companion to check_coefficients_match_class_scheme. That one guards the INPUT, that
    the coefficients belong to this scheme; this guards the OUTPUT, that the allocation
    respected the presence constraints. They fail independently: a malformed constraint layer
    or a kernel change violates only this one.

    Worth asserting rather than reviewing, because the failure is invisible. A contaminated
    run leaks a few hundred pixels out of a hundred thousand changed -- a well-formed map, no
    exception, no NoData, nothing to grep for, and far too small to see on a 300 m map.

    Two claims, deliberately separated, because they are true for different reasons and a
    future config change should read as a decision rather than a bug:

      derived   A non-changing class has no coarse budget, so nothing authorises a loss and
                the map would stop conserving area. True for any scheme, always.
      declared  An additionally protected class (urban is the standing case) DOES have a
                budget and does expand. It is frozen by a scenario choice, so this half can
                legitimately be relaxed by changing that choice.

    Classes are resolved BY LABEL, never by id. Ids shift between schemes -- water is 6 under
    seals7 and 7 under seals8 -- so a hardcoded id would check the wrong class and pass
    confidently, which is the very failure this module exists to prevent.
    """
    import numpy as np
    from osgeo import gdal

    label_to_index = dict(zip(all_class_labels, all_class_indices))
    derived = protected_class_labels(all_class_labels, changing_class_labels)
    declared = [c for c in (additional_protected_class_labels or []) if c not in derived]

    if not derived and not declared:
        return

    projected_ds, base_ds = gdal.Open(projected_path), gdal.Open(base_path)
    if projected_ds is None or base_ds is None:
        hb.log('  non-changing check: could not open both rasters; NOT CHECKED')
        return
    if (projected_ds.RasterXSize, projected_ds.RasterYSize) != (base_ds.RasterXSize, base_ds.RasterYSize):
        # A forced-global-bb run legitimately differs in extent. Say so loudly rather than
        # skipping quietly -- an unrun check must never look like a passed one.
        hb.log('  non-changing check: NOT CHECKED, extent differs (%s vs %s). %s'
               % ((projected_ds.RasterXSize, projected_ds.RasterYSize),
                  (base_ds.RasterXSize, base_ds.RasterYSize), projected_path))
        return

    # Refuse to compare rasters from different class schemes. The raw source LULC and the
    # simplified map use the same small integers for DIFFERENT classes -- MapBiomas 6 is
    # floodable_forest where seals7 6 is water -- so comparing them reports millions of
    # impossible conversions with total confidence. Handing this the raw map instead of the
    # simplified one is an easy mistake; it was made, and a live run caught it. Sample the
    # base cheaply and bail if it carries values this scheme does not define.
    known = set(int(i) for i in all_class_indices)
    sample = base_ds.GetRasterBand(1).ReadAsArray(
        0, 0, base_ds.RasterXSize, base_ds.RasterYSize,
        buf_xsize=max(1, min(base_ds.RasterXSize, 512)),
        buf_ysize=max(1, min(base_ds.RasterYSize, 512)))
    seen = set(int(v) for v in np.unique(sample) if v > 0)
    stray = sorted(seen - known)
    if stray:
        hb.log('  non-changing check: NOT CHECKED, the base map carries values this scheme does '
               'not define (%s). It looks like the RAW source LULC rather than the simplified '
               'map. base: %s' % (', '.join(str(s) for s in stray[:8]), base_path))
        projected_ds = base_ds = None
        return

    wanted = [(c, label_to_index[c]) for c in derived + declared if c in label_to_index]
    left = {label: 0 for label, _ in wanted}
    destinations = {label: {} for label, _ in wanted}

    projected_band, base_band = projected_ds.GetRasterBand(1), base_ds.GetRasterBand(1)
    n_rows, n_cols = projected_ds.RasterYSize, projected_ds.RasterXSize
    step = max(1, min(2048, n_rows))
    for row in range(0, n_rows, step):
        rows = min(step, n_rows - row)
        after = projected_band.ReadAsArray(0, row, n_cols, rows)
        before = base_band.ReadAsArray(0, row, n_cols, rows)
        for label, index in wanted:
            moved = (before == index) & (after != index) & (after > 0)
            n = int(moved.sum())
            if not n:
                continue
            left[label] += n
            for value, count in zip(*np.unique(after[moved], return_counts=True)):
                destinations[label][int(value)] = destinations[label].get(int(value), 0) + int(count)
    projected_ds = base_ds = None

    index_to_label = {v: k for k, v in label_to_index.items()}

    def describe(label):
        top = sorted(destinations[label].items(), key=lambda kv: -kv[1])[:3]
        return '%s: %d px -> %s' % (label, left[label],
                                    ', '.join('%s %d' % (index_to_label.get(v, v), c) for v, c in top))

    broken_derived = [c for c in derived if left.get(c)]
    broken_declared = [c for c in declared if left.get(c)]

    if broken_derived:
        raise ValueError(
            'The allocation moved land OUT of a non-changing class, which cannot be right: '
            'these classes have no coarse budget, so nothing authorises the loss and the map '
            'no longer conserves area.\n'
            '  %s\n'
            '  map:  %s\n'
            '  base: %s\n'
            'Non-changing classes are those in the land-cover correspondence but absent from '
            'the coarse one. Check that the presence-constraint rows for them are zeroed in '
            'the coefficient file this run used.'
            % ('\n  '.join(describe(c) for c in broken_derived), projected_path, base_path))

    if broken_declared:
        raise ValueError(
            'The allocation moved land OUT of a class this scenario declared protected via '
            'additional_protected_class_labels.\n'
            '  %s\n'
            '  map:  %s\n'
            'Unlike a non-changing class this one does have a coarse budget, so the freeze is '
            'a scenario choice rather than an accounting requirement. Either the constraint '
            'did not reach the coefficients, or the class should no longer be listed as '
            'protected -- which is a decision, not a bug.'
            % ('\n  '.join(describe(c) for c in broken_declared), projected_path))


def apply_presence_constraints(coefficients_df, all_class_labels, changing_class_labels,
                               additional_protected_class_labels=None):
    """Zero the multiplicative rows of the classes nothing may be allocated onto.

    A presence constraint says "no expanding class may take this cell". The rows are written
    for every class when the starting values are generated; this sets the protected ones to
    zero and leaves the rest neutral at 1.0.

    Calibration cannot produce these. It fits coefficients only for the classes that change
    and never learns that a class must be excluded, so the constraint rows come out of it
    neutral and are imposed afterwards.

    See protected_class_labels for which classes those are and why.

    The fitted coefficients are never touched, so the result shares its calibration with the
    input and the two remain directly comparable.
    """
    excluded = protected_class_labels(all_class_labels, changing_class_labels,
                                      additional_protected_class_labels)

    out = coefficients_df.copy()
    class_columns = coefficient_class_columns(out)
    if not class_columns:
        raise ValueError('no per-class columns found; this does not look like a coefficient table')

    # Two naming conventions are in circulation: newer tables call the row
    # '<class>_presence_constraint', older ones '<class>_constraint'. Match either, so this
    # works on a file whichever generated it.
    present = set(out.loc[out['type'] == 'multiplicative', 'spatial_regressor_name'])

    def constraint_row_name(label):
        """Newer tables name the row '<class>_presence_constraint', older ones '<class>_constraint'."""
        for candidate in (label + '_presence_constraint', label + '_constraint'):
            if candidate in present:
                return candidate
        return None

    constraint_names = [constraint_row_name(c) for c in excluded]
    missing = [c for c, name in zip(excluded, constraint_names) if name is None]
    constraint_names = [n for n in constraint_names if n]

    if missing:
        raise ValueError('no constraint row to zero for: %s. The class must be in the land-cover '
                         'correspondence so the row is generated.' % ', '.join(missing))

    # Only the CLASS-constraint rows belong to this function. A multiplicative row named for
    # something else is a scenario layer -- a protection mask, say -- carrying an assumption
    # this function knows nothing about, so resetting it would silently switch that assumption
    # off. Verified: rebuilding over a 30by30 protection row turned 0,0,0,1,1 into 1,1,1,1,1,
    # disabling the protection with no error and a perfectly plausible map.
    class_constraint_names = {n for n in (constraint_row_name(c) for c in all_class_labels) if n}
    constraint_rows = ((out['type'] == 'multiplicative')
                       & out['spatial_regressor_name'].isin(class_constraint_names))
    column_for = dict(zip(coefficient_class_labels(out), class_columns))

    out.loc[constraint_rows, class_columns] = 1.0

    for label in changing_class_labels:
        name = constraint_row_name(label)
        if name:
            out.loc[constraint_rows & (out['spatial_regressor_name'] == name),
                    column_for[label]] = 0.0

    out.loc[constraint_rows & out['spatial_regressor_name'].isin(constraint_names),
            class_columns] = 0.0

    fitted = out['type'] != 'multiplicative'
    if not out.loc[fitted, class_columns].equals(coefficients_df.loc[fitted, class_columns]):
        raise ValueError('fitted coefficients changed; only constraint rows may be modified')

    return out


def resolve_constraint_layers(coefficients_df, fine_processed_inputs_dir, lulc_src_label,
                              lulc_simplification_label, base_year):
    """Point each presence constraint at this run's own layer for the year it allocates from.

    The constraint rows carry a path to a binary raster saying where the protected class is.
    That path is written when the coefficients are produced, so it names the calibration's
    project and the year it was trained to, and a file used anywhere else then points at a
    directory that may not exist and a year that may not be the one being allocated from.

    Both matter. A layer from before the base year marks positions that have since moved; a
    layer from after it encodes land cover the run should not be able to see, which is how a
    hindcast scored against a 2020 mask appeared to gain skill it had not earned.

    Rebuilding the path here rather than editing the stored one also makes a coefficient set
    portable: the same file can be allocated from any base year, and from any project.
    """
    import os

    out = coefficients_df.copy()
    rows = out['type'] == 'multiplicative'
    suffixes = ('_presence_constraint', '_constraint')

    for i in out.index[rows]:
        name = str(out.at[i, 'spatial_regressor_name'])
        label = next((name[:-len(s)] for s in suffixes if name.endswith(s)), None)
        if label is None:
            continue
        out.at[i, 'data_location'] = os.path.join(
            fine_processed_inputs_dir, 'lulc', lulc_src_label, lulc_simplification_label,
            'binaries', str(base_year),
            'binary_%s_%s_%s_%s.tif' % (lulc_src_label, lulc_simplification_label,
                                        base_year, label))
    return out


def rebase_project_paths(coefficients_df, fine_processed_inputs_dir, base_year=None,
                         base_data_dir=None):
    """Re-root the per-project inputs a coefficient file points at.

    Most regressors are named by an absolute path written when the coefficients were fitted,
    so a file calibrated on one machine or in one project names directories that need not
    exist anywhere else. The layers themselves are not special: every project regenerates its
    own binaries and convolutions under fine_processed_inputs, so the same file is available
    locally under a different root.

    Only paths containing intermediate/fine_processed_inputs are moved. Everything else, the
    soil and climate covariates that live in base_data, is left alone, because those are
    shared rather than per-project.
    """
    import os

    marker = os.path.join('intermediate', 'fine_processed_inputs')
    out = coefficients_df.copy()

    import re

    def rebase(value):
        text = str(value)
        at = text.find(marker)
        if at < 0:
            return value
        tail = text[at + len(marker):].lstrip('/\\')
        if base_year is not None:
            # The layers are also year-stamped, in the directory and again in the filename,
            # with the year the coefficients were fitted to. A run allocating from a different
            # base year needs its own, and generates only that one.
            found = re.search(r'/(19|20)\d{2}/', '/' + tail)
            if found:
                stale = found.group(0).strip('/')
                tail = tail.replace(stale, str(base_year))
        return os.path.join(fine_processed_inputs_dir, tail)

    out['data_location'] = out['data_location'].map(rebase)

    # The shared covariates are shared in CONTENT, not in location: base_data sits at a
    # different root on every machine, so a path written on one names a directory that does
    # not exist on another. Re-root those too, keeping everything below base_data intact.
    if base_data_dir is not None:
        bd = 'base_data'

        def rebase_shared(value):
            text = str(value)
            at = text.find(bd)
            if at < 0 or marker in text:
                return value
            tail = text[at + len(bd):].lstrip('/\\')
            return os.path.join(base_data_dir, tail)

        out['data_location'] = out['data_location'].map(rebase_shared)

    return out


def coarse_years_available(source_dir):
    """The years the coarse model has a state for here, read off the directory names."""
    if not os.path.isdir(source_dir):
        return []
    return sorted(int(name) for name in os.listdir(source_dir)
                  if name.isdigit() and os.path.isdir(os.path.join(source_dir, name)))


def bracketing_coarse_years(source_dir, target_year):
    """The two available coarse years either side of target_year, or None if it needs no interpolation.

    Read from the data rather than named in a config, so a coarse model with different time steps
    needs no edit and a target year that IS a step is correctly left alone.

    Returns:
        tuple or None: (earlier, later), or None when target_year is already available or cannot be
        bracketed.
    """
    years = coarse_years_available(source_dir)
    target_year = int(target_year)
    if target_year in years:
        return None
    earlier = [y for y in years if y < target_year]
    later = [y for y in years if y > target_year]
    if not earlier or not later:
        return None
    return max(earlier), min(later)


def interpolate_coarse_state_at_year(source_dir, target_year, bracketing_years, filename_template,
                                     match_path=None, dst_dir=None, dst_filename_template=None):
    """Write a coarse state for a year the coarse model has no time step at, from the two it brackets.

    Coarse land-use models step every five years, so a fine base year taken from observed land cover
    (ESA 2022, relabelled 2023) has no matching coarse state. Differencing from the nearest step
    instead spans a longer interval than the run does -- 2020->2030 where 2023->2030 belongs -- and
    that matters because the coarse map enters allocation as an ANOMALY added to the regional total
    (covariate_sum_shift), so its amplitude is not renormalised away. A 10-year anomaly used for a
    7-year interval overstates the spatial contrast by 10/7.

    Linear between the brackets, which is the assumption the alternative makes anyway, over a five-
    year gap instead of a ten-year one.

    Args:
        source_dir (str): directory holding one subdirectory per coarse year.
        target_year (int): the year to write, e.g. 2023.
        bracketing_years (tuple): the two coarse years around it, e.g. (2020, 2025).
        filename_template (str): filename with {year} where the year appears.
        match_path (str): raster whose geotransform the output copies; defaults to the earlier bracket's.
        dst_dir (str or None): where to write, when the state belongs somewhere other than beside its
            own brackets. The first difference of every scenario starts from ONE common state in the
            baseline tree, so the reference trajectory's interpolation is written there rather than
            into the trajectory's own directory. None writes beside the brackets, as before.
        dst_filename_template (str or None): the name to write under, when the destination tree names
            its files differently from the source tree. Defaults to filename_template.

    Returns:
        list: the paths written.

    Raises:
        NameError: if target_year is not strictly between the brackets, or a bracket file is absent.
    """
    earlier, later = int(bracketing_years[0]), int(bracketing_years[1])
    target_year = int(target_year)
    if not earlier < target_year < later:
        raise NameError('%d is not strictly between the bracketing years %d and %d'
                        % (target_year, earlier, later))
    weight = (target_year - earlier) / (later - earlier)

    dst_dir = dst_dir or os.path.join(source_dir, str(target_year))
    dst_filename_template = dst_filename_template or filename_template
    hb.create_directories(dst_dir)
    earlier_path = os.path.join(source_dir, str(earlier), filename_template.format(year=earlier))
    later_path = os.path.join(source_dir, str(later), filename_template.format(year=later))
    for path in (earlier_path, later_path):
        if not hb.path_exists(path):
            raise NameError('cannot interpolate %d: %s is missing' % (target_year, path))
    dst_path = os.path.join(dst_dir, dst_filename_template.format(year=target_year))
    if hb.path_exists(dst_path):
        return []
    earlier_array = hb.as_array(earlier_path).astype('float64')
    later_array = hb.as_array(later_path).astype('float64')
    hb.save_array_as_geotiff(earlier_array + weight * (later_array - earlier_array),
                             dst_path, match_path or earlier_path)
    return [dst_path]


def reconcile_allocation(coarse_change_paths, input_lulc_path, output_lulc_path,
                         hectares_per_cell_path, class_indices, dst_path=None):
    """Per coarse cell and class, what the allocation was asked for against what it did.

    The allocator places EXPANDING classes on ranked cells and whatever occupies the chosen cell is
    displaced, so a contraction target is never executed directly. Nothing downstream records that,
    which is what this function supplies: the demanded change, the realised change, and the stock
    that was available to give. A contraction demand larger than the stock cannot be met by any
    allocation, and that is reported rather than silently absorbed by whichever class gives way.

    This is a diagnostic. It reads finished outputs and changes no allocation.

    Args:
        coarse_change_paths (dict): class label -> the demand raster the allocator was given, in
            hectares on the coarse grid.
        input_lulc_path (str): the fine LULC the allocation started from.
        output_lulc_path (str): the fine LULC it produced, on the same grid.
        hectares_per_cell_path (str): hectares per fine cell, on the same grid as the LULC.
        class_indices (dict): class label -> the integer the LULC uses for it.
        dst_path (str or None): where to write the CSV; None returns the frame without writing.

    Returns:
        pd.DataFrame: one row per coarse cell and class, with demanded_ha, realised_ha,
        available_ha and infeasible.

    Raises:
        ValueError: if the two LULC rasters or the hectares raster are not on one grid, if a demand
            raster carries a non-finite value it does not declare as nodata, if it marks a cell
            holding allocatable land as nodata, or if it does not cover the fine grid.
    """
    import numpy as np
    import pandas as pd
    import rasterio

    with rasterio.open(input_lulc_path) as a, rasterio.open(output_lulc_path) as b, \
            rasterio.open(hectares_per_cell_path) as h:
        if not (a.shape == b.shape == h.shape and a.transform == b.transform == h.transform):
            raise ValueError('input LULC, output LULC and hectares-per-cell must share one grid; got '
                             '%s, %s, %s' % (a.shape, b.shape, h.shape))
        before, after, ha, fine = a.read(1), b.read(1), h.read(1).astype(np.float64), a.transform

    rows = []
    for label, path in sorted(coarse_change_paths.items()):
        with rasterio.open(path) as c:
            demand, coarse, shape = c.read(1).astype(np.float64), c.transform, c.shape
            ndv = c.nodata
        # Nodata is only ever accepted OUTSIDE the allocation footprint. A cell holding allocatable
        # land whose demand is nodata has a MISSING demand, which is not the same as no change, and
        # reading it as zero would report that cell as satisfied. The footprint is not known until
        # the starting stock is summed, so the mask is carried down to the check below.
        if ndv is not None and np.isfinite(ndv):
            missing = demand == ndv
        elif ndv is not None:
            missing = ~np.isfinite(demand)
        else:
            missing = np.zeros(demand.shape, dtype=bool)
        demand = np.where(missing, 0.0, demand)
        nonfinite = int((~np.isfinite(demand)).sum())
        if nonfinite:
            raise ValueError('%s carries %d non-finite demand cell(s); treating them as zero would '
                             'report an unmet demand as satisfied' % (path, nonfinite))
        # Every fine cell's coarse home, from the two transforms rather than an assumed ratio.
        lat = fine.f + (np.arange(before.shape[0]) + 0.5) * fine.e
        lon = fine.c + (np.arange(before.shape[1]) + 0.5) * fine.a
        cr = ((lat - coarse.f) / coarse.e).astype(np.int64)
        cc = ((lon - coarse.c) / coarse.a).astype(np.int64)
        outside = int((cr < 0).sum() + (cr >= shape[0]).sum()
                      + (cc < 0).sum() + (cc >= shape[1]).sum())
        if outside:
            raise ValueError('%s does not cover the fine grid: %d fine row/column centre(s) fall '
                             'outside it. Clamping them into edge cells would attribute that land '
                             'to the wrong coarse cell' % (path, outside))
        flat = cr[:, None] * shape[1] + cc[None, :]
        idx = class_indices[label]
        n = shape[0] * shape[1]
        stock = np.bincount(flat.ravel(), weights=np.where(before == idx, ha, 0.0).ravel(), minlength=n)
        ended = np.bincount(flat.ravel(), weights=np.where(after == idx, ha, 0.0).ravel(), minlength=n)
        want = demand.ravel()
        inside = np.flatnonzero(missing.ravel() & ((stock > 0) | (ended > 0)))
        if inside.size:
            raise ValueError('%s marks %d cell(s) as nodata that hold allocatable land; a missing '
                             'demand is not no demand, and reading it as zero would report those '
                             'cells as satisfied. First: %s'
                             % (path, inside.size,
                                [(int(c // shape[1]), int(c % shape[1])) for c in inside[:5]]))
        # A cell is reported when anything was demanded, anything was there to take, or anything
        # ENDED there. The last is the case a demand-and-stock test misses: the output gaining a
        # class that was never demanded and never present is precisely what this should surface.
        for cell in np.flatnonzero((want != 0) | (stock > 0) | (ended != 0)):
            rows.append(dict(coarse_row=int(cell // shape[1]), coarse_col=int(cell % shape[1]),
                             class_label=label, demanded_ha=float(want[cell]),
                             realised_ha=float(ended[cell] - stock[cell]),
                             available_ha=float(stock[cell]),
                             infeasible=bool(want[cell] < 0 and -want[cell] > stock[cell])))
    out = pd.DataFrame(rows)
    if dst_path:
        out.to_csv(dst_path, index=False)
    return out

def coarse_state_dir(p, *parts):
    """Return the directory holding a coarse proportion state, interpolated states first.

    coarse_interpolated_states writes the states at fine base years that the coarse model has no
    time step for. A reader asking for such a year finds it there; every other year comes from
    coarse_simplified_proportion. Task trees that do not register coarse_interpolated_states read
    coarse_simplified_proportion only.

    Args:
        p (ProjectFlow): the project, with coarse_simplified_proportion_dir set.
        *parts (str): the scenario labels and year, as the proportion tree nests them.

    Returns:
        str: the directory to read the state from.
    """
    interpolated_dir = getattr(p, 'coarse_interpolated_states_dir', None)
    if interpolated_dir and os.path.isdir(os.path.join(interpolated_dir, *parts)):
        return os.path.join(interpolated_dir, *parts)
    return os.path.join(p.coarse_simplified_proportion_dir, *parts)

def coarse_base_state_labels(row, baseline_reference_row):
    """Return the labels of the scenario whose interpolated coarse state a row's first difference starts from.

    This applies when the fine base year is not a coarse time step, so the starting state has to be
    interpolated along some modelled trajectory. A baseline row is observed data with no trajectory
    to interpolate along, so a scenario that references one starts from its own interpolated state.
    A scenario that references another modelled row starts from that row's state instead, which is
    how a project gives several scenarios one common starting state: point their
    baseline_reference_label at the same modelled row.

    Args:
        row (pd.Series): the scenario row being differenced.
        baseline_reference_row (pd.Series): the row its baseline_reference_label names.

    Returns:
        list: exogenous, climate, model and counterfactual labels, as the scenario tree nests them.
    """
    source_row = row if baseline_reference_row['scenario_type'] == 'baseline' else baseline_reference_row
    return [str(source_row[column]) for column in ('exogenous_label', 'climate_label', 'model_label', 'counterfactual_label')]


def coarse_ha_per_class_from_fine_lulc(lulc_path, class_indices, ha_per_cell_coarse_array, coarse_rows_per_chunk=8):
    """Hectares of each class in every coarse cell, aggregated from a fine LULC raster.

    The fine raster must cover exactly the extent of ha_per_cell_coarse_array, with a whole
    number of fine cells per coarse cell. The area of a class in a coarse cell is the fraction
    of its fine cells in that class times the coarse cell's hectares. The raster is read a few
    coarse rows at a time, so a global 10-arcsecond map never has to fit in memory.

    Args:
        lulc_path (str): Fine LULC raster, already in the simplified class scheme.
        class_indices (list): Class ids to tabulate.
        ha_per_cell_coarse_array (np.ndarray): Hectares per coarse cell, shape (coarse_rows, coarse_cols).
        coarse_rows_per_chunk (int): Coarse rows read per pass.

    Returns:
        dict: class id -> float64 array of hectares, shaped like ha_per_cell_coarse_array.
    """
    coarse_n_rows, coarse_n_cols = ha_per_cell_coarse_array.shape
    fine_n_cols, fine_n_rows = hb.get_raster_info(lulc_path)['raster_size']
    upscale = fine_n_cols // coarse_n_cols
    if fine_n_cols != coarse_n_cols * upscale or fine_n_rows != coarse_n_rows * upscale:
        raise ValueError('Fine raster ' + str(lulc_path) + ' of shape ' + str((fine_n_rows, fine_n_cols)) + ' is not a whole multiple of the coarse grid ' + str((coarse_n_rows, coarse_n_cols)) + '.')

    ha_per_class = {i: np.zeros((coarse_n_rows, coarse_n_cols), dtype=np.float64) for i in class_indices}
    for coarse_row in range(0, coarse_n_rows, coarse_rows_per_chunk):
        n_rows = min(coarse_rows_per_chunk, coarse_n_rows - coarse_row)
        fine_chunk = hb.load_geotiff_chunk_by_cr_size(lulc_path, [0, coarse_row * upscale, fine_n_cols, n_rows * upscale])
        fine_chunk = fine_chunk.reshape(n_rows, upscale, coarse_n_cols, upscale)
        ha_chunk = ha_per_cell_coarse_array[coarse_row: coarse_row + n_rows]
        for i in class_indices:
            ha_per_class[i][coarse_row: coarse_row + n_rows] = (fine_chunk == i).sum(axis=(1, 3)) / float(upscale * upscale) * ha_chunk
    return ha_per_class


def check_fine_coarse_alignment(fine_path, coarse_path):
    """Return how many fine pixels span one coarse cell, after checking that the two grids nest exactly.

    Args:
        fine_path (str): raster on the fine grid.
        coarse_path (str): raster on the coarse grid.

    Returns:
        int: the number of fine pixels along one side of a coarse cell.

    Raises:
        NameError: if the CRSs differ, a grid is rotated, the cell-size ratio is not a whole number, or the two
            rasters do not cover the same extent (which includes an origin offset by part of a fine pixel).
    """
    from osgeo import osr
    fine = hb.get_raster_info_hb(fine_path)
    coarse = hb.get_raster_info_hb(coarse_path)
    fine_srs = osr.SpatialReference(wkt=fine['projection'])
    coarse_srs = osr.SpatialReference(wkt=coarse['projection'])
    if not fine_srs.IsSame(coarse_srs):
        raise NameError('Fine and coarse rasters have different CRSs: ' + fine_path + ', ' + coarse_path)
    fg, cg = fine['geotransform'], coarse['geotransform']
    if fg[2] != 0 or fg[4] != 0 or cg[2] != 0 or cg[4] != 0:
        raise NameError('Rotated grids are not supported: ' + fine_path + ', ' + coarse_path)
    ratio_x, ratio_y = cg[1] / fg[1], cg[5] / fg[5]
    ratio = int(round(ratio_x))
    if ratio < 1 or abs(ratio_x - ratio) > 1e-6 or abs(ratio_y - ratio) > 1e-6:
        raise NameError('The coarse cell is not a whole number of fine pixels (' + str(ratio_x) + ', ' + str(ratio_y) + '): ' + fine_path + ', ' + coarse_path)
    tolerance = 1e-6 * abs(fg[1])
    fine_rows, fine_cols = fine['shape']
    coarse_rows, coarse_cols = coarse['shape']
    if abs(fg[0] - cg[0]) > tolerance or abs(fg[3] - cg[3]) > tolerance or (fine_rows, fine_cols) != (coarse_rows * ratio, coarse_cols * ratio):
        raise NameError('Fine and coarse rasters do not cover the same extent: ' + fine_path + ', ' + coarse_path)
    return ratio

def describe_file_identity(path):
    """Return the size, modification time and sha256 of a file, recorded once when an output is made from it."""
    stat = os.stat(path)
    return {'path': path, 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'sha256': hb.hash_file_path(path)}

def confirm_file_identity(recorded):
    """Check a file against its recorded identity, hashing it again only when its size or time has changed.

    Args:
        recorded (dict): the output of describe_file_identity.

    Returns:
        dict or None: the record, refreshed if only the size or time changed and the bytes are the same; None if the
        bytes differ.
    """
    stat = os.stat(recorded['path'])
    if stat.st_size == recorded['size'] and stat.st_mtime_ns == recorded['mtime_ns']:
        return recorded
    current = describe_file_identity(recorded['path'])
    if current['sha256'] != recorded['sha256']:
        return None
    return current

def reuse_outputs_if_inputs_unchanged(task_name, provenance_path, output_paths, sources, settings):
    """Decide whether a task may reuse its outputs, by checking the inputs and settings recorded when they were made.

    Returns False when an output or the record is missing, so the task makes everything again. Returns True when all
    outputs exist and every recorded input still has the same bytes, after a size and time check that hashes a file
    again only if that check changes; a record refreshed that way is saved. Logs the reason and returns False when the
    settings, the set of inputs or any input's bytes differ, because the outputs then no longer describe the inputs.

    Args:
        task_name (str): named in the log message.
        provenance_path (str): the JSON record written by save_provenance.
        output_paths (list): every output the task makes.
        sources (dict): name -> path of every input file.
        settings (dict): every setting the outputs depend on, as JSON values.

    Returns:
        bool: True if the outputs can be reused.
    """
    import json
    if not (hb.path_exists(provenance_path) and all(hb.path_exists(i) for i in output_paths)):
        return False
    with open(provenance_path) as f:
        recorded = json.load(f)
    if recorded['settings'] != json.loads(json.dumps(settings)) or set(recorded['sources']) != set(sources) or any(
            recorded['sources'][key]['path'] != path for key, path in sources.items()):
        hb.log(task_name + ': recomputing because its inputs or settings differ from those recorded in ' + provenance_path)
        return False
    confirmed = {key: confirm_file_identity(record) for key, record in recorded['sources'].items()}
    changed = [record['path'] for key, record in recorded['sources'].items() if confirmed[key] is None]
    if changed:
        hb.log(task_name + ': recomputing because these inputs changed since the outputs were made: ' + ', '.join(changed))
        return False
    if confirmed != recorded['sources']:
        with open(provenance_path, 'w') as f:
            json.dump({'sources': confirmed, 'settings': recorded['settings']}, f, indent=2)
    return True

def save_provenance(provenance_path, sources, settings):
    """Record the identity of every input and the settings, after a task has written its outputs."""
    import json
    with open(provenance_path, 'w') as f:
        json.dump({'sources': {key: describe_file_identity(path) for key, path in sources.items()}, 'settings': settings}, f, indent=2)

def check_regional_targets(summary, year, must_be_met, tolerance_ha, target_labels=None):
    """Judge a regional transition summary against its targets, from the table alone, so a cached table is judged the same way.

    A region and class meets its target when its realized net change is within one pixel (tolerance_ha in the table, the
    largest pixel in the region) plus tolerance_ha of the intended net change. The verdict is recomputed from those columns,
    not read from target_met, so a table saved by a permissive run or an older version is judged by the same rule. A row
    with a target whose residual or tolerance is missing or not finite has not met it: it cannot pass by failing a comparison.

    Args:
        summary (pandas.DataFrame): regional_transitions_summary.csv as written by regional_transitions.
        year (int): named in the messages.
        must_be_met (bool): raise instead of logging a warning when a target is missed or cannot be checked.
        tolerance_ha (float): the numerical tolerance added to the one-pixel tolerance.
        target_labels (list): the classes that have targets, the changing classes. When None, every row whose intended_net_ha is
            given has one, or every row when the table has no intended_net_ha.

    Raises:
        NameError: if must_be_met and a target is missed, or the table lacks the columns needed to check it.
    """
    needed = ['region_id', 'class_label', 'realized_minus_intended_ha', 'tolerance_ha']
    absent = [c for c in needed if c not in summary.columns]
    if absent:
        message = 'regional_transitions: the summary for ' + str(year) + ' lacks ' + ', '.join(absent) + ', so its targets cannot be checked'
        if must_be_met:
            raise NameError(message + ', and regional_targets_must_be_met is set.')
        hb.log('WARNING: ' + message)
        return
    if target_labels is not None:
        has_target = summary['class_label'].isin(list(target_labels)).to_numpy()
    elif 'intended_net_ha' in summary.columns:
        has_target = summary['intended_net_ha'].notna().to_numpy()
    else:
        has_target = np.ones(len(summary), dtype=bool)
    residual = pd.to_numeric(summary['realized_minus_intended_ha'], errors='coerce').to_numpy(np.float64)
    pixel = pd.to_numeric(summary['tolerance_ha'], errors='coerce').to_numpy(np.float64)
    with np.errstate(invalid='ignore'):
        met = np.isfinite(residual) & np.isfinite(pixel) & (np.abs(residual) <= pixel + tolerance_ha)
    missed = summary[has_target & ~met]
    if not len(missed):
        return
    message = 'regional_transitions: ' + str(len(missed)) + ' region and class targets missed by more than one pixel or not checkable in ' + \
        str(year) + ': ' + ', '.join('region %d %s %+.3f ha' % (r, label, d)
                                     for r, label, d in zip(missed['region_id'], missed['class_label'],
                                                            pd.to_numeric(missed['realized_minus_intended_ha'], errors='coerce')))
    if must_be_met:
        raise NameError(message)
    hb.log('WARNING: ' + message)

def prepare_allocation_coefficients(p, df, calibration_parameters_path):
    """Make a read coefficient table the one this run allocates with: check its class scheme, rebuild the presence
    constraints for this scenario and point every layer at this run's own files.

    allocation_zones and the pre-allocation stock check both call this, so the two read the same constraints.

    Args:
        p (ProjectFlow): the run; reads changing_class_labels, all_class_labels, the protected-class setting,
            fine_processed_inputs_dir, key_base_year, base_data_dir and the lulc labels.
        df (pandas.DataFrame): the coefficient table as read.
        calibration_parameters_path (str): where df was read from, named in errors.

    Returns:
        pandas.DataFrame: the table to allocate with.
    """
    # Fail here rather than allocating with coefficients fitted for other classes.
    # Class ids shift between schemes, so the wrong file misassigns classes silently
    # and still produces a map.
    scheme_labels = getattr(p, 'changing_class_labels', None)
    if scheme_labels:
        check_coefficients_match_class_scheme(
            df, scheme_labels, coefficients_path=calibration_parameters_path)
    else:
        hb.log('Skipping the coefficient scheme check: changing_class_labels is not set.')

    # Rebuild the constraint block for THIS run, discarding what the file carried. We
    # train unconstrained and allocate constrained, so the block belongs to the scenario
    # rather than to the calibration that produced the file. water/other/othernat need no
    # declaration -- they are derived, having no coarse budget in this configuration.
    if scheme_labels:
        additional_protected = resolve_additional_protected_class_labels(p)
        df = apply_presence_constraints(
            df, p.all_class_labels, scheme_labels, additional_protected)
        hb.log('Rebuilt presence constraints; protected: ' + ', '.join(
            protected_class_labels(
                p.all_class_labels, scheme_labels, additional_protected)))

    # Point the presence constraints at this run's own layer for the year it allocates
    # from, rather than trusting the path baked in when the coefficients were produced.
    # That path names the calibration's project and the year it was trained to, so a
    # file used anywhere else points at a directory that need not exist and a year that
    # need not be the base year. A layer from after the base year also encodes land
    # cover the run should not see.
    # Re-root the per-project regressor layers before anything reads them. A
    # coefficient file fitted elsewhere names that project's directories, which need
    # not exist here; every project generates its own copies under the same relative
    # path. Shared covariates in base_data are untouched.
    df = rebase_project_paths(df, p.fine_processed_inputs_dir, p.key_base_year,
                              p.base_data_dir)

    df = resolve_constraint_layers(
        df, p.fine_processed_inputs_dir, p.lulc_src_label,
        p.lulc_simplification_label, p.key_base_year)

    # TODO This is bad. Fix it.
    # TODOOO, YES IT WAS A BAD IDEA YOU DUMMY.
    # TODOOO AGAIN. Indeed, still bad.
    year_replacement_dict = {}
    year_replacement_dict['2014'] = p.key_base_year
    for src, dst in year_replacement_dict.items():

        df['data_location'] = df.loc[:, 'data_location'].replace({str(src): str(dst)}, regex=True)
    return df

def projected_coarse_change_paths(p):
    """The coarse net-change raster of each changing class that allocation reads for p.year, in class order."""
    filename_end = ('_' + str(p.year) + '_' + str(p.previous_year) + '_ha_diff_' + p.exogenous_label + '_' + p.climate_label + '_'
                    + p.model_label + '_' + p.counterfactual_label + '.tif')
    return [os.path.join(p.projected_coarse_change_dir, label + filename_end) for label in p.changing_class_labels]

def resolve_calibration_parameters_path(p):
    """Find the coefficient table the way allocation_zones does, but raise instead of logging when it is missing.

    Raises:
        NameError: if calibration_parameters_source is 'calibration_task' (one table per zone, which a regional check
            cannot read before the zones exist) or names no file.
    """
    source = p.calibration_parameters_source
    if source == 'calibration_task':
        raise NameError('The stock check needs one coefficient table for the whole run; calibration_task gives one per zone.')
    path = p.get_path(str(source), leave_ref_path_if_fail=True) if hb.looks_like_path(source) else source
    for candidate in (path, os.path.join(p.input_dir, str(source)), os.path.join(p.base_data_dir, str(source))):
        if hb.path_exists(candidate):
            return candidate
    raise NameError('Coefficient table not found for calibration_parameters_source ' + str(source))

def feasibility_constraint_layers(coefficients_df, changing_class_labels):
    """The multiplicative layers that decide where each changing class may be placed.

    Args:
        coefficients_df (pandas.DataFrame): a table from prepare_allocation_coefficients.
        changing_class_labels (list): the changing classes, in allocation order.

    Returns:
        tuple: layer names (list), layer paths (list) and coefficients (numpy array, class by layer).

    Raises:
        NameError: if a multiplicative layer has different paths or coefficients in different calibration blocks,
            because a regional check cannot then know which applies to a pixel.
    """
    column_for = dict(zip(coefficient_class_labels(coefficients_df), coefficient_class_columns(coefficients_df)))
    columns = ['spatial_regressor_name', 'data_location'] + [column_for[label] for label in changing_class_labels]
    rows = coefficients_df.loc[coefficients_df['type'] == 'multiplicative', columns].drop_duplicates()
    varying = sorted(set(rows.loc[rows['spatial_regressor_name'].duplicated(), 'spatial_regressor_name']))
    if varying:
        raise NameError('Multiplicative layers differ between calibration blocks, so the stock check cannot apply them: '
                        + ', '.join(varying))
    coefficients = rows[[column_for[label] for label in changing_class_labels]].to_numpy(dtype=np.float64).T
    return list(rows['spatial_regressor_name']), list(rows['data_location']), coefficients

def placement_allowed(layers_3d, coefficients):
    """Where each class may be placed under the multiplicative layers, as the allocator computes it.

    The allocator multiplies a class's suitability by 1 - (1 - coefficient) * layer for every multiplicative layer and
    never places the class where the product is 0.

    Args:
        layers_3d (numpy.ndarray): layer by row by column.
        coefficients (numpy.ndarray): class by layer.

    Returns:
        numpy.ndarray: boolean, class by row by column.
    """
    allowed = np.ones((coefficients.shape[0],) + layers_3d.shape[1:], dtype=np.float64)
    for k in range(coefficients.shape[0]):
        for j in range(layers_3d.shape[0]):
            allowed[k] *= 1.0 - (1.0 - coefficients[k, j]) * layers_3d[j]
    return allowed != 0

def regional_stock_capacity(lulc_array, valid_array, locked_array, ha_array, region_array, class_ids, allowed_3d,
                            gaining_by_region, n_regions):
    """Hectares, per region, of each class's stock and of the land each gaining class may take.

    A pixel counts in exactly one class, so the class stocks never share hectares. Gains do share land, so their
    joint capacity is counted once per pixel in any_receivable.

    Args:
        lulc_array (numpy.ndarray): the map the year allocates from.
        valid_array (numpy.ndarray): bool, pixels the allocator may consider at all (base-year land cover not nodata).
        locked_array (numpy.ndarray): bool, pixels already changed in an earlier year, which may not change again.
        ha_array (numpy.ndarray): hectares of each pixel.
        region_array (numpy.ndarray): region id of each pixel, 0 outside every region.
        class_ids (list): changing class ids, in allocation order.
        allowed_3d (numpy.ndarray): bool, class by row by column, from placement_allowed.
        gaining_by_region (numpy.ndarray): bool, class by region id, True where the region asks the class to gain.
        n_regions (int): the largest region id.

    Returns:
        dict: 'physical', 'eligible', 'losable' and 'receivable' (class by region id) and 'any_receivable' (region id).
            physical is the valid stock, eligible leaves out locked pixels, losable keeps only eligible pixels some
            gaining class of the region may take, receivable is the land each class may gain on.
    """
    region = region_array.astype(np.int64)
    size = n_regions + 1

    def total(mask):
        return np.bincount(region.ravel(), weights=np.where(mask & (region > 0), ha_array, 0.0).ravel(), minlength=size)[:size]

    open_land = valid_array & ~locked_array
    receivable = [open_land & allowed_3d[k] & (lulc_array != class_ids[k]) & gaining_by_region[k][region] for k in range(len(class_ids))]
    any_receivable = np.logical_or.reduce(receivable)
    out = {'physical': [], 'eligible': [], 'losable': [], 'receivable': []}
    for k, class_id in enumerate(class_ids):
        is_class = lulc_array == class_id
        out['physical'].append(total(is_class & valid_array))
        out['eligible'].append(total(is_class & open_land))
        out['losable'].append(total(is_class & any_receivable))
        out['receivable'].append(total(receivable[k]))
    out = {key: np.array(value) for key, value in out.items()}
    out['any_receivable'] = total(any_receivable)
    return out

def evaluate_regional_feasibility(demand, capacity, class_labels, tolerance_ha=1e-6):
    """Compare each region's net change with the land it can supply, before anything is allocated.

    Necessary, not sufficient: a region that passes can still miss its targets, because the allocator places gains
    within each coarse cell, rounds to whole pixels and takes losses by rank without reading negative targets.

    Args:
        demand (numpy.ndarray): net change in hectares, class by region id.
        capacity (dict): from regional_stock_capacity.
        class_labels (list): changing class labels, in allocation order.
        tolerance_ha (float): floating-point slack only, in hectares.

    Returns:
        pandas.DataFrame: one row per region and class with a non-zero change, plus one 'all_gains' row per region with
            any gain. A loss is compared with the losable stock, a gain with the land the class may take, and the
            region's gains together with the land any of them may take. shortfall_ha > 0 marks a failure.
    """
    rows = []
    for region_id in np.nonzero(np.any(demand != 0, axis=0))[0]:
        for k, label in enumerate(class_labels):
            change = float(demand[k, region_id])
            if change == 0:
                continue
            check, available = ('loss', capacity['losable'][k, region_id]) if change < 0 else ('gain', capacity['receivable'][k, region_id])
            rows.append({'region_id': int(region_id), 'class_label': label, 'check': check, 'change_ha': change,
                         'requested_ha': abs(change), 'available_ha': float(available),
                         'physical_stock_ha': float(capacity['physical'][k, region_id]),
                         'eligible_stock_ha': float(capacity['eligible'][k, region_id])})
        gains = float(np.maximum(demand[:, region_id], 0).sum())
        if gains > 0:
            rows.append({'region_id': int(region_id), 'class_label': 'all_gains', 'check': 'all_gains', 'change_ha': gains,
                         'requested_ha': gains, 'available_ha': float(capacity['any_receivable'][region_id]),
                         'physical_stock_ha': np.nan, 'eligible_stock_ha': np.nan})
    table = pd.DataFrame(rows, columns=['region_id', 'class_label', 'check', 'change_ha', 'requested_ha', 'available_ha',
                                        'physical_stock_ha', 'eligible_stock_ha'])
    table['shortfall_ha'] = np.where(table['requested_ha'] - table['available_ha'] > tolerance_ha,
                                     table['requested_ha'] - table['available_ha'], 0.0)
    return table

def read_aligned_window(path, grid_geotransform, col, row, n_cols, n_rows):
    """Read the block of a raster that covers columns and rows of another grid with the same cell size.

    Raises:
        NameError: if the cell sizes differ, the grids are offset by part of a cell, or the raster does not cover the block.
    """
    info = hb.get_raster_info_hb(path)
    g = info['geotransform']
    if abs(g[1] - grid_geotransform[1]) > 1e-9 * abs(g[1]) or abs(g[5] - grid_geotransform[5]) > 1e-9 * abs(g[5]):
        raise NameError('Cell size of ' + path + ' differs from the allocation grid.')
    col_offset = (grid_geotransform[0] + col * grid_geotransform[1] - g[0]) / g[1]
    row_offset = (grid_geotransform[3] + row * grid_geotransform[5] - g[3]) / g[5]
    c, r = int(round(col_offset)), int(round(row_offset))
    if abs(col_offset - c) > 1e-6 or abs(row_offset - r) > 1e-6:
        raise NameError(path + ' is offset from the allocation grid by part of a cell.')
    width, height = info['raster_size']
    if c < 0 or r < 0 or c + n_cols > width or r + n_rows > height:
        raise NameError(path + ' does not cover the allocation grid.')
    return hb.load_geotiff_chunk_by_cr_size(path, [c, r, n_cols, n_rows])

def earlier_allocation_tiles(scenario_dir, tile_name, map_years, mask_year):
    """The allocation tiles that make up an accepted map, as allocation finds them.

    Args:
        scenario_dir (str): allocations/<exogenous>/<climate>/<model>/<counterfactual>.
        tile_name (str): the tile's lulc file name with '{}' for the year.
        map_years (list): years whose lulc tiles to lay over the base map, oldest first, so a tile that did not change
            in a later year keeps its last map.
        mask_year (int): year whose cumulative_change_happened tiles mark locked pixels, or None for none.

    Returns:
        list: (kind, path) pairs, kind 'lulc' or 'locked', in the order they are to be applied.
    """
    def found(year, file_name):
        return sorted(glob.glob(os.path.join(scenario_dir, str(year), 'allocation_zones', '*', 'allocation', file_name)))
    tiles = [('lulc', path) for year in map_years for path in found(year, tile_name.format(year))]
    if mask_year is not None:
        tiles += [('locked', path) for path in found(mask_year, 'cumulative_change_happened.tif')]
    return tiles

def allocation_tile_windows(tiles, grid_geotransform):
    """Where each tile sits on the allocation grid: (kind, path, row, col, n_rows, n_cols)."""
    windows = []
    for kind, path in tiles:
        g = hb.get_raster_info_hb(path)
        col = int(round((g['geotransform'][0] - grid_geotransform[0]) / grid_geotransform[1]))
        row = int(round((g['geotransform'][3] - grid_geotransform[3]) / grid_geotransform[5]))
        windows.append((kind, path, row, col) + tuple(g['raster_size'][::-1]))
    return windows

def paste_allocation_tiles(lulc, locked, row, windows):
    """Write the tiles that overlap a stripe of rows into it, in order: lulc tiles into lulc, locked tiles into locked.

    Each grid pixel is written, not added, so overlapping tiles cannot count a pixel twice.

    Args:
        lulc (numpy.ndarray): the stripe of the map, changed in place.
        locked (numpy.ndarray): bool, the stripe of locked pixels, changed in place; may be None if no tile is 'locked'.
        row (int): grid row of the stripe's first row.
        windows (list): from allocation_tile_windows.
    """
    height, n_cols = lulc.shape
    for kind, path, tile_row, tile_col, tile_rows, tile_cols in windows:
        r0, r1 = max(row, tile_row), min(row + height, tile_row + tile_rows)
        if r0 >= r1:
            continue
        c0, c1 = max(0, tile_col), min(n_cols, tile_col + tile_cols)
        block = hb.as_array(path)[r0 - tile_row:r1 - tile_row, c0 - tile_col:c1 - tile_col]
        if kind == 'lulc':
            lulc[r0 - row:r1 - row, c0:c1] = block
        else:
            locked[r0 - row:r1 - row, c0:c1] = block == 1

def regional_transition_hectares(before, after, ha, region, valid, class_ids, n_regions):
    """Hectares that move from each class to each class, per region, summed from fine pixel areas.

    The diagonal is the stock that did not change. Pixels outside every region (id 0) and pixels that are not valid
    are left out.

    Args:
        before (numpy.ndarray): the accepted map the year starts from.
        after (numpy.ndarray): the map the year produced, same shape.
        ha (numpy.ndarray): hectares of each pixel.
        region (numpy.ndarray): region id of each pixel, 0 outside every region.
        valid (numpy.ndarray): bool, pixels to count (data in both maps).
        class_ids (list): every class id the maps may hold, in report order.
        n_regions (int): the largest region id.

    Returns:
        numpy.ndarray: region id by source class by destination class, in hectares.

    Raises:
        NameError: if a counted pixel holds a class id not in class_ids.
    """
    counted = valid & (region > 0)
    for name, array in (('before', before), ('after', after)):
        unknown = sorted(set(np.unique(array[counted]).tolist()) - set(int(i) for i in class_ids))
        if unknown:
            raise NameError('The %s map holds class ids with no label: %s' % (name, unknown))
    n = len(class_ids)
    lookup = np.zeros(int(max(max(class_ids), before[counted].max(initial=0), after[counted].max(initial=0))) + 1, dtype=np.int64)
    lookup[np.asarray(class_ids, dtype=np.int64)] = np.arange(n)
    index = (region[counted].astype(np.int64) * n + lookup[before[counted]]) * n + lookup[after[counted]]
    return np.bincount(index, weights=ha[counted], minlength=(n_regions + 1) * n * n).reshape(n_regions + 1, n, n)

def read_allowed_transitions(path, class_labels):
    """Read explicit donor rules: a CSV of from_class_label, to_class_label, allowed (1 or 0).

    Every pair of different classes must be listed, so no rule is assumed.

    Returns:
        numpy.ndarray: bool, source class by destination class; the diagonal is True.

    Raises:
        NameError: if a pair is missing or listed twice, or a label is unknown.
    """
    df = pd.read_csv(path, encoding='utf-8-sig')
    unknown = sorted((set(df['from_class_label']) | set(df['to_class_label'])) - set(class_labels))
    if unknown:
        raise NameError('Donor rules name unknown classes: %s' % unknown)
    if df.duplicated(['from_class_label', 'to_class_label']).any():
        raise NameError('Donor rules list a pair twice: ' + path)
    position = {label: k for k, label in enumerate(class_labels)}
    allowed = np.eye(len(class_labels), dtype=bool)
    listed = np.eye(len(class_labels), dtype=bool)
    for r in df.itertuples():
        allowed[position[r.from_class_label], position[r.to_class_label]] = bool(int(r.allowed))
        listed[position[r.from_class_label], position[r.to_class_label]] = True
    missing = [(class_labels[i], class_labels[j]) for i, j in zip(*np.nonzero(~listed))]
    if missing:
        raise NameError('Donor rules do not cover every pair of classes; missing %s' % missing[:10])
    return allowed

def summarize_regional_transitions(matrix, stock_before, stock_after, intended, class_labels, allowed=None, tolerance_ha=1e-6,
                                   relative_tolerance=1e-9):
    """Physical accounting of one year's transitions per region and class, checked against the maps' own stocks.

    Args:
        matrix (numpy.ndarray): from regional_transition_hectares.
        stock_before (numpy.ndarray): region id by class, hectares on the starting map, counted independently.
        stock_after (numpy.ndarray): region id by class, hectares on the produced map.
        intended (dict): class label -> array by region id of the intended net change (the GTAP totals as fed to the
            allocator); classes without a target are left out.
        class_labels (list): labels in the matrix order.
        allowed (numpy.ndarray): bool donor rules, source by destination, or None when none were supplied.
        tolerance_ha (float): floating-point slack only.
        relative_tolerance (float): floating-point slack as a share of the stock, for sums over large regions.

    Returns:
        tuple: (transitions, summary) DataFrames. transitions has one row per region, source and destination with
            hectares > 0, diagonal included. summary has one row per region and class.

    Raises:
        NameError: if a row sum differs from the starting stock or a column sum from the produced stock, which would
            mean the matrix lost or invented land.
    """
    rows_sum, columns_sum = matrix.sum(axis=2), matrix.sum(axis=1)
    if not (np.allclose(rows_sum, stock_before, rtol=relative_tolerance, atol=tolerance_ha)
            and np.allclose(columns_sum, stock_after, rtol=relative_tolerance, atol=tolerance_ha)):
        raise NameError('Transition matrix does not reproduce the map stocks: max row error %.6g ha, max column error %.6g ha'
                        % (np.abs(rows_sum - stock_before).max(initial=0), np.abs(columns_sum - stock_after).max(initial=0)))
    diagonal = np.einsum('rkk->rk', matrix)
    regions = [int(r) for r in np.nonzero(stock_before.sum(axis=1) + stock_after.sum(axis=1))[0] if r > 0]
    transitions, summary = [], []
    for r in regions:
        for i, j in zip(*np.nonzero(matrix[r] > 0)):
            transitions.append({'region_id': r, 'from_class_label': class_labels[i], 'to_class_label': class_labels[j],
                                'ha': float(matrix[r, i, j]), 'unchanged': bool(i == j),
                                'allowed': (bool(allowed[i, j]) if allowed is not None else np.nan)})
        for k, label in enumerate(class_labels):
            gain, loss = float(columns_sum[r, k] - diagonal[r, k]), float(rows_sum[r, k] - diagonal[r, k])
            target = float(intended[label][r]) if label in intended else np.nan
            violation = float(matrix[r, :, k][~allowed[:, k]].sum()) if allowed is not None else np.nan
            summary.append({'region_id': r, 'class_label': label, 'before_ha': float(stock_before[r, k]), 'after_ha': float(stock_after[r, k]),
                            'unchanged_ha': float(diagonal[r, k]), 'gross_gain_ha': gain, 'gross_loss_ha': loss, 'realized_net_ha': gain - loss,
                            'intended_net_ha': target, 'realized_minus_intended_ha': gain - loss - target,
                            'disallowed_gain_ha': violation})
    return pd.DataFrame(transitions), pd.DataFrame(summary)

def sum_fine_classes_to_coarse(lulc_array, ha_array, class_ids, ratio, lulc_ndv):
    """Sum fine pixel hectares per class into coarse cells, so stocks are areas and never modal or averaged codes.

    Args:
        lulc_array (ndarray): fine class codes, shape a whole number of coarse cells.
        ha_array (ndarray): hectares of each fine pixel, same shape.
        class_ids (list): class codes to sum.
        ratio (int): fine pixels along one side of a coarse cell.
        lulc_ndv (int): the nodata code of lulc_array; those pixels count in no stock.

    Returns:
        tuple: class hectares (len(class_ids), coarse rows, coarse cols) and valid hectares (coarse rows, coarse cols).
    """
    from hazelbean.calculation_core.aspect_ratio_array_functions import upscale_retaining_sum
    valid = lulc_array != lulc_ndv
    if not np.all(np.isfinite(ha_array[valid])) or np.any(ha_array[valid] < 0):
        raise NameError('Pixel hectares under valid land-cover pixels must be finite and >= 0.')
    valid_ha = np.ascontiguousarray(np.where(valid, ha_array, 0.0), dtype=np.float64)
    class_ha = np.stack([upscale_retaining_sum(np.ascontiguousarray(np.where(lulc_array == class_id, valid_ha, 0.0)), ratio)
                         for class_id in class_ids])
    return class_ha, upscale_retaining_sum(valid_ha, ratio)

def capped_proportional_fill(demand, caps, capacity):
    """Share one capacity between classes in proportion to their demand, no class above its own cap.

    A class that reaches its demand or its cap stops taking, and the rest of the capacity is shared again among the
    others, so a capped class leaves no capacity unused. Without binding caps this is the plain proportional share.
    It is a fill, not an optimizer: no class is favoured and the result does not depend on class order.

    Args:
        demand (ndarray): (n_classes,) hectares asked, >= 0.
        caps (ndarray): (n_classes,) the most each class may take, >= 0.
        capacity (float): hectares available to all classes together, >= 0.

    Returns:
        ndarray: (n_classes,) hectares given to each class.
    """
    demand = np.asarray(demand, dtype=np.float64)
    limit = np.minimum(demand, np.asarray(caps, dtype=np.float64))
    given = np.zeros_like(demand)
    remaining = float(capacity)
    for _ in range(len(demand) + 1):
        open_classes = (limit - given > 1e-12) & (demand > 0)
        if remaining <= 1e-12 or not open_classes.any():
            break
        share = np.where(open_classes, demand, 0.0)
        offer = remaining * share / share.sum()
        give = np.minimum(offer, limit - given)
        given += give
        remaining -= give.sum()
    return given

def round_budgets_to_whole_pixels(budgets, pixel_ha, region_ids, losable_pixels, receivable_pixels, any_receivable_pixels, gain_preference):
    """Round each coarse cell's signed budgets to whole pixels so that each region's totals are kept, not lost cell by cell.

    The net-change allocator places whole pixels in each coarse cell and accepts a cell within one pixel of its request, so a request
    below a pixel in many cells is met in each cell and lost in the region. Here every budget becomes a whole number of the cell's pixels,
    the floor or the ceiling of what it asked, so a cell moves at most one pixel per class from its budget. In each cell the pixels the
    gaining classes take are exactly the pixels the losing classes give, a class never loses more pixels than it may lose there nor gains
    more than it may take, and the gaining classes together gain no more than the land any of them may take.

    Within those limits, which cells round up is chosen per region by two integer programs. The first keeps each class's regional total
    as close as whole pixels allow: the sum over classes of the absolute difference, in hectares, between the rounded and the given
    regional total. The second, among the roundings that are that close, rounds up where the budget was nearest the next pixel, then where
    the class prefers to gain (gain_preference) or holds more pixels it may lose, then in the cell listed first. The from-to split inside
    a cell is not chosen here: the allocator's own rule does that.

    Experimental and not signed off. A pixel's hectares are the cell's mean, as the allocator converts hectares to pixels, so where pixels of
    one cell differ in area the pixels the allocator picks can differ from the mean, and the realized regional total can then differ from the
    rounded one by more than a pixel. The constraint matrices are dense, cells by fractional budgets, so memory grows with the square of a
    region's fractional cells.

    Args:
        budgets (ndarray): (n_classes, rows, cols) signed hectares per class and coarse cell, each cell balanced.
        pixel_ha (ndarray): (rows, cols) mean hectares of the pixels that may change in each cell.
        region_ids (ndarray): (rows, cols) integer region ids; 0 is no region.
        losable_pixels (ndarray): (n_classes, rows, cols) pixels of each class some gaining class may take.
        receivable_pixels (ndarray): (n_classes, rows, cols) pixels each class may take.
        any_receivable_pixels (ndarray): (rows, cols) pixels any gaining class may take, each counted once.
        gain_preference (ndarray): (n_classes, rows, cols) each class's preference for gaining in a cell, >= 0.

    Returns:
        dict: 'budgets' (n_classes, rows, cols) the rounded hectares, 'pixels' the same in whole pixels, and 'residual'
            (n_classes, n_regions + 1) the rounded minus the given regional total in hectares.

    Raises:
        NameError: if a cell does not balance, a cell with no open pixel has a budget, or no rounding fits the limits.
    """
    from scipy.optimize import milp, LinearConstraint, Bounds
    budgets = np.asarray(budgets, dtype=np.float64)
    n = budgets.shape[0]
    regions = np.asarray(region_ids).astype(np.int64)
    pixels = np.zeros(budgets.shape, dtype=np.int64)
    residual = np.zeros((n, int(regions.max(initial=0)) + 1))
    for region in [int(r) for r in np.unique(regions) if r > 0]:
        rows, cols = np.nonzero(regions == region)
        area = pixel_ha[rows, cols].astype(np.float64)
        given = budgets[:, rows, cols]
        if np.any((area <= 0) & np.any(given != 0, axis=0)):
            raise NameError('Region ' + str(region) + ' has a budget in a coarse cell with no pixel that may change.')
        exact = np.divide(given, area, out=np.zeros_like(given), where=area > 0)
        if np.abs(exact.sum(axis=0)).max(initial=0.0) > 1e-6:
            raise NameError('Region ' + str(region) + ': a coarse cell gains more pixels than it loses, so it cannot be rounded to whole pixels.')
        floor = np.floor(exact + 1e-9)
        fraction = exact - floor
        free = fraction > 1e-9
        k_of, c_of = np.nonzero(free)
        n_free = len(k_of)
        if n_free == 0:
            pixels[:, rows, cols] = floor.astype(np.int64)
            residual[:, region] = (floor * area).sum(axis=1) - given.sum(axis=1)
            continue
        lower, upper = np.zeros(n_free), np.ones(n_free)
        losable, receivable = losable_pixels[:, rows, cols], receivable_pixels[:, rows, cols]
        for v, (k, c) in enumerate(zip(k_of, c_of)):
            if exact[k, c] > 0 and floor[k, c] + 1 > receivable[k, c]:
                upper[v] = 0
            if exact[k, c] < 0 and -floor[k, c] > losable[k, c]:
                lower[v] = 1
        fixed_over = ((exact > 0) & (floor > receivable)) | ((exact < 0) & (-floor - free > losable))
        if np.any(fixed_over) or np.any(lower > upper):
            raise NameError('Region ' + str(region) + ': rounding a budget to whole pixels needs more pixels than a cell may give or take.')
        # Variables: one 0/1 per budget that may round up, then one hectare deviation per class.
        n_cells = len(rows)
        balance = np.zeros((n_cells, n_free + n))
        balance[c_of, np.arange(n_free)] = 1
        gaining = exact > 0
        shared = np.zeros((n_cells, n_free + n))
        shared[c_of[gaining[k_of, c_of]], np.flatnonzero(gaining[k_of, c_of])] = 1
        shared_room = any_receivable_pixels[rows, cols] - np.where(gaining, floor, 0).sum(axis=0)
        given_total = given.sum(axis=1)
        floor_total = (floor * area).sum(axis=1)
        deviation = np.zeros((n, n_free + n))
        deviation[k_of, np.arange(n_free)] = area[c_of]
        above, below = deviation.copy(), -deviation
        above[np.arange(n), n_free + np.arange(n)] = -1
        below[np.arange(n), n_free + np.arange(n)] = -1
        constraints = [LinearConstraint(balance, -floor.sum(axis=0), -floor.sum(axis=0)),
                       LinearConstraint(shared, -np.inf, shared_room),
                       LinearConstraint(above, -np.inf, given_total - floor_total),
                       LinearConstraint(below, -np.inf, floor_total - given_total)]
        integrality = np.concatenate([np.ones(n_free), np.zeros(n)])
        bounds = Bounds(np.concatenate([lower, np.zeros(n)]), np.concatenate([upper, np.full(n, np.inf)]))
        options = {'mip_rel_gap': 0.0}
        closest = milp(np.concatenate([np.zeros(n_free), np.ones(n)]), constraints=constraints, integrality=integrality, bounds=bounds,
                       options=options)
        if not closest.success:
            raise NameError('Region ' + str(region) + ': no rounding to whole pixels fits the cells\' limits (' + closest.message + ').')
        # Ties: nearest the next pixel first, then the preferred cell, then the cell listed first. The tie terms sum to less than 1e-6.
        preference = np.where(exact > 0, gain_preference[:, rows, cols], losable)[k_of, c_of]
        rank = np.empty(n_free)
        rank[np.lexsort((c_of, -preference))] = np.arange(n_free)
        cost = np.concatenate([1.0 - 2.0 * fraction[k_of, c_of] + 1e-6 * rank / n_free, np.zeros(n)])
        keep = LinearConstraint(np.concatenate([np.zeros(n_free), np.ones(n)])[None], -np.inf, closest.fun + 1e-7 * max(1.0, abs(closest.fun)))
        nearest = milp(cost, constraints=constraints + [keep], integrality=integrality, bounds=bounds, options=options)
        if not nearest.success:
            raise NameError('Region ' + str(region) + ': rounding to whole pixels failed (' + nearest.message + ').')
        up = np.zeros(exact.shape)
        up[k_of, c_of] = np.round(nearest.x[:n_free])
        rounded = (floor + up).astype(np.int64)
        pixels[:, rows, cols] = rounded
        residual[:, region] = (rounded * area).sum(axis=1) - given_total
    return {'budgets': pixels * pixel_ha[None].astype(np.float64), 'pixels': pixels, 'residual': residual}

def route_residual_to_adjacent_cells(targets, capacity, region_ids, weights, neighborhood, zero_weight_cells, class_capacity=None):
    """Keep each coarse cell's expansion targets where they fit, and move only the excess to nearby cells of its region.

    In each cell, the targets of all classes share one eligible capacity. Where they exceed it, every class keeps the
    same fraction of its target, and the rest is the residual. The residual moves outwards ring by ring. Ring n of a
    source cell is every cell n steps away along cells of the same region, so it never crosses into another region
    or through a cell with no region, and a zero-capacity cell of the same region passes the path on. All sources
    take a ring at the same time. Inside a ring, the cells with positive weight for the class are offered the residual
    in proportion to their weight. When zero_weight_cells is 'after_positive', zero-weight cells of the same ring are
    then offered what is left, in proportion to their spare capacity. Where offers exceed a cell's spare capacity,
    each is cut by the same fraction, so the result does not depend on class or cell order. Residual that no
    reachable cell can take stays unplaced at its source cell, and the caller decides what to do with it. The stopping tolerance, 1e-9 of the largest capacity,
    only ends the loop: whatever residual is left, however small, is reported in 'unplaced', and hectares are
    checked to be conserved per region and class to 1e-9 ha.

    Args:
        targets (ndarray): (n_classes, rows, cols) expansion hectares, all >= 0.
        capacity (ndarray): (rows, cols) eligible hectares a cell can give to all classes together, >= 0.
        region_ids (ndarray): (rows, cols) integer region ids; 0 is no region.
        weights (ndarray): (n_classes, rows, cols) preference for receiving residual, >= 0.
        neighborhood (str): 'rook' (4 neighbours) or 'queen' (8 neighbours).
        zero_weight_cells (str): 'after_positive' or 'never'.
        class_capacity (ndarray): optional (n_classes, rows, cols), the most each class may take in each cell, >= 0.
            When given, a class keeps and receives no more than this, a cell where it is used up is not offered that
            class's residual, and the cell's shared capacity is filled with capped_proportional_fill so a capped class
            leaves its share to the others. When None, the result is the plain proportional one above.

    Returns:
        dict: 'targets' the routed targets, 'initial' the part kept in place, 'unplaced' residual left at its source
            cell, all (n_classes, rows, cols), and 'rings' the furthest ring that received residual.

    Raises:
        NameError: on negative inputs, mismatched shapes, unknown options, targets outside every region, or if
            routing failed to conserve hectares per region and class.
    """
    targets = np.asarray(targets, dtype=np.float64)
    capacity = np.asarray(capacity, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    region_ids = np.asarray(region_ids)
    if targets.ndim != 3 or targets.shape != weights.shape or targets.shape[1:] != capacity.shape or capacity.shape != region_ids.shape:
        raise NameError('targets and weights must be (n_classes, rows, cols), and capacity and region_ids (rows, cols).')
    if not (np.all(np.isfinite(targets)) and np.all(np.isfinite(capacity)) and np.all(np.isfinite(weights))):
        raise NameError('targets, capacity and weights must be finite. NaN or infinite capacity is not usable land.')
    if np.any(targets < 0) or np.any(capacity < 0) or np.any(weights < 0):
        raise NameError('targets, capacity and weights must be >= 0. Signed targets need a contraction rule first.')
    offsets = {'rook': [(-1, 0), (1, 0), (0, -1), (0, 1)],
               'queen': [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]}
    if neighborhood not in offsets:
        raise NameError('neighborhood must be rook or queen, not ' + str(neighborhood))
    if zero_weight_cells not in ('after_positive', 'never'):
        raise NameError('zero_weight_cells must be after_positive or never, not ' + str(zero_weight_cells))
    if np.any(targets.sum(axis=0)[region_ids == 0] > 0):
        raise NameError('Expansion targets in cells outside every region.')

    epsilon = 1e-9 * max(1.0, float(capacity.max(initial=0.0)))
    demand = targets.sum(axis=0)
    if class_capacity is None:
        kept_fraction = np.where(demand > capacity, capacity / np.where(demand > 0, demand, 1.0), 1.0)
        initial = targets * kept_fraction
        class_spare = None
    else:
        class_capacity = np.asarray(class_capacity, dtype=np.float64)
        if class_capacity.shape != targets.shape or not np.all(np.isfinite(class_capacity)) or np.any(class_capacity < 0):
            raise NameError('class_capacity must be finite, >= 0 and shaped like targets.')
        initial = np.zeros_like(targets)
        for r, c in zip(*np.nonzero(demand > 0)):
            initial[:, r, c] = capped_proportional_fill(targets[:, r, c], class_capacity[:, r, c], capacity[r, c])
        class_spare = np.maximum(class_capacity - initial, 0.0)
    residual = targets - initial
    spare = np.maximum(capacity - initial.sum(axis=0), 0.0)
    routed = initial.copy()
    n_classes, n_rows, n_cols = targets.shape

    sources = [(r, c) for r, c in zip(*np.nonzero(residual.sum(axis=0) > epsilon))]
    visited = {source: {source} for source in sources}
    frontier = {source: [source] for source in sources}
    furthest_ring = 0
    ring = 0
    while sources:
        ring += 1
        ring_cells = {}
        for source in sources:
            region = region_ids[source]
            next_frontier = []
            for r, c in frontier[source]:
                for dr, dc in offsets[neighborhood]:
                    cell = (r + dr, c + dc)
                    if 0 <= cell[0] < n_rows and 0 <= cell[1] < n_cols and cell not in visited[source] and region_ids[cell] == region:
                        visited[source].add(cell)
                        next_frontier.append(cell)
            frontier[source] = next_frontier
            ring_cells[source] = next_frontier
        tiers = ['positive', 'zero'] if zero_weight_cells == 'after_positive' else ['positive']
        for tier in tiers:
            for _ in range(n_rows * n_cols + 1):
                offers = []
                for source in sources:
                    for k in range(n_classes):
                        if residual[k][source] <= epsilon:
                            continue
                        cells = [cell for cell in ring_cells[source] if spare[cell] > epsilon
                                 and (class_spare is None or class_spare[k][cell] > epsilon)
                                 and ((weights[k][cell] > 0) if tier == 'positive' else (weights[k][cell] == 0))]
                        if not cells:
                            continue
                        shares = np.array([weights[k][cell] if tier == 'positive' else spare[cell] for cell in cells])
                        for cell, share in zip(cells, shares / shares.sum()):
                            offers.append((source, k, cell, residual[k][source] * share))
                if not offers:
                    break
                offered = {}
                for _, k, cell, amount in offers:
                    offered.setdefault(cell, np.zeros(n_classes))[k] += amount
                fraction = {}
                for cell, by_class in offered.items():
                    if class_spare is None:
                        fraction[cell] = np.full(n_classes, min(1.0, spare[cell] / by_class.sum()))
                    else:
                        taken = capped_proportional_fill(by_class, class_spare[:, cell[0], cell[1]], spare[cell])
                        fraction[cell] = np.where(by_class > 0, taken / np.where(by_class > 0, by_class, 1.0), 0.0)
                for source, k, cell, amount in offers:
                    accepted = amount * fraction[cell][k]
                    routed[k][cell] += accepted
                    residual[k][source] -= accepted
                    if class_spare is not None:
                        class_spare[k][cell] = max(class_spare[k][cell] - accepted, 0.0)
                    furthest_ring = max(furthest_ring, ring)
                for cell, by_class in offered.items():
                    spare[cell] = max(spare[cell] - float((by_class * fraction[cell]).sum()), 0.0)
        sources = [source for source in sources if residual[:, source[0], source[1]].sum() > epsilon and frontier[source]]

    unplaced = residual
    for region in np.unique(region_ids[region_ids != 0]):
        in_region = region_ids == region
        before = targets[:, in_region].sum(axis=1)
        after = routed[:, in_region].sum(axis=1) + unplaced[:, in_region].sum(axis=1)
        if not np.allclose(before, after, rtol=1e-12, atol=1e-9):
            raise NameError('Routing did not conserve hectares in region ' + str(region) + ': ' + str(before) + ' vs ' + str(after))
    return {'targets': routed, 'initial': initial, 'unplaced': unplaced, 'rings': furthest_ring}

def route_signed_budgets_to_adjacent_cells(signed_targets, class_ha, region_ids, gain_weights, loss_weights, neighborhood, zero_weight_cells,
                                           gain_class_capacity=None, gain_shared_capacity=None):
    """Turn signed coarse targets into budgets each cell can pay from its own land, moving only the excess to nearby cells.

    Losses are placed first. A class cannot lose more hectares in a cell than it holds there, so the part of a loss
    above the class's stock in that cell moves outwards to cells of the same region that still hold the class, split
    within a ring by loss_weights. Gains are placed second. Each cell may gain only what it loses, so the hectares
    lost in a cell are that cell's capacity for gains, shared by all gaining classes, and the
    part of the gains above it moves outwards the same way, split within a ring by each class's own gain_weights
    (for example the LuccME preference signal), not by capacity. Each class's gain and loss are then netted per cell.

    When a region's gains and losses balance and nothing is left unplaced, every cell's budgets sum to zero, because
    no cell gains more than it loses and the totals are equal. Hectares that no reachable cell can take are reported
    at their source cell, never scaled away.

    Args:
        signed_targets (ndarray): (n_classes, rows, cols) net hectares per class and coarse cell, gains positive.
        class_ha (ndarray): (n_classes, rows, cols) hectares of each class in each coarse cell, summed from the fine map.
        region_ids (ndarray): (rows, cols) integer region ids; 0 is no region.
        gain_weights (ndarray): (n_classes, rows, cols) each class's preference for receiving moved gains, >= 0.
        loss_weights (ndarray): (n_classes, rows, cols) each class's preference for receiving moved losses, >= 0.
        neighborhood (str): 'rook' or 'queen', as in route_residual_to_adjacent_cells.
        zero_weight_cells (str): 'after_positive' or 'never', as in route_residual_to_adjacent_cells.
        gain_class_capacity (ndarray): optional (n_classes, rows, cols), the land each class may take in each cell.
            Gains are then kept and moved only where their class may take land, so a cell that cannot take a class
            passes that class's gain on to cells that can.
        gain_shared_capacity (ndarray): optional (rows, cols), the land any gaining class may take in each cell, each
            pixel counted once. A cell's gain capacity is then the smaller of this and its placed losses.

    Returns:
        dict: 'budgets' (n_classes, rows, cols) the signed hectares to allocate; 'unplaced_loss' and 'unplaced_gain'
            (n_classes, rows, cols) hectares left at their source cell; 'cell_balance' (rows, cols) the sum of each
            cell's budgets, positive where the cell gains more than it loses.

    Raises:
        NameError: on mismatched shapes, non-finite values or negative stocks, and as route_residual_to_adjacent_cells.
    """
    signed_targets = np.asarray(signed_targets, dtype=np.float64)
    class_ha = np.asarray(class_ha, dtype=np.float64)
    gain_weights = np.asarray(gain_weights, dtype=np.float64)
    loss_weights = np.asarray(loss_weights, dtype=np.float64)
    if signed_targets.ndim != 3 or not (signed_targets.shape == class_ha.shape == gain_weights.shape == loss_weights.shape):
        raise NameError('signed_targets, class_ha, gain_weights and loss_weights must all be (n_classes, rows, cols).')
    if not (np.all(np.isfinite(signed_targets)) and np.all(np.isfinite(class_ha))) or np.any(class_ha < 0):
        raise NameError('signed_targets must be finite, and class_ha finite and >= 0.')
    losses = np.maximum(-signed_targets, 0.0)
    gains = np.maximum(signed_targets, 0.0)
    placed_losses = np.zeros_like(losses)
    unplaced_loss = np.zeros_like(losses)
    for k in range(losses.shape[0]):
        if np.any(losses[k] > 0):
            routed = route_residual_to_adjacent_cells(losses[k:k + 1], class_ha[k], region_ids, loss_weights[k:k + 1], neighborhood, zero_weight_cells)
            placed_losses[k] = routed['targets'][0]
            unplaced_loss[k] = routed['unplaced'][0]
    gain_capacity = placed_losses.sum(axis=0)
    if gain_shared_capacity is not None:
        gain_capacity = np.minimum(gain_capacity, np.asarray(gain_shared_capacity, dtype=np.float64))
    routed = route_residual_to_adjacent_cells(gains, gain_capacity, region_ids, gain_weights, neighborhood, zero_weight_cells,
                                              class_capacity=gain_class_capacity)
    budgets = routed['targets'] - placed_losses
    return {'budgets': budgets, 'unplaced_loss': unplaced_loss, 'unplaced_gain': routed['unplaced'], 'cell_balance': budgets.sum(axis=0)}

def placement_constraint_layers(p, calibration_path, task_name):
    """The multiplicative layers allocation applies, prepared exactly as allocation_zones prepares the coefficient table.

    Args:
        p (ProjectFlow): the run.
        calibration_path (str): from resolve_calibration_parameters_path.
        task_name (str): named in the error.

    Returns:
        tuple: layer names, resolved layer paths and coefficients (class by layer), as feasibility_constraint_layers.

    Raises:
        NameError: if a layer file is missing, and as feasibility_constraint_layers.
    """
    coefficients_df = prepare_allocation_coefficients(p, pd.read_csv(calibration_path), calibration_path)
    layer_names, layer_paths, layer_coefficients = feasibility_constraint_layers(coefficients_df, p.changing_class_labels)
    possible_dirs = [p.intermediate_dir, p.fine_processed_inputs_dir, p.input_dir, p.base_data_dir]
    layer_paths = [p.get_path(path, possible_dirs=possible_dirs) for path in layer_paths]
    missing = [path for path in layer_paths if not hb.path_exists(path)]
    if missing:
        raise NameError(task_name + ' cannot run ' + str(p.year) + ' without the constraint layers: ' + ', '.join(missing))
    return layer_names, layer_paths, layer_coefficients

def apportion_whole_cells(areas, n_cells):
    """Whole cells per class, in proportion to areas and summing to n_cells. Largest remainders first, then the larger area, then the class listed first."""
    areas = np.asarray(areas, dtype=np.float64)
    if n_cells == 0 or areas.sum() <= 0:
        return np.zeros(len(areas), dtype=np.int64)
    exact = areas / areas.sum() * n_cells
    cells = np.floor(exact).astype(np.int64)
    order = np.lexsort((np.arange(len(areas)), -areas, -np.round(exact - cells, 9)))
    cells[order[:n_cells - cells.sum()]] += 1
    return cells

def split_losses_among_gains(loss_cells, gain_cells):
    """From-to cells with every row sum equal to loss_cells and every column sum equal to gain_cells, each pair in proportion to both.

    Whole cells are given first. The cells left over go to the pairs with the largest remainders, as long as both classes still need one.
    Equal remainders go to the larger pair, then to the pair listed first.

    Args:
        loss_cells (array): cells each class gives up, 0 for a class that does not shrink.
        gain_cells (array): cells each class gains, with the same total. No class may both gain and lose.

    Returns:
        array: (n_classes, n_classes) whole cells from the row class to the column class.
    """
    loss_cells, gain_cells = np.asarray(loss_cells, dtype=np.int64), np.asarray(gain_cells, dtype=np.int64)
    total = loss_cells.sum()
    if total != gain_cells.sum() or np.any((loss_cells > 0) & (gain_cells > 0)):
        raise NameError('Gains and losses must have the same total, and no class may be in both.')
    if total == 0:
        return np.zeros((len(loss_cells), len(loss_cells)), dtype=np.int64)
    exact = np.outer(loss_cells, gain_cells) / total
    flows = np.floor(exact + 1e-9).astype(np.int64)
    rows, columns = loss_cells - flows.sum(axis=1), gain_cells - flows.sum(axis=0)
    remainder = np.round(exact - flows, 9).ravel()
    order = np.lexsort((np.arange(len(remainder)), -exact.ravel(), -remainder))
    # One round can leave more than one cell due between the same pair.
    while rows.any():
        for pair in order:
            i, j = divmod(int(pair), len(loss_cells))
            if rows[i] > 0 and columns[j] > 0:
                flows[i, j] += 1
                rows[i] -= 1
                columns[j] -= 1
    return flows

def placeable_flows(loss_cells, gain_cells, preferred, group_donor, group_can_become, group_size):
    """The from-to cells nearest to preferred that can be placed, among those that place the most cells.

    Cells of one donor class that can become the same classes form a group. The largest placement is found first, then, at that size, the smallest
    total deviation from preferred. Where several solutions are equally near, the solver picks one, so this can depend on class order.

    Args:
        preferred (array): (n_classes, n_classes) from-to cells to stay near.
        group_donor (array): class position of each group.
        group_can_become (array): (n_groups, n_classes) True where the group's cells may become the class.
        group_size (array): cells in each group.

    Returns:
        tuple: (n_classes, n_classes) whole cells, and the largest number of cells any assignment can place.
    """
    from scipy.optimize import linprog
    n = len(loss_cells)
    pairs = [(g, j) for g in range(len(group_size)) for j in range(n) if group_can_become[g, j] and loss_cells[group_donor[g]] > 0 and gain_cells[j] > 0]
    if not pairs:
        return np.zeros((n, n), dtype=np.int64), 0
    donor = np.array([group_donor[g] for g, _ in pairs])
    group, receiver = np.array([g for g, _ in pairs]), np.array([j for _, j in pairs])
    limits = np.vstack([group == g for g in range(len(group_size))] + [donor == i for i in range(n)] + [receiver == j for j in range(n)]).astype(float)
    bounds = np.concatenate([group_size, loss_cells, gain_cells]).astype(float)
    largest = int(round(-linprog(-np.ones(len(pairs)), A_ub=limits, b_ub=bounds, method='highs').fun))
    # Deviations above and below preferred for each from-to pair follow the placement variables.
    n_pairs = n * n
    flow_of = np.zeros((n_pairs, len(pairs)))
    flow_of[donor * n + receiver, np.arange(len(pairs))] = 1
    cost = np.concatenate([np.zeros(len(pairs)), np.ones(2 * n_pairs)])
    equal = np.vstack([np.hstack([flow_of, -np.eye(n_pairs), np.eye(n_pairs)]), np.concatenate([np.ones(len(pairs)), np.zeros(2 * n_pairs)])])
    solution = linprog(cost, A_ub=np.hstack([limits, np.zeros((len(limits), 2 * n_pairs))]), b_ub=bounds, A_eq=equal,
                       b_eq=np.concatenate([preferred.ravel().astype(float), [largest]]), method='highs')
    flows = flow_of @ solution.x[:len(pairs)]
    if np.abs(flows - np.round(flows)).max() > 1e-6:
        raise NameError('The solver returned a split that is not in whole cells.')
    return np.round(flows).astype(np.int64).reshape(n, n), largest

# Numerical settings for the prior-based from-to rules. Every value is an argument of the functions below; these are only the defaults.
PRIOR_SHARE_NUMERICS = {
    'alpha': 0.05,                       # weight of the proportional shares mixed into the historical shares
    'fit_tolerance_counts': 1e-9,        # largest margin residual of the count fit, in cells
    'fit_tolerance_normalized': 1e-10,   # largest margin residual of the hectare fit, as a share of the total
    'max_iterations': 10000,             # row-then-column scalings before the fit is reported as not converged
    'snap_tolerance': 1e-8,              # cells within this of a whole number are first treated as that whole number
    'equal_total_tolerance': 1e-9,       # hectare totals within this share of each other are treated as equal for the hectare fit
}

def pair_support(donor, can_become, n_classes):
    """Which class may give cells to which, from the groups of interchangeable cells.

    Args:
        donor (array): class position of each group.
        can_become (array): (n_groups, n_classes) whether the group's cells may become the class.
        n_classes (int): number of classes.

    Returns:
        array: (n_classes, n_classes) True where at least one cell of the row class may become the column class. The diagonal is False.
    """
    support = np.zeros((n_classes, n_classes), dtype=bool)
    for g, i in enumerate(donor):
        support[i] |= np.asarray(can_become[g], dtype=bool)
    np.fill_diagonal(support, False)
    return support

def transition_prior(loss, gain, support, history=None, alpha=1.0):
    """Preferred from-to amounts: each losing class split among the gaining classes it may become.

    The proportional shares b split a donor's loss in proportion to the gains of the receivers it may become. The historical shares h split it in
    proportion to the pooled gross historical transitions from that donor to those receivers, renormalized over them. A donor with no historical
    transition to any of its current receivers takes h = b and is flagged. The prior is loss * (b + (1 - alpha) * (h - b)), which is
    (1 - alpha) * h + alpha * b written so that alpha = 1, or h = b, gives b exactly. With history None, h = b for every donor.

    Args:
        loss (array): hectares (or cells) each class loses, 0 for a class that does not lose.
        gain (array): hectares (or cells) each class gains.
        support (array): (n_classes, n_classes) where the row class may become the column class (see pair_support).
        history (array): (n_classes, n_classes) pooled gross historical transition hectares, row class to column class, never net of the reverse
            flow. Only off-diagonal entries on the current support are used. None for the proportional prior.
        alpha (float): weight of the proportional shares, in [0, 1].

    Returns:
        tuple: (n_classes, n_classes) prior, (n_classes,) True where a donor fell back to the proportional shares, (n_classes,) True where a losing
            class has no receiver it may become.
    """
    loss, gain = np.asarray(loss, dtype=np.float64), np.asarray(gain, dtype=np.float64)
    if not 0.0 <= alpha <= 1.0:
        raise NameError('alpha must be between 0 and 1, not ' + str(alpha))
    if history is not None:
        history = np.asarray(history, dtype=np.float64)
        if history.shape != support.shape or not np.all(np.isfinite(history)) or np.any(history < 0):
            raise NameError('history must be a finite, non-negative (n_classes, n_classes) array of gross transitions.')
    n = len(loss)
    allowed = support & (loss[:, None] > 0) & (gain[None, :] > 0)
    proportional, historical = np.zeros((n, n)), np.zeros((n, n))
    fallback, unsupported = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    for i in np.flatnonzero(loss > 0):
        receivers = allowed[i]
        if not receivers.any():
            unsupported[i] = True
            continue
        proportional[i, receivers] = gain[receivers] / gain[receivers].sum()
        evidence = None if history is None else history[i, receivers]
        if evidence is None or evidence.sum() <= 0:
            historical[i] = proportional[i]
            fallback[i] = history is not None
        else:
            historical[i, receivers] = evidence / evidence.sum()
    prior = loss[:, None] * (proportional + (1.0 - alpha) * (historical - proportional))
    return prior, fallback, unsupported

def exact_max_flow(capacity, source, sink):
    """Maximum flow by shortest augmenting paths, in exact arithmetic (int or Fraction capacities).

    Args:
        capacity (dict): {(from_node, to_node): capacity}.

    Returns:
        tuple: the flow value and {(from_node, to_node): flow}.
    """
    from collections import deque
    residual, neighbours = dict(capacity), {}
    for u, v in capacity:
        residual.setdefault((v, u), 0)
        neighbours.setdefault(u, set()).add(v)
        neighbours.setdefault(v, set()).add(u)
    value = 0
    while True:
        parent, queue = {source: None}, deque([source])
        while queue and sink not in parent:
            u = queue.popleft()
            for v in sorted(neighbours.get(u, ()), key=str):
                if v not in parent and residual[(u, v)] > 0:
                    parent[v] = u
                    queue.append(v)
        if sink not in parent:
            return value, {e: capacity[e] - residual[e] for e in capacity}
        path, v = [], sink
        while parent[v] is not None:
            path.append((parent[v], v))
            v = parent[v]
        push = min(residual[e] for e in path)
        for u, v in path:
            residual[(u, v)] -= push
            residual[(v, u)] += push
        value += push

def support_feasibility(row, column, support, equal_total_tolerance=PRIOR_SHARE_NUMERICS['equal_total_tolerance']):
    """Whether the margins can be met on the support, and the largest flow each supported edge can carry, both decided exactly.

    The margins are converted to exact fractions (a float is a fraction exactly), so no solver tolerance decides anything. Feasibility is a maximum
    flow. An edge's largest flow is what a feasible flow already puts on it plus the most that can circulate back from its column to its row, down
    edges that carry flow and up any supported edge. An edge whose largest flow is exactly zero is removed: no flow that meets the margins uses it.
    Totals that differ by at most equal_total_tolerance of the larger are made equal by scaling the columns to the row total, and the change is
    returned. Larger differences are infeasible. Where the largest flow falls short of the total by at most equal_total_tolerance of it, the margins
    miss a cut the support makes tight only by rounding, and the status is 'numerical failure': nothing shows the margins cannot be met. Whole-cell
    margins below 1 / equal_total_tolerance cells fall short by at least one cell, so they are never a numerical failure.

    Args:
        row (array): row margins (losses), non-negative.
        column (array): column margins (gains), non-negative.
        support (array): (n_rows, n_columns) where flow is permitted.

    Returns:
        dict: status ('feasible', 'infeasible' or 'numerical failure'), reduced_support (the support without edges that carry nothing),
            forced_zero (list of (row, column) edges removed), largest_share ({edge: largest flow as a share of the total}), total_adjustment (row
            total minus column total, before scaling), detail (str).
    """
    from fractions import Fraction
    exact = lambda values: [Fraction(int(v)) if isinstance(v, (int, np.integer)) else Fraction(float(v)) for v in values]
    row, column = exact(row), exact(column)
    total, column_total = sum(row), sum(column)
    result = {'status': 'feasible', 'reduced_support': np.zeros(support.shape, dtype=bool), 'forced_zero': [], 'largest_share': {},
              'total_adjustment': 0.0, 'detail': ''}
    if total == 0 and column_total == 0:
        return dict(result, detail='zero total')
    if column_total == 0 or abs(total - column_total) > Fraction(equal_total_tolerance) * max(total, column_total):
        return dict(result, status='infeasible', detail='row and column totals differ')
    result['total_adjustment'] = float(total - column_total)
    column = [c * total / column_total for c in column]
    edges = [(int(i), int(j)) for i, j in np.argwhere(support) if row[i] > 0 and column[j] > 0]
    unbounded = 2 * total + 1
    capacity = {('source', ('row', i)): row[i] for i in range(len(row)) if row[i] > 0}
    capacity.update({(('column', j), 'sink'): column[j] for j in range(len(column)) if column[j] > 0})
    capacity.update({(('row', i), ('column', j)): unbounded for i, j in edges})
    value, flow = exact_max_flow(capacity, 'source', 'sink')
    if value != total:
        status = 'numerical failure' if total - value <= Fraction(equal_total_tolerance) * total else 'infeasible'
        return dict(result, status=status, detail='no flow meets the margins on this support (short by %.6g)' % float(total - value))
    used = {edge: flow[(('row', edge[0]), ('column', edge[1]))] for edge in edges}
    for i, j in edges:
        cycle = {(('column', k), ('row', r)): used[(r, k)] for r, k in edges if used[(r, k)] > 0 and (r, k) != (i, j)}
        cycle.update({(('row', r), ('column', k)): unbounded for r, k in edges if (r, k) != (i, j)})
        largest = used[(i, j)] + exact_max_flow(cycle, ('column', j), ('row', i))[0]
        result['largest_share'][(i, j)] = float(largest / total)
        if largest > 0:
            result['reduced_support'][i, j] = True
        else:
            result['forced_zero'].append((i, j))
    return result

def fit_to_margins(prior, row, column, support, tolerance, max_iterations=PRIOR_SHARE_NUMERICS['max_iterations']):
    """The matrix nearest the prior in generalized Kullback-Leibler divergence with these row and column sums, by row-then-column scaling.

    The prior is restricted to the support and the margins are divided by their total while iterating, then the result is scaled back. Only the
    prior's within-row and within-column ratios matter, so its row scale is not a weight. Pass a support from support_feasibility, without forced
    zeros, or the scaling may only approach the margins.

    Args:
        prior (array): (n_rows, n_columns) non-negative prior.
        row (array): row margins.
        column (array): column margins, with the same total.
        support (array): where flow is permitted.
        tolerance (float): largest absolute margin residual accepted, in the margins' own units.
        max_iterations (int): scalings before giving up.

    Returns:
        tuple: fitted matrix, iterations used, largest absolute margin residual, and whether it is within tolerance.
    """
    row, column = np.asarray(row, dtype=np.float64), np.asarray(column, dtype=np.float64)
    total = row.sum()
    fitted = np.where(support, np.asarray(prior, dtype=np.float64), 0.0)
    if total == 0:
        return np.zeros(fitted.shape), 0, 0.0, True
    if fitted.sum() <= 0:
        return np.zeros(fitted.shape), 0, float(max(row.max(), column.max())), False
    fitted = fitted / fitted.sum()
    row_share, column_share = row / total, column / total
    residual = np.inf
    for iteration in range(1, max_iterations + 1):
        sums = fitted.sum(axis=1)
        fitted = fitted * np.divide(row_share, sums, out=np.zeros_like(row_share), where=sums > 0)[:, None]
        sums = fitted.sum(axis=0)
        fitted = fitted * np.divide(column_share, sums, out=np.zeros_like(column_share), where=sums > 0)[None, :]
        residual = max(np.abs(fitted.sum(axis=1) - row_share).max(), np.abs(fitted.sum(axis=0) - column_share).max()) * total
        if residual <= tolerance:
            return fitted * total, iteration, float(residual), True
    return fitted * total, max_iterations, float(residual), False

def infeasible_on_prior(prior, row, column, support, equal_total_tolerance):
    """Why no scaling of the prior can meet the margins, or '' where that is not shown.

    Scaling never fills a pair whose prior is zero, such as a pair the history never saw at a proportional weight of 0. The margins can then be met on
    the pair support and still be out of reach. Only an exact support check on the pairs with a positive prior is taken as proof.
    """
    feasibility = support_feasibility(row, column, support & (prior > 0), equal_total_tolerance)
    return feasibility['detail'] if feasibility['status'] == 'infeasible' else ''

def can_complete_rounding(rows, columns, candidates, n_columns):
    """Whether one more cell on some of the candidate pairs, at most one each, can make up exactly the rows and columns still owed."""
    if rows.sum() != columns.sum() or np.any(rows < 0) or np.any(columns < 0):
        return False
    capacity = {('source', ('row', i)): int(r) for i, r in enumerate(rows) if r > 0}
    capacity.update({(('column', j), 'sink'): int(c) for j, c in enumerate(columns) if c > 0})
    capacity.update({(('row', p // n_columns), ('column', p % n_columns)): 1 for p in candidates})
    return exact_max_flow(capacity, 'source', 'sink')[0] == int(rows.sum())

def round_to_margins(exact, row, column, support, snap_tolerance=PRIOR_SHARE_NUMERICS['snap_tolerance']):
    """Whole cells with exactly these row and column sums, each pair the floor or the ceiling of its exact value, zero off the support.

    Floors come first. Each remaining cell goes up by one in the order: remainder rounded to 1e-9 (largest first), then the exact value at full
    precision (largest first), then pair order (row by row). A cell goes up only if the rows and columns still owed can then be completed from the
    cells after it, so the greedy never strands a row. Such a rounding always exists when the exact matrix has these margins. Values within
    snap_tolerance of a whole number are first treated as that number. If that leaves no completion, the unsnapped values are used.

    Args:
        exact (array): (n_rows, n_columns) non-negative values with row sums row and column sums column, up to rounding error.
        row (array): whole-number row sums.
        column (array): whole-number column sums.
        support (array): where cells are permitted.

    Returns:
        tuple: (n_rows, n_columns) whole cells or None, and a status: 'snapped', 'unsnapped' or 'numerical failure'.
    """
    row, column = np.asarray(row, dtype=np.int64), np.asarray(column, dtype=np.int64)
    exact = np.where(support, np.maximum(np.asarray(exact, dtype=np.float64), 0.0), 0.0)
    n_columns = exact.shape[1]

    def attempt(values):
        floors = np.floor(values).astype(np.int64)
        remainder = values - floors
        rows, columns = row - floors.sum(axis=1), column - floors.sum(axis=0)
        rounded = np.round(remainder, 9).ravel()
        candidates = sorted((p for p in range(values.size) if support.flat[p] and remainder.flat[p] > 0),
                            key=lambda p: (-rounded[p], -values.flat[p], p))
        if not can_complete_rounding(rows, columns, candidates, n_columns):
            return None
        for k, p in enumerate(candidates):
            i, j = divmod(p, n_columns)
            if rows[i] > 0 and columns[j] > 0:
                rows[i] -= 1
                columns[j] -= 1
                if can_complete_rounding(rows, columns, candidates[k + 1:], n_columns):
                    floors[i, j] += 1
                else:
                    rows[i] += 1
                    columns[j] += 1
        if rows.any() or columns.any():
            return None
        return floors

    nearest = np.round(exact)
    for status, values in (('snapped', np.where(np.abs(exact - nearest) <= snap_tolerance, nearest, exact)), ('unsnapped', exact)):
        cells = attempt(values)
        if cells is not None:
            within = (cells >= np.floor(values)) & (cells <= np.ceil(values))
            if (cells.sum(axis=1) == row).all() and (cells.sum(axis=0) == column).all() and within.all() and not cells[~support].any():
                return cells, status
    return None, 'numerical failure'

def preferred_flows_from_prior(prior, loss_cells, gain_cells, support, numerics):
    """Whole-cell from-to counts for one pass of the prior-based rules: support check, count fit of the prior, controlled rounding.

    Returns:
        tuple: (n_classes, n_classes) whole cells or None, and a dict with status ('ok' or the reason it failed) and what was found.
    """
    n = len(loss_cells)
    info = {'status': 'ok', 'forced_zero_counts': [], 'fit_iterations_counts': 0, 'fit_residual_counts': 0.0, 'rounding': ''}
    if loss_cells.sum() == 0:
        return np.zeros((n, n), dtype=np.int64), info
    # Whole-cell margins must balance exactly: at a billion cells a one-cell imbalance is within any relative tolerance but is still a cell.
    feasibility = support_feasibility(loss_cells, gain_cells, support, equal_total_tolerance=0)
    info['forced_zero_counts'] = feasibility['forced_zero']
    if feasibility['status'] != 'feasible':
        info['status'] = 'count margins infeasible on pair support: ' + feasibility['detail']
        return None, info
    fitted, iterations, residual, converged = fit_to_margins(prior, loss_cells, gain_cells, feasibility['reduced_support'],
                                                             numerics['fit_tolerance_counts'], numerics['max_iterations'])
    info.update({'fit_iterations_counts': iterations, 'fit_residual_counts': residual})
    if not converged:
        impossible = infeasible_on_prior(prior, loss_cells, gain_cells, support, 0)
        info['status'] = ('count margins infeasible on historical prior support: ' + impossible if impossible else
                          'numerical failure: count fit did not converge (residual %.3g cells after %d iterations)' % (residual, iterations))
        return None, info
    cells, rounding = round_to_margins(fitted, loss_cells, gain_cells, feasibility['reduced_support'], numerics['snap_tolerance'])
    info['rounding'] = rounding
    if cells is None:
        info['status'] = 'numerical failure: no floor-or-ceiling rounding found'
    return cells, info

def suitability_scores(layers_3d, coefficients, layer_types):
    """The scores both allocation kernels rank by: additive layers summed (type 2), then multiplicative layers applied (type 1)."""
    if not np.isin(layer_types, (1, 2)).all():
        raise NameError('layer_types must be 1 (multiplicative) or 2 (additive).')
    scores = np.tensordot(coefficients[:, layer_types == 2], layers_3d[layer_types == 2], axes=1)
    for k in np.flatnonzero(layer_types == 1):
        scores *= 1.0 - (1.0 - coefficients[:, k])[:, None, None] * layers_3d[k]
    return scores

def group_cells_by_donor_and_eligibility(start, valid, class_ids, eligible):
    """Cells of one class that may become the same classes are interchangeable when only numbers or areas matter.

    Returns:
        tuple: class position of each group, (n_groups, n_classes) whether it may become each class, and the group of each cell, -1 where a cell may not change.
    """
    n = len(class_ids)
    movable = np.array([(start == i) & (valid == 1) for i in class_ids])
    codes = (eligible * (2 ** np.arange(n))[:, None, None]).sum(axis=0)
    position = np.where(movable.any(axis=0), movable.argmax(axis=0), -1)
    inside = position >= 0
    groups, labels = np.unique(np.stack([position, codes])[:, inside], axis=1, return_inverse=True)
    group_of_cell = np.full(start.shape, -1)
    group_of_cell[inside] = labels.ravel()
    return groups[0], (groups[1][:, None] // (2 ** np.arange(n))) % 2 == 1, group_of_cell

def find_impossible_requests(request, tolerance, donor, can_become, group_ha):
    """Which classes no whole-cell net allocation can meet, shown by a relaxation that lets every cell be split.

    Only losing classes give land, only gaining classes take it, and no class moves further than its request plus the tolerance. What the relaxation cannot
    reach, whole cells cannot reach either. What it can reach may still be out of reach in whole cells.

    Args:
        request (array): net hectares per class, gains positive.
        tolerance (float): hectares a class may miss by and still be met.
        donor (array): class position of each group of interchangeable cells.
        can_become (array): (n_groups, n_classes) whether the group may become the class.
        group_ha (array): hectares of each group.

    Returns:
        tuple: (n_classes,) True where the class cannot be met whatever the others get, and whether the classes cannot all be met together.
    """
    from scipy.optimize import linprog
    n = len(request)
    pairs = [(g, j) for g in range(len(donor)) for j in range(n) if can_become[g, j] and request[donor[g]] < 0 and request[j] > 0]
    size, moved = np.abs(request), np.zeros((n, len(pairs)))
    for v, (g, j) in enumerate(pairs):
        moved[donor[g], v] = moved[j, v] = 1
    needed = np.maximum(size - tolerance, 0.0)
    if not pairs:
        return needed > 1e-9, bool((needed > 1e-9).any())
    limits = np.vstack([np.array([[float(g == h) for g, _ in pairs] for h in range(len(donor))]), moved])
    bounds = np.concatenate([group_ha, size + tolerance])
    alone = np.array([needed[k] > 1e-9 and -linprog(-moved[k], A_ub=limits, b_ub=bounds, method='highs').fun < needed[k] - 1e-6 for k in range(n)])
    together = linprog(np.zeros(len(pairs)), A_ub=np.vstack([limits, -moved]), b_ub=np.concatenate([bounds, 1e-6 - needed]), method='highs')
    return alone, together.status == 2

PRIOR_FROM_TO_RULES = ('proportional_joint_rounding', 'historical_joint_rounding')

def place_net_change_in_cell(request, start, layers, coefficients, layer_types, valid, class_ids, area, donor, can_become, group_of_cell, from_to_rule,
                             max_passes, history=None, numerics=None, diagnostics=None):
    """Place one coarse cell's net request for allocate_net_change.

    For the prior-based rules the from-to split of each pass comes from preferred_flows_from_prior, then placeable_flows. If a losing class has no
    receiver it may become, the hectare or count margins cannot be met on the pair support, or a numerical step fails, the cell is left unchanged and
    diagnostics['status'] says why. Nothing falls back to another rule.

    Args:
        history (array): pooled gross historical transitions for 'historical_joint_rounding', else None.
        numerics (dict): settings as in PRIOR_SHARE_NUMERICS, for the prior-based rules.
        diagnostics (dict): filled with the working margins, the status and one record per pass, if given.

    Returns:
        tuple: the map, and whether the split asked for cells that could not be placed.
    """
    from seals import seals_cython_functions
    from_to_rule = canonical_from_to_rule(from_to_rule)
    n = len(class_ids)
    tolerance = area[valid == 1].max(initial=0.0)
    initial = np.array([area[start == i].sum() for i in class_ids])
    movable = np.array([(start == i) & (valid == 1) for i in class_ids])
    stock, stock_cells = np.array([area[m].sum() for m in movable]), movable.sum(axis=(1, 2))
    loss, gain = np.minimum(np.maximum(-request, 0.0), stock), np.maximum(request, 0.0)
    # Where the totals differ by more than a cell, the larger one is reduced in proportion and the difference is reported.
    if loss.any() and gain.any() and abs(loss.sum() - gain.sum()) > tolerance:
        total = min(loss.sum(), gain.sum())
        loss, gain = loss * total / loss.sum(), gain * total / gain.sum()
    target = gain - loss
    best, best_error, best_short, seen = start, np.abs(target).max(initial=0.0), False, set()
    record = diagnostics if diagnostics is not None else {}
    record.update({'status': 'ok', 'requested_ha': np.array(request, dtype=np.float64), 'working_loss_ha': loss.copy(), 'working_gain_ha': gain.copy(),
                   'passes': []})
    if not (loss.any() and gain.any()):
        return best, best_short
    group_sizes = np.bincount(group_of_cell[group_of_cell >= 0], minlength=len(donor))
    prior = support = None
    if from_to_rule in PRIOR_FROM_TO_RULES:
        support = pair_support(donor, can_become, n)
        historical = from_to_rule == 'historical_joint_rounding'
        prior, fallback, unsupported = transition_prior(loss, gain, support, history if historical else None, numerics['alpha'] if historical else 1.0)
        record.update({'pair_support': support, 'prior_ha': prior, 'history_fallback_classes': [int(class_ids[k]) for k in np.flatnonzero(fallback)]})
        if unsupported.any():
            record['status'] = 'refused: positive donor with no permissible recipient, classes ' + str([int(class_ids[k]) for k in np.flatnonzero(unsupported)])
            return start, False
        if abs(loss.sum() - gain.sum()) <= numerics['equal_total_tolerance'] * max(loss.sum(), gain.sum()):
            feasibility = support_feasibility(loss, gain, support, numerics['equal_total_tolerance'])
            record.update({'forced_zero_ha': feasibility['forced_zero'], 'largest_share_ha': feasibility['largest_share'],
                           'hectare_total_adjustment_ha': feasibility['total_adjustment']})
            if feasibility['status'] != 'feasible':
                kind = 'hectare margins infeasible on pair support' if feasibility['status'] == 'infeasible' else 'numerical failure in hectare support check'
                record['status'] = 'refused: ' + kind + ': ' + feasibility['detail']
                return start, False
            # The fit targets the margins the support check judged: the gains scaled to the loss total, a change within equal_total_tolerance.
            # The working and requested hectares are not changed, and the fit's gap to the unscaled working margins is recorded beside it.
            fit_gain = gain * (loss.sum() / gain.sum())
            fitted, iterations, residual, converged = fit_to_margins(prior, loss, fit_gain, feasibility['reduced_support'],
                                                                     numerics['fit_tolerance_normalized'] * loss.sum(), numerics['max_iterations'])
            gap = max(np.abs(fitted.sum(axis=1) - loss).max(), np.abs(fitted.sum(axis=0) - gain).max())
            record.update({'hectare_fit': fitted, 'hectare_fit_iterations': iterations, 'hectare_fit_residual_ha': residual, 'hectare_fit_gain_ha': fit_gain,
                           'hectare_fit_gap_to_working_ha': float(gap)})
            if not converged:
                impossible = infeasible_on_prior(prior, loss, fit_gain, support, numerics['equal_total_tolerance'])
                record['status'] = 'refused: ' + (
                    'hectare margins infeasible on historical prior support: ' + impossible if impossible else
                    'numerical failure: hectare fit did not converge (residual %.3g ha after %d iterations)' % (residual, iterations))
                return start, False
        else:
            # Unequal only within one cell's area, which the inherited rule leaves as it is. The hectare fit is a diagnostic, so it is not run.
            record['hectare_fit_note'] = 'working hectare margins differ by %.6g ha after the inherited stock cap, within tolerance; hectare fit not run' % (
                loss.sum() - gain.sum())
    donor_ha, receiver_ha = np.full(n, area[valid == 1].mean()), np.full(n, area[valid == 1].mean())
    for _ in range(max_passes):
        loss_exact, gain_exact = loss / donor_ha, gain / receiver_ha
        loss_cells = np.minimum(apportion_whole_cells(loss_exact, int(round((loss_exact.sum() + gain_exact.sum()) / 2))), stock_cells)
        gain_cells = apportion_whole_cells(gain_exact, int(loss_cells.sum()))
        step = {'loss_cells': loss_cells, 'gain_cells': gain_cells}
        if prior is None:
            flows = split_losses_among_gains(loss_cells, gain_cells)
            step['preferred'] = flows
            if from_to_rule == 'proportional_capacity':
                flows, step['largest_placeable'] = placeable_flows(loss_cells, gain_cells, flows, donor, can_become, group_sizes)
        else:
            preferred, info = preferred_flows_from_prior(prior, loss_cells, gain_cells, support, numerics)
            step.update(info)
            if preferred is None:
                record['passes'].append(step)
                record['status'] = 'refused: ' + info['status']
                return start, False
            step['preferred'] = preferred
            flows, step['largest_placeable'] = placeable_flows(loss_cells, gain_cells, preferred, donor, can_become, group_sizes)
        step['flows'] = flows
        record['passes'].append(step)
        if flows.tobytes() in seen:
            break
        seen.add(flows.tobytes())
        result = seals_cython_functions.seals_allocation_from_change_matrix(
            flows[None, None].astype(np.float64), start, layers, coefficients, layer_types, valid, class_ids, area, '', 0.0, '')
        change = np.array([area[result == i].sum() for i in class_ids]) - initial
        error = np.abs(change - target).max()
        step.update({'placed_cells': int((result != start).sum()), 'change_ha': change})
        if error < best_error or best is start:
            best, best_error, best_short = result, error, bool((result != start).sum() < loss_cells.sum())
            record['best_pass'] = len(record['passes']) - 1
        if error <= tolerance:
            break
        changed = result != start
        if not changed.any():
            break
        # A class with nothing placed yet is counted with the cells that did change, so it does not distort the others.
        for k, i in enumerate(class_ids):
            taken, given = changed & (result == i), changed & (start == i)
            receiver_ha[k] = area[taken if taken.any() else changed].mean()
            donor_ha[k] = area[given if given.any() else changed].mean()
    return best, best_short

def allocate_net_change(signed_ha, lulc, layers_3d, coefficients, layer_types, valid_mask, class_ids, ha, from_to_rule, max_passes=15, history_ha=None,
                        numerics=None, diagnostics=None):
    """Place net gains and net losses together, so each class ends every coarse cell at its area plus its request, and report what cannot be met.

    The request says what each class gains or loses, not which class takes from which. from_to_rule supplies that. Cells are then chosen by
    seals_allocation_from_change_matrix, the allocator calibration uses, so the eligibility, competition, tie and mask rules are its own. Only net change is
    placed: a class that gains gives up no cell and a class whose request is zero is left alone. Whole cells are placed, so a coarse cell with
    unequal cell areas is repeated with adjusted counts until every class is within its largest cell, at most max_passes times, and the pass
    with the smallest error is kept.

    from_to_rule:
        'proportional': every gaining class takes from every losing class in proportion to its request.
        'proportional_capacity': the same, changed as little as needed where the split, but not the totals, could not be placed. When several changes
            are equally small, the solver picks one, so renaming the classes can change it.
        'proportional_joint_rounding' (experimental): the proportional shares, restricted to the pairs the cells allow, fitted to each pass's
            whole-cell totals (fit_to_margins), rounded with every pair at the floor or ceiling of its share (round_to_margins), then repaired as
            above. It differs from 'proportional_capacity' only in how the split is rounded and in respecting pair support before the repair.
        'historical_joint_rounding' (experimental): as 'proportional_joint_rounding', with each donor's shares taken from history_ha mixed with the
            proportional shares by numerics['alpha'] (transition_prior). With alpha = 1, or no history for a donor, it equals the line above.
        Aliases (NET_CHANGE_FROM_TO_RULE_ALIASES) are accepted and replaced by these names first: 'proportional_unadjusted',
            'proportional_group_adjusted', and the earlier names 'controlled_proportional_repaired' and 'historical_repaired'.
        The two experimental rules refuse a coarse cell, leaving it unchanged with reason 'refused: ...', where a losing class has no receiver it may
        become, the margins cannot be met on the pairs the cells allow, or a numerical step fails.

    Args:
        signed_ha (array): (n_classes, coarse rows, coarse cols) net hectares, gains positive.
        lulc (array): (rows, cols) start map.
        layers_3d (array): (n_layers, rows, cols).
        coefficients (array): (n_classes, n_layers), in the order of class_ids.
        layer_types (array): 2 additive, 1 multiplicative.
        valid_mask (array): 1 where a cell may change. Protected land is 0 and gives nothing.
        class_ids (array): ids of the classes in the coefficients' order.
        ha (array): (rows, cols) hectares of each cell.
        history_ha (array): (n_classes, n_classes) pooled gross historical transition hectares, row class to column class, for 'historical_joint_rounding'.
        numerics (dict): overrides of PRIOR_SHARE_NUMERICS for the experimental rules.
        diagnostics (list): if given, one dict per coarse cell is appended with its row, column and what place_net_change_in_cell recorded.

    Returns:
        tuple: the map, and a DataFrame with one row per coarse cell and class. tolerance_ha is the coarse cell's largest valid cell. reason is given where a
            class is not met. Shown to be impossible for any whole-cell net allocation with these scores and this mask: 'loss exceeds the land that may
            change', 'impossible with these scores and requests' (the class itself), 'impossible together with the other requests'. The request's own
            fault: 'request does not balance' (the classes on the larger side). Otherwise the procedure missed it and nothing shows that it is impossible:
            'not placed by this split, not shown impossible' or 'whole cells, not shown impossible'. In a coarse cell an experimental rule refused,
            every class with a nonzero request is not met, however small the request, and its reason is the refusal.
    """
    from_to_rule = canonical_from_to_rule(from_to_rule)
    if from_to_rule not in NET_CHANGE_FROM_TO_RULES:
        raise NameError('from_to_rule must be one of ' + ', '.join(NET_CHANGE_FROM_TO_RULES) + ' (or an alias in NET_CHANGE_FROM_TO_RULE_ALIASES), not ' +
                        str(from_to_rule))
    if (from_to_rule == 'historical_joint_rounding') != (history_ha is not None):
        raise NameError('history_ha is required by historical_joint_rounding and used by no other rule.')
    numerics = dict(PRIOR_SHARE_NUMERICS, **(numerics or {}))
    class_ids, layer_types = np.asarray(class_ids, dtype=np.int64), np.asarray(layer_types, dtype=np.int64)
    lulc, valid_mask = np.asarray(lulc, dtype=np.int64), np.asarray(valid_mask, dtype=np.int64)
    layers_3d, coefficients = np.asarray(layers_3d, dtype=np.float64), np.ascontiguousarray(coefficients, dtype=np.float64)
    signed_ha, ha = np.asarray(signed_ha, dtype=np.float64), np.asarray(ha, dtype=np.float64)
    if not (np.all(np.isfinite(signed_ha)) and np.all(np.isfinite(ha[valid_mask == 1]))):
        raise NameError('Requests and cell areas must be finite.')
    n, n_rows, n_cols = signed_ha.shape
    resolution = lulc.shape[0] // n_rows
    if lulc.shape != (n_rows * resolution, n_cols * resolution) or coefficients.shape != (len(class_ids), len(layers_3d)) or n != len(class_ids):
        raise NameError('The map must hold a whole number of cells per coarse cell, with one request and one row of coefficients per class.')
    scores = suitability_scores(layers_3d, coefficients, layer_types)
    with np.errstate(invalid='ignore'):
        eligible = (scores != 0) & (scores > -999999999.0) & (valid_mask == 1)
    projected, rows = lulc.copy(), []
    for r, c in itertools.product(range(n_rows), range(n_cols)):
        block = np.s_[r * resolution:(r + 1) * resolution, c * resolution:(c + 1) * resolution]
        blocks = (slice(None),) + block
        start, valid, area, request = [np.ascontiguousarray(a) for a in (lulc[block], valid_mask[block], ha[block], signed_ha[:, r, c])]
        donor, can_become, group_of_cell = group_cells_by_donor_and_eligibility(start, valid, class_ids, eligible[blocks])
        record = {}
        result, short = place_net_change_in_cell(request, start, np.ascontiguousarray(layers_3d[blocks]), coefficients, layer_types, valid, class_ids, area,
                                                 donor, can_become, group_of_cell, from_to_rule, max_passes, history_ha, numerics, record)
        if diagnostics is not None:
            diagnostics.append(dict(record, coarse_row=r, coarse_col=c))
        projected[block] = result
        tolerance = float(area[valid == 1].max(initial=0.0))
        initial, final = [np.array([area[a == i].sum() for i in class_ids]) for a in (start, result)]
        met = np.abs(final - initial - request) <= tolerance + 1e-6
        reasons = [''] * n
        if record['status'] != 'ok':
            # A refused cell is left unchanged, so a request within one cell would otherwise look met.
            met &= request == 0
            reasons = [record['status'] if request[k] != 0 else '' for k in range(n)]
        elif not met.all():
            group_ha = np.array([area[group_of_cell == g].sum() for g in range(len(donor))])
            stock = np.array([area[(start == i) & (valid == 1)].sum() for i in class_ids])
            alone, together = find_impossible_requests(request, tolerance, donor, can_become, group_ha)
            for k in np.flatnonzero(~met):
                if -request[k] > stock[k] + tolerance:
                    reasons[k] = 'loss exceeds the land that may change'
                elif abs(request.sum()) > tolerance and request[k] * request.sum() > 0:
                    reasons[k] = 'request does not balance'
                elif alone[k]:
                    reasons[k] = 'impossible with these scores and requests'
                elif together:
                    reasons[k] = 'impossible together with the other requests'
                else:
                    reasons[k] = ('not placed by this split' if short else 'whole cells') + ', not shown impossible'
        for k, i in enumerate(class_ids):
            rows.append({'coarse_row': r, 'coarse_col': c, 'class_id': int(i), 'initial_ha': initial[k], 'requested_ha': request[k], 'final_ha': final[k],
                         'residual_ha': final[k] - initial[k] - request[k], 'tolerance_ha': tolerance, 'met': bool(met[k]), 'reason': reasons[k]})
    return projected, pd.DataFrame(rows)

def allocate_net_change_for_tile(coarse_change_3d, lulc, layers_3d, coefficients, layer_types, valid_mask, class_ids, class_labels, ha, from_to_rule,
                                 report_path, history_ha=None, numerics=None):
    """allocate_net_change for one allocation tile, in the form the allocation task writes, and its report saved beside the tile.

    Args:
        coarse_change_3d (array): (n_changing_classes, coarse rows, coarse cols) net hectares, as the allocation task reads them.
        coefficients (array): (n_changing_classes, n_layers).
        class_ids, class_labels: the changing classes, in the order of coarse_change_3d.
        from_to_rule (str): see allocate_net_change. There is no default.
        report_path (str): where the report is written, with a class_label column added.
        history_ha (array): for historical_joint_rounding only, as in allocate_net_change.
        numerics (dict): overrides of PRIOR_SHARE_NUMERICS, as in allocate_net_change.

    Returns:
        tuple: the map, a (n_changing_classes, rows, cols) array that is 1 where the class was placed, and an array that is 1 where any class was.
    """
    if from_to_rule is None:
        raise NameError('allocation_method net_change needs p.net_change_from_to_rule, one of ' + ', '.join(NET_CHANGE_FROM_TO_RULES) + '.')
    projected, report = allocate_net_change(coarse_change_3d, lulc, layers_3d, coefficients, layer_types, valid_mask, class_ids, ha, from_to_rule,
                                            history_ha=history_ha, numerics=numerics)
    report.insert(3, 'class_label', [class_labels[list(class_ids).index(i)] for i in report['class_id']])
    report.to_csv(report_path, encoding='utf-8-sig', index=False)
    changed = projected != lulc
    placed = np.stack([(changed & (projected == i)).astype(np.int64) for i in class_ids])
    return projected, placed, changed.astype(np.int64)

def regressor_ndv_mask(array, ndv):
    """Where a static regressor holds its declared no-data value.

    Args:
        array (numpy.ndarray): the regressor values as read from the file.
        ndv (float or None): the file's declared no-data value, from hb.get_ndv_from_path.

    Returns:
        numpy.ndarray: boolean, True at no-data cells. All False when the file declares no no-data value.
    """
    if ndv is None:
        return np.zeros(array.shape, dtype=bool)
    if np.isnan(ndv):
        return np.isnan(array)
    return array == ndv

def fill_regressor_ndv(array, invalid, layer_type):
    """Give a static regressor's no-data cells a value that does not decide their rank.

    An additive layer's no-data cells take the median of the block's valid cells, so the cell is ranked by the other
    regressors as if this one were typical there. A multiplicative layer's no-data cells take 0, which makes its factor
    1 - (1 - coefficient) * 0 = 1, so the layer neither favours nor forbids the cell. If the whole block is no-data, an
    additive layer also takes 0 and adds nothing.

    Args:
        array (numpy.ndarray): the regressor values, raw or normalized.
        invalid (numpy.ndarray): boolean, True at no-data cells (see regressor_ndv_mask).
        layer_type (str): 'additive' or 'multiplicative'.

    Returns:
        numpy.ndarray: float64 copy of array with no-data cells filled, or array itself if it has no no-data cell.
    """
    if not invalid.any():
        return array
    filled = array.astype(np.float64)
    if layer_type == 'multiplicative' or invalid.all():
        filled[invalid] = 0.0
    else:
        filled[invalid] = np.median(filled[~invalid])
    return filled

def load_static_regressor(path, block_list, layer_type, normalize):
    """Read one additive or multiplicative regressor block so that its no-data cells cannot decide a rank.

    The no-data value is the one the file declares. With normalize, the valid cells are normalized among themselves
    (hb.normalize_array subtracts the minimum, so a no-data value left in would squeeze every valid cell into a range
    near 1e-9). A block with no no-data cell is read exactly as before.

    Args:
        path (str): the regressor raster.
        block_list (list): [col, row, n_cols, n_rows] for hb.load_geotiff_chunk_by_cr_size.
        layer_type (str): 'additive' or 'multiplicative'.
        normalize (bool): log-normalize to [0, 1] as calibration does.

    Returns:
        numpy.ndarray: the block, ready for spatial_layers_3d.
    """
    array = hb.load_geotiff_chunk_by_cr_size(path, block_list)
    invalid = regressor_ndv_mask(array, hb.get_ndv_from_path(path))
    if not invalid.any():
        return np.nan_to_num(hb.normalize_array(array), nan=0.0) if normalize else array
    if normalize:
        normalized = np.zeros(array.shape, dtype=np.float64)
        if not invalid.all():
            normalized[~invalid] = np.nan_to_num(hb.normalize_array(array[~invalid]), nan=0.0)
        array = normalized
    return fill_regressor_ndv(array, invalid, layer_type)

CALIBRATION_ALLOCATION_METHODS = ('change_matrix', 'projection')

def _is_blank(value):
    """True for None, NaN, '' and 'nan': a definitions cell that carries no setting."""
    return value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() in ('', 'nan')

def _check_calibration_allocation_method(value, source):
    if value not in CALIBRATION_ALLOCATION_METHODS:
        raise NameError('calibration_allocation_method must be one of ' + str(CALIBRATION_ALLOCATION_METHODS) + ' or blank; '
                        + source + ' gives ' + repr(value))

def resolve_calibration_allocation_method(p):
    """Resolve the calibration allocation method of this project root: blank or absent means the default 'change_matrix'.

    'change_matrix' fits coefficients with the gross-transition allocator seals_allocation_from_change_matrix (the
    calibration SEALS has always used). 'projection' fits them with the allocator projection uses, Cython calibrate ->
    seals_allocation_gridded_input, on observed net hectare requests. Develop has one projection allocator; if p carries an
    allocation_method other than blank or 'gridded', projection-matched calibration refuses rather than falling back.

    One project root holds one fit: calibration tiles are stored under intermediate/calibration/<tile>/ with no scenario
    label. The setting may come from a calibration_allocation_method column of the scenarios CSV (blank cells carry no
    setting; two different non-blank values raise) or from p.calibration_allocation_method set before the first call. The
    first resolution is stored on p.calibration_allocation_method_resolved and wins from then on, so the per-row
    re-hydration in scenario loops (lulc_binaries and others) cannot switch the method midway; a CSV or attribute that
    later disagrees with it raises.

    Returns:
        str: the resolved method, also written back to p.calibration_allocation_method.

    Raises:
        NameError: on an unknown value, conflicting sources, or 'projection' with a non-gridded allocator.
    """
    csv_values = []
    scenarios_df = getattr(p, 'scenarios_df', None)
    if scenarios_df is not None and 'calibration_allocation_method' in getattr(scenarios_df, 'columns', []):
        csv_values = sorted({str(v).strip() for v in scenarios_df['calibration_allocation_method'] if not _is_blank(v)})
        for v in csv_values:
            _check_calibration_allocation_method(v, 'the scenarios CSV')
        if len(csv_values) > 1:
            raise NameError('The scenarios CSV sets calibration_allocation_method to ' + ' and '.join(csv_values) + ' on different rows. '
                            'A project root holds one calibration fit; use one value (or blank) on every row.')
    resolved = getattr(p, 'calibration_allocation_method_resolved', None)
    if resolved is None:
        attribute = getattr(p, 'calibration_allocation_method', None)
        attribute = None if _is_blank(attribute) else str(attribute).strip()
        if attribute is not None:
            _check_calibration_allocation_method(attribute, 'p.calibration_allocation_method')
        if csv_values and attribute is not None and attribute != csv_values[0]:
            raise NameError('p.calibration_allocation_method is ' + repr(attribute) + ' but the scenarios CSV says ' + repr(csv_values[0])
                            + '. The scenarios CSV is authoritative for a column it has; set the value there.')
        resolved = csv_values[0] if csv_values else (attribute or 'change_matrix')
    elif csv_values and csv_values[0] != resolved:
        raise NameError('calibration_allocation_method was resolved to ' + repr(resolved) + ' for this project root, but the scenarios CSV now says '
                        + repr(csv_values[0]) + '. Use a fresh project root for a different fit.')
    if resolved == 'projection':
        allocator = getattr(p, 'allocation_method', None)
        if allocator is not None and str(allocator).strip() not in ('', 'gridded', 'nan'):
            raise NameError('Projection-matched calibration supports only the gridded projection allocator; allocation_method is '
                            + repr(allocator) + '. No fallback is made.')
    p.calibration_allocation_method_resolved = resolved
    p.calibration_allocation_method = resolved
    return resolved

def lulc_derived_regressor_path(p, kind, class_label, year, sigma=None):
    """Path of a land-cover-derived regressor for one year, as local_data_regressors_starting_values writes it.

    Args:
        kind (str): 'presence_constraint' or 'presence' (class binaries) or 'gaussian' (class convolution).
        class_label (str): the class label in p.all_class_labels.
        year (int): the land-cover year the product is derived from.
        sigma (int): convolution sigma, for 'gaussian' only.
    """
    base = os.path.join(p.fine_processed_inputs_dir, 'lulc', p.lulc_src_label, p.lulc_simplification_label)
    stem = p.lulc_src_label + '_' + p.lulc_simplification_label + '_' + str(year) + '_' + str(class_label)
    if kind in ('presence_constraint', 'presence'):
        return os.path.join(base, 'binaries', str(year), 'binary_' + stem + '.tif')
    if kind == 'gaussian':
        return os.path.join(base, 'convolutions', str(year), 'convolution_' + stem + '_gaussian_' + str(sigma) + '.tif')
    raise NameError('Unknown land-cover-derived regressor kind ' + repr(kind))

def date_lulc_derived_regressors(p, spatial_regressors_df, year):
    """Re-point the land-cover-derived regressor rows of a coefficient table to their products for one year.

    A row named '<class>_presence_constraint', '<class>_presence' or '<class>_gaussian_<sigma>' must list exactly the path
    local_data_regressors_starting_values writes for p.key_base_year; it is replaced by the same product for year, which
    must exist. Any other row is a static regressor and keeps its listed path. Nothing is redated by string replacement.

    Returns:
        tuple: (copy of the table with dated data_location, list of per-row provenance dicts)

    Raises:
        NameError: if a land-cover-derived row lists a path that is not the builder's, or its product for year is missing.
    """
    df = spatial_regressors_df.copy()
    records = []
    patterns = {}
    for label in p.all_class_labels:
        patterns[str(label) + '_presence_constraint'] = ('presence_constraint', label, None)
        patterns[str(label) + '_presence'] = ('presence', label, None)
        for sigma in p.gaussian_sigmas_to_test:
            patterns[str(label) + '_gaussian_' + str(sigma)] = ('gaussian', label, sigma)
    for i, row in df.iterrows():
        name, listed = str(row['spatial_regressor_name']), str(row['data_location'])
        if name in patterns:
            kind, label, sigma = patterns[name]
            expected = lulc_derived_regressor_path(p, kind, label, p.key_base_year, sigma)
            if os.path.normpath(listed) != os.path.normpath(expected):
                raise NameError('Cannot date regressor ' + name + ': it lists ' + listed + ', not the builder path ' + expected
                                + ' for key_base_year ' + str(p.key_base_year) + '. Projection-matched calibration will not guess its year.')
            dated = lulc_derived_regressor_path(p, kind, label, year, sigma)
            if not hb.path_exists(dated):
                raise NameError('Regressor ' + name + ' has no ' + str(year) + ' product at ' + dated + '. Generate it; nothing is redated.')
            df.at[i, 'data_location'] = dated
            records.append({'spatial_regressor_name': name, 'kind': kind, 'year': int(year), 'listed': listed, 'used': dated})
        else:
            records.append({'spatial_regressor_name': name, 'kind': 'static', 'year': 'static, undated', 'listed': listed, 'used': listed})
    return df, records

def observed_net_requests_ha(start_lulc, end_lulc, hectares_per_fine_cell, valid_mask, class_indices, aspect_ratio):
    """Signed net hectare change per class and coarse cell between two observed maps, from per-pixel areas.

    request[k, R, C] = sum of ha over valid pixels in coarse cell (R, C) with end == class k, minus the same with start ==
    class k. Losses stay negative; nothing is balanced, shrunk or substituted.

    Args:
        start_lulc, end_lulc (ndarray): fine class maps of one block.
        hectares_per_fine_cell (ndarray): area of each fine pixel (ha).
        valid_mask (ndarray): 1 where both maps are observed.
        class_indices (list): classes to report, in output order.
        aspect_ratio (int): fine pixels per coarse cell edge.

    Returns:
        tuple: (requests array [n_classes, n_coarse_rows, n_coarse_cols], start ha array, end ha array), same shape.
    """
    n_r, n_c = start_lulc.shape[0] // aspect_ratio, start_lulc.shape[1] // aspect_ratio
    shape = (len(class_indices), n_r, n_c)
    start_ha, end_ha = np.zeros(shape), np.zeros(shape)
    area = np.where(valid_mask == 1, hectares_per_fine_cell, 0.0).astype(np.float64)
    for i, k in enumerate(class_indices):
        for name, lulc, out in (('start', start_lulc, start_ha), ('end', end_lulc, end_ha)):
            a = np.where(lulc == k, area, 0.0)
            out[i] = a[:n_r * aspect_ratio, :n_c * aspect_ratio].reshape(n_r, aspect_ratio, n_c, aspect_ratio).sum(axis=(1, 3))
    return end_ha - start_ha, start_ha, end_ha

def file_identity(path):
    """Cheap identity of an input file for stale-cache checks: absolute path, size and modification time.

    Rasters can be many GB and the check runs once per tile, so they are not hashed; a regenerated or replaced file
    changes its modification time and is treated as different.
    """
    if path is None or _is_blank(path):
        return None
    path = os.path.abspath(str(path))
    if not os.path.exists(path):
        return {'path': path, 'missing': True}
    stat = os.stat(path)
    return {'path': path, 'size': int(stat.st_size), 'mtime_ns': int(stat.st_mtime_ns)}

def warm_start_md5(p):
    """md5 of p.warm_start_coefficients_path when it is set and exists, else None."""
    path = getattr(p, 'warm_start_coefficients_path', None)
    if path is None or _is_blank(path) or not hb.path_exists(path):
        return None
    return hb.hash_file_path(path, 'md5')

def apply_warm_start_coefficients(p, coefficients_by_name_df):
    """Seed a tile's starting coefficients from p.warm_start_coefficients_path, if set (brazil_net_zero warm start).

    Rows are matched by calibration_block_index ('<tile>_<res>_<res>') and spatial_regressor_name; only class_* columns
    present in both tables are replaced. With the attribute unset or missing the table is returned unchanged.

    Args:
        coefficients_by_name_df (DataFrame): starting coefficients indexed by spatial_regressor_name; changed in place.
    """
    warm_start_path = getattr(p, 'warm_start_coefficients_path', None)
    if warm_start_path and hb.path_exists(warm_start_path):
        tile = os.path.basename(os.path.dirname(p.cur_dir))
        block = tile + '_' + str(int(p.processing_resolution)) + '_' + str(int(p.processing_resolution))
        warm_df = pd.read_csv(warm_start_path)
        warm_df = warm_df[warm_df['calibration_block_index'].astype(str) == block].drop_duplicates('spatial_regressor_name')
        if len(warm_df):
            warm_df = warm_df.set_index('spatial_regressor_name')
            class_columns = [c for c in coefficients_by_name_df.columns if str(c).startswith('class_')]
            for name in coefficients_by_name_df.index:
                if name in warm_df.index:
                    for column in class_columns:
                        if column in warm_df.columns:
                            coefficients_by_name_df.loc[name, column] = warm_df.loc[name, column]
            hb.log('WARM-START: seeded tile ' + tile + ' from global coeffs (block ' + block + ')')
        else:
            hb.log('WARM-START: no global coeffs for block ' + block + '; using default prior')
    return coefficients_by_name_df

def calibration_settings(p):
    """The settings and inputs that decide a calibration tile's coefficients; a stored tile is reused only if they match.

    Returns:
        dict: JSON-serialisable settings.
    """
    method = resolve_calibration_allocation_method(p)
    starting_df = pd.read_csv(p.local_data_regressors_starting_values_path)
    settings = {'calibration_allocation_method': method,
                'allocator': 'seals_allocation_gridded_input' if method == 'projection' else 'seals_allocation_from_change_matrix',
                'training_start_year': int(p.training_start_year), 'training_end_year': int(p.training_end_year),
                'num_generations': int(p.num_generations), 'loss_function_sigma': 7.0,
                'objective': 'total_change / (overall_similarity_score + 1), maximised',
                'starting_coefficients_md5': hb.hash_file_path(p.local_data_regressors_starting_values_path, 'md5'),
                'warm_start_md5': warm_start_md5(p),
                'lulc_start': file_identity(p.lulc_simplified_paths[p.training_start_year]),
                'lulc_end': file_identity(p.lulc_simplified_paths[p.training_end_year])}
    if method == 'projection':
        _, records = date_lulc_derived_regressors(p, starting_df, p.training_start_year)
        settings['allow_contracting'] = int(p.allow_contracting)
        settings['predictor_year'] = int(p.training_start_year)
        settings['additional_protected_class_labels'] = sorted(resolve_additional_protected_class_labels(p))
        settings['presence_constraints'] = 'apply_presence_constraints before the search, as prepare_allocation_coefficients'
        settings['placement_mask'] = 'start != ndv; a cell observed at the start but not at the end is refused'
        settings['request_hectares'] = 'per-pixel aoi_ha_per_cell_fine, signed net per changing class and coarse cell'
        settings['hectares_per_fine_cell'] = file_identity(p.aoi_ha_per_cell_fine_path)
        settings['predictors'] = {r['spatial_regressor_name']: file_identity(r['used']) for r in records}
    else:
        settings['predictor_year'] = 'as listed in the starting coefficient table'
        settings['predictors'] = {str(n): file_identity(l) for n, l in zip(starting_df['spatial_regressor_name'], starting_df['data_location'])}
    return settings

def calibration_provenance_path(final_coefficients_path):
    """The provenance sidecar written beside a tile's trained coefficients."""
    return os.path.splitext(final_coefficients_path)[0] + '_provenance.json'

def check_calibration_cache(p, final_coefficients_path):
    """Decide whether a tile's stored coefficients may be reused under the current settings.

    Returns:
        bool: True if coefficients exist and match; False if there are none.

    Raises:
        NameError: if stored coefficients were made under different settings, or (under 'projection') carry no provenance.
    """
    if not hb.path_exists(final_coefficients_path):
        return False
    current = calibration_settings(p)
    sidecar = calibration_provenance_path(final_coefficients_path)
    if not hb.path_exists(sidecar):
        if current['calibration_allocation_method'] == 'change_matrix':
            return True  # Coefficients written before provenance existed are legacy change-matrix fits.
        raise NameError('Stored coefficients ' + final_coefficients_path + ' have no provenance, so they cannot be reused for '
                        "calibration_allocation_method 'projection'. Use a fresh project root.")
    with open(sidecar) as f:
        stored = json.load(f)['settings']
    differing = sorted(k for k in set(stored) | set(current) if stored.get(k) != current.get(k))
    if differing:
        raise NameError('Stored coefficients ' + final_coefficients_path + ' were made under different calibration settings: '
                        + ', '.join(k + ' stored ' + repr(stored.get(k)) + ' now ' + repr(current.get(k)) for k in differing)
                        + '. Use a fresh project root; stale coefficients are not reused.')
    return True

def write_calibration_provenance(p, final_coefficients_path, extra=None):
    """Write the provenance sidecar beside a tile's trained coefficients: settings plus method-specific records."""
    record = {'settings': calibration_settings(p), 'coefficients_path': final_coefficients_path,
              'starting_coefficients_path': p.local_data_regressors_starting_values_path,
              'lulc_start_path': p.lulc_simplified_paths[p.training_start_year], 'lulc_end_path': p.lulc_simplified_paths[p.training_end_year]}
    record.update(extra or {})
    with open(calibration_provenance_path(final_coefficients_path), 'w') as f:
        json.dump(record, f, indent=1, default=str)


def combined_coefficients_provenance(p, tile_coefficient_paths):
    """What a combined coefficient table is made of: the method, the protected classes it was constrained with, and the
    md5 of every tile table it concatenates."""
    return {'calibration_allocation_method': resolve_calibration_allocation_method(p),
            'additional_protected_class_labels': sorted(resolve_additional_protected_class_labels(p)),
            'tiles': {os.path.abspath(path): hb.hash_file_path(path, 'md5') for path in sorted(tile_coefficient_paths)}}

def check_combined_coefficients_cache(p, combined_path, tile_coefficient_paths):
    """Decide whether a stored combined coefficient table may be reused.

    Returns:
        bool: True if it exists and was built from exactly these tile tables under the same method and protection; False if
        there is none.

    Raises:
        NameError: if it is stale, or (under 'projection') has no provenance.
    """
    if not hb.path_exists(combined_path):
        return False
    current = combined_coefficients_provenance(p, tile_coefficient_paths)
    sidecar = calibration_provenance_path(combined_path)
    if not hb.path_exists(sidecar):
        if current['calibration_allocation_method'] == 'change_matrix':
            return True  # Written before provenance existed: a legacy change-matrix table.
        raise NameError('Combined coefficients ' + combined_path + " have no provenance, so they cannot be reused for 'projection'. Use a fresh project root.")
    with open(sidecar) as f:
        stored = json.load(f)
    differing = sorted(k for k in set(stored) | set(current) if stored.get(k) != current.get(k))
    if differing:
        raise NameError('Combined coefficients ' + combined_path + ' no longer match their tiles or settings (' + ', '.join(differing)
                        + '). Use a fresh project root; a stale combined table is not reused.')
    return True

def write_combined_coefficients_provenance(p, combined_path, tile_coefficient_paths):
    with open(calibration_provenance_path(combined_path), 'w') as f:
        json.dump(combined_coefficients_provenance(p, tile_coefficient_paths), f, indent=1)

def calibration_block_selection(p):
    """What the cached calibration block lists were selected from: method, spatial and block configuration, and (under
    'projection', which prunes on them) the identities of the opening and ending maps and the pixel-area raster."""
    method = resolve_calibration_allocation_method(p)
    selection = {'calibration_allocation_method': method}
    if method != 'projection':
        return selection
    subset = getattr(p, 'subset_of_blocks_to_run', None)
    selection.update({
        'aoi': str(getattr(p, 'aoi', None)),
        'bb': [float(i) for i in p.bb] if getattr(p, 'bb', None) is not None else None,
        'processing_resolution': float(p.processing_resolution),
        'fine_resolution': float(p.fine_resolution),
        'coarse_resolution': float(p.coarse_resolution),
        'subset_of_blocks_to_run': [int(i) for i in subset] if subset is not None else None,
        'training_start_year': int(p.training_start_year),
        'training_end_year': int(p.training_end_year),
        'lulc_start': file_identity(p.lulc_simplified_paths[p.training_start_year]),
        'lulc_end': file_identity(p.lulc_simplified_paths[p.training_end_year]),
        'hectares_per_fine_cell': file_identity(p.aoi_ha_per_cell_fine_path),
    })
    return selection

def check_calibration_block_lists_cache(p, block_lists_dir):
    """Refuse cached calibration block lists that were not selected from the current inputs and settings.

    Under 'change_matrix' only the method is checked, and lists cached before the sidecar existed are accepted. Under
    'projection' the sidecar must exist and match calibration_block_selection(p) in full, because a tile pruned as
    unchanged has no tile provenance that could catch a later change to its inputs.
    """
    method = resolve_calibration_allocation_method(p)
    sidecar = os.path.join(block_lists_dir, 'calibration_blocks_provenance.json')
    if not hb.path_exists(sidecar):
        if method == 'projection':
            raise NameError('Cached calibration block lists in ' + block_lists_dir + " have no provenance; 'projection' prunes by per-pixel "
                            'net change and cannot reuse them. Use a fresh project root.')
        return
    with open(sidecar) as f:
        stored = json.load(f)
    if stored.get('calibration_allocation_method') != method:
        raise NameError('Cached calibration block lists in ' + block_lists_dir + ' were pruned for '
                        + repr(stored.get('calibration_allocation_method')) + ', not ' + repr(method) + '. Use a fresh project root.')
    if method != 'projection':
        return
    current = json.loads(json.dumps(calibration_block_selection(p)))
    differing = sorted(k for k in set(stored) | set(current) if stored.get(k) != current.get(k))
    if differing:
        raise NameError('Cached calibration block lists in ' + block_lists_dir + ' were selected from different inputs or settings ('
                        + ', '.join(differing) + '). Tiles pruned as unchanged would not be re-checked. Use a fresh project root.')

def write_calibration_block_lists_provenance(p, block_lists_dir):
    with open(os.path.join(block_lists_dir, 'calibration_blocks_provenance.json'), 'w') as f:
        json.dump(calibration_block_selection(p), f, indent=1)

def block_has_observed_net_change(p, fine_block, coarse_block):
    """True if any changing class has a nonzero per-pixel net hectare change in any coarse cell of the block, or if any
    cell is observed at the start and missing at the end (so the tile reaches the refusal in calibration_zones_projection).

    Used to prune calibration tiles under 'projection': count-based coarse differences (uniform pixel area) can be zero
    where the per-pixel net change the fit requests is not.
    """
    start = hb.load_geotiff_chunk_by_cr_size(p.lulc_simplified_paths[p.training_start_year], fine_block).astype(np.int64)
    end = hb.load_geotiff_chunk_by_cr_size(p.lulc_simplified_paths[p.training_end_year], fine_block).astype(np.int64)
    ha = hb.load_geotiff_chunk_by_cr_size(p.aoi_ha_per_cell_fine_path, fine_block).astype(np.float64)
    start_observed = start != hb.get_ndv_from_path(p.lulc_simplified_paths[p.training_start_year])
    ndv_end = hb.get_ndv_from_path(p.lulc_simplified_paths[p.training_end_year])
    valid = np.where(start_observed & (end != ndv_end), 1, 0)
    aspect_ratio = int(fine_block[2]) // int(coarse_block[2])
    if np.any(start_observed & (end == ndv_end)):
        return True  # calibration_zones_projection refuses end-only missing observations; prune would hide them
    requests, _, _ = observed_net_requests_ha(start, end, ha, valid, list(p.changing_class_indices), aspect_ratio)
    return bool(np.any(requests != 0))
