import glob
import numpy as np
import os
import scipy.interpolate
from spectral.io import envi
from numpy.random import rand, randint
import pdb
import itertools

def convert_lib_text_files_to_list_grouped(wl_um, folder, \
        v_min = 0.410, v_max = 2.49533569, \
        t_min = 7.51988983, t_max = 12.00769996,
        allow_extrapolation = False):
    '''
    This function reads the ECOSTRESS library located in folder. It assumes that this
    data will be interpolated to both a set of VSWIR bands and TIR bands, as defined in
    the wl_um input.

    Parameters
    ----------
    wl_um : nd_array, floats, 1D
        Wavelengths in microns at which to interpolate the ECOSTRESS spectral library. The
        two band ranges should just be concatenated
    folder : string
        Full path to the ECOSTRESS spectral library
    v_min, v_max, t_min, t_max : float
        These represent acceptance criteria for each library entry. Each entry must fall
        between these values to be accepted. They are the min and max wavelength range in
        microns for the VSWIR (v) and TIR (t) bands. For library filenames having "all" in
        the name, the entry must be > v_min and < t_max. For those with "vswir" in the
        name, the entry must be between v_min and v_max. For those with "tir", the entry
        must be between t_min and t_max.
    allow_extrapolations : boolean
        Set to True to allow extrapolation during in the interpolation function call. Note that
        the library entry must still fall between the appropriate min/max (see above) to
        qualify. This is to ensure that the user is not caught by surprise regarding which
        library entries are included.

    Returns
    -------
    group_reflectivity : dict
        A dict of all the library entries that matched the criteria for use, interpolated
        to wl_um. The values are reflectivity. Each item corresponds to the first component
        of the library filenames, like "rock" or "mineral" for example. Each one is a 2D
        ndarray of floats that is n_spectra by len(wl_um). There is one extra item called
        "all" that is a concatenation of all the others.
    '''

    print("Using v_min, v_max of {:f}, {:f}".format(v_min, v_max))
    print("Using t_min, t_max of {:f}, {:f}".format(t_min, t_max))

    full_file_paths = glob.glob(os.path.join(folder, '*spectrum.txt'))

    # Ex: vegetation.tree.calocedrus.decurrens.tir.vh151.ucsb.nicolet.spectrum.txt
    filenames = [s.rstrip('/').split('/')[-1] for s in full_file_paths]

    specific_types = ['.'.join(s.split('.')[:4]) for s in filenames]
    measurement_ids = [s.split('.')[5] for s in filenames]

    tags = [s_type + '#' + m_id for s_type, m_id in zip(specific_types, measurement_ids)]

    # Ex: vegetation.tree.calocedrus.decurrens#vh151
    unique_tags = list(set(tags))

    temp = [s.split('.')[0] for s in unique_tags]

    # Ex: mineral
    group_names = list(set(temp))

    group_dict = {}
    group_filenames_dict = {}
    for group_name in group_names:
        alls_that_match = []
        tir_of_pair = []
        vswir_of_pair = []
        triples_that_match = []
        quads_that_match = []
        bad_unique_tags = []
        single_only_tir = []
        single_only_vswir = []

        # Loop over each library entry in the group, all "mineral" for example
        group_unique_tags = [s for s in unique_tags if s.startswith(group_name)]
        for unique_tag in group_unique_tags:

            # Find all files that match the specific type and the measurement_id
            specific_type, measurement_id = unique_tag.split('#')
            matches_specific_type = [s for s in filenames if s.startswith(specific_type)]
            offset = len(specific_type)
            matches_stype_and_meas_id = [s for s in matches_specific_type if s[offset:].find(measurement_id + '.') > -1]

            # Could be "all", "tir", or "vswir" type
            if len(matches_stype_and_meas_id) == 1:
                if 'all' in matches_stype_and_meas_id[0]:
                    alls_that_match.append(matches_stype_and_meas_id[0])
                elif 'tir' in matches_stype_and_meas_id[0]:
                    single_only_tir.append(matches_stype_and_meas_id)
                elif 'vswir' in matches_stype_and_meas_id[0]:
                    single_only_vswir.append(matches_stype_and_meas_id)
                else:
                    bad_unique_tags.append(unique_tag)

            # Could be all + [tir, vswir], or tir and vswir
            elif len(matches_stype_and_meas_id) == 2:
                if 'all' in matches_stype_and_meas_id[0]:
                    alls_that_match.append(matches_stype_and_meas_id[0])
                elif 'all' in matches_stype_and_meas_id[1]:
                    alls_that_match.append(matches_stype_and_meas_id[1])
                else:
                    if 'tir' in matches_stype_and_meas_id[0] and \
                       'vswir' in matches_stype_and_meas_id[1]:
                        tir_of_pair.append(matches_stype_and_meas_id[0])
                        vswir_of_pair.append(matches_stype_and_meas_id[1])
                    elif 'tir' in matches_stype_and_meas_id[1] and \
                         'vswir' in matches_stype_and_meas_id[0]:
                        tir_of_pair.append(matches_stype_and_meas_id[1])
                        vswir_of_pair.append(matches_stype_and_meas_id[0])

            # We ignore these for now
            elif len(matches_stype_and_meas_id) == 3:
                triples_that_match.append(matches_stype_and_meas_id)
            elif len(matches_stype_and_meas_id) > 3:
                quads_that_match.append(matches_stype_and_meas_id)
            else:
                bad_unique_tags.append(unique_tag)

        all_interpolated, all_interpolated_filenames = \
            read_and_proc_all_type_files(wl_um, alls_that_match, folder + '/',
                                         v_min, v_max, t_min, t_max)
        vswir_tir_interpolated, vswir_tir_interpolated_filenames = \
            read_and_proc_pair_type_files(wl_um, vswir_of_pair, tir_of_pair, folder + '/',
                                          v_min, v_max, t_min, t_max)
        combo = all_interpolated + vswir_tir_interpolated
        combo_filenames = all_interpolated_filenames + vswir_tir_interpolated_filenames

        # Don't add to the groups if there are no elements
        if len(combo) > 0:
            group_dict[group_name] = combo
            group_filenames_dict[group_name] = combo_filenames

    group_reflectivity = {}
    for key, val in group_dict.items():
        print("{:s} has {:d}".format(key, len(val)))
        group_reflectivity[key] = np.array(group_dict[key]) * 0.01

    keys = list(group_reflectivity.keys())
    keys.sort()
    group_reflectivity['all'] = np.vstack([np.array(group_reflectivity[key]) for key in keys])
    group_filenames_dict['all'] = list(itertools.chain.from_iterable([group_filenames_dict[key] for key in keys]))

    return group_reflectivity, group_filenames_dict


def read_and_proc_pair_type_files(wl_um, vswir_of_pair, tir_of_pair, path,
                                  v_min, v_max, t_min, t_max):
    '''
    Read and interpolate all files that are pairs of vswir and tir.

    Parameters
    ----------
    wl_um : nd_array, floats, 1D
        Wavelengths in microns at which to interpolate the ECOSTRESS spectral library. The
        two band ranges should just be concatenated
    vswir_of_pair, tir_of_pair : list of strings
        The file names corresponding to matching pairs of vswir and tir library entries
    path : string
        Full path to ECOSTRESS library
    v_min, v_max, t_min, t_max : float
        These represent acceptance criteria for each library entry. Each entry must fall
        between these values to be accepted. They are the min and max wavelength range in
        microns for the VSWIR (v) and TIR (t) bands. For library filenames having "all" in
        the name, the entry must be > v_min and < t_max. For those with "vswir" in the
        name, the entry must be between v_min and v_max. For those with "tir", the entry
        must be between t_min and t_max.

    Returns
    -------
    interp_results : list of ndarrays
        A list of interpolated library entries, one for each filename pair in the input
        file lists.
    good_filenames : list of strings
        Filenames matching the order of interp_results
    '''

    #v_mins, v_maxs, t_mins, t_maxs = [], [], [], [] # For debugging

    good_filenames, bad_couldnt_read, bad_out_of_range  = [], [], []
    interp_results = []
    for filenames in zip(vswir_of_pair, tir_of_pair):
        v_filename, t_filename = filenames

        v_x, v_y = read_file(path + v_filename)
        t_x, t_y = read_file(path + t_filename)
        if v_x is None or t_x is None:
            bad_couldnt_read.append((v_filename, t_filename))
            continue

        # For debugging
        #v_mins.append(v_x[0])
        #v_maxs.append(v_x[-1])
        #t_mins.append(t_x[0])
        #t_maxs.append(t_x[-1])

        # Check if we can interpolate without extrapolation
        if v_x[0] <= v_min and v_x[-1] >= v_max and t_x[0] <= t_min and t_x[-1] >= t_max:
            f = scipy.interpolate.interp1d(np.hstack((v_x, t_x)), np.hstack((v_y, t_y)), assume_sorted = True, \
                                           bounds_error = False, fill_value = 'extrapolate')
            interp_results.append(f(wl_um))
            good_filenames.append(filenames)

            #if f(wl_um)[400]*0.01 > 0.4:
            #    print(filenames)
        else:
            bad_out_of_range.append(filenames)

    #print("Could not read {:d} of {:d}".format(len(bad_couldnt_read), len(vswir_of_pair)))
    #print("Out of range {:d} of {:d}".format(len(bad_out_of_range), len(tir_of_pair)))
    #print("v_mins: ", set(v_mins))
    #print("v_maxs: ", set(v_maxs))
    #print("t_mins: ", set(t_mins))
    #print("t_maxs: ", set(t_maxs))

    return interp_results, good_filenames

def read_and_proc_all_type_files(wl_um, alls_that_match, path,
                                 v_min, v_max, t_min, t_max):
    '''
    Read and interpolate all files that are called "all", those having the full spectral range.

    Parameters
    ----------
    wl_um : nd_array, floats, 1D
        Wavelengths in microns at which to interpolate the ECOSTRESS spectral library. The
        two band ranges should just be concatenated
    alls_that_match : list of strings
        The file names corresponding to the "all" type files
    path : string
        Full path to ECOSTRESS library
    v_min, v_max, t_min, t_max : float
        These represent acceptance criteria for each library entry. Each entry must fall
        between these values to be accepted. They are the min and max wavelength range in
        microns for the VSWIR (v) and TIR (t) bands. For library filenames having "all" in
        the name, the entry must be > v_min and < t_max. For those with "vswir" in the
        name, the entry must be between v_min and v_max. For those with "tir", the entry
        must be between t_min and t_max.

    Returns
    -------
    interp_results : list of ndarrays
        A list of interpolated library entries, one for each filename pair in the input
        file lists.
    good_filenames : list of strings
        Filenames matching the order of interp_results
    '''

    #v_mins, t_maxs = [], [] # For debugging

    good_filenames, bad_couldnt_read, bad_out_of_range  = [], [], []
    interp_results = []
    for filename in alls_that_match:
        x, y = read_file(path + filename)
        if x is None:
            bad_couldnt_read.append(filename)
            continue

        # For debugging
        #v_mins.append(x[0])
        #t_maxs.append(x[-1])

        # Check if we can interpolate without extrapolation
        if x[0] <= v_min and x[-1] >= t_max:
            f = scipy.interpolate.interp1d(x, y, assume_sorted = True, bounds_error = False, fill_value = "extrapolate")
            interp_results.append(f(wl_um))
            good_filenames.append(filename)
            #if f(wl_um)[400]*0.01 > 0.4:
            #    print(filename)
        else:
            bad_out_of_range.append(filename)

    #print("Could not read {:d} of {:d}".format(len(bad_couldnt_read), len(alls_that_match)))
    #print("Out of range {:d} of {:d}".format(len(bad_out_of_range), len(alls_that_match)))
    #print("v_mins: ", set(v_mins))
    #print("t_maxs: ", set(t_maxs))
    return interp_results, good_filenames

def convert_strings_to_values_and_sort(lines):
    '''
    Takes a list of lines from the ECOSTRESS library, converts the strings to numbers, and
    sorts the results into increasing wavelength order
    '''
    x = []
    y = []
    for pair in lines:
        xs, ys = pair.strip().split('\t')
        xtemp, ytemp = float(xs.strip()), float(ys.strip())
        x.append(xtemp)
        y.append(ytemp)

    x, y = np.array(x), np.array(y)
    xind = np.argsort(x)
    x, y = x[xind], y[xind]

    return x, y

def read_file(filename):
    '''
    Read the ECOSTRESS file, check units, and skip the header info.
    '''
    with open(filename, 'r') as f:
        try:
            lines = f.readlines()
        except:
            return None, None

        n_lines = len(lines)
        temp = [line for line in lines if line.startswith('Number of X')][0]
        x_unit = [line for line in lines if line.startswith('X Units')][0]
        y_unit = [line for line in lines if line.startswith('Y Units')][0]

        if 'microm' in x_unit:
            if 'Reflect' in y_unit:
                n_values = int(temp.split(':')[-1])
                line_list = lines[n_lines - n_values + 1:]
                x, y = convert_strings_to_values_and_sort(line_list)
                return x, y

            else:
                print("{:s} is not reflectance {:s}".format(filename, y_unit))
        else:
            print("{:s} is not micrometers {:s}".format(filename, y_unit))

    return None, None

def make_mixtures(wl_nm, D, n_mix = 1000,
        envi_output_filename = None # Include the .hdr
        ):
    x = D['all']

    # Make a thousand linear mixtures
    npv    = D['nonphotosyntheticvegetation']
    pv     = D['vegetation']
    soil   = D['soil']

    fracs = np.zeros((3,n_mix))
    for i in range(n_mix):
        soil_frac = rand()
        soil_spec = soil[randint(soil.shape[0]),:]
        pv_frac = (1.0-soil_frac) * rand()
        pv_spec = pv[randint(pv.shape[0]),:]
        npv_frac = (1.0-pv_frac-soil_frac)
        npv_spec = npv[randint(npv.shape[0]),:]

        temp = rand(3)
        soil_frac, pv_frac, npv_frac = temp / np.sum(temp)
        total = pv_frac * pv_spec + \
                npv_frac * npv_spec + \
                soil_frac * soil_spec
        x = np.concatenate((x, total[np.newaxis,:]), axis=0)
        fracs[0,i] = pv_frac
        fracs[1,i] = npv_frac
        fracs[2,i] = soil_frac

    xnew = x.reshape((x.shape[0],1, x.shape[1]))
    meta = {'wavelength':[w for w in wl_nm], 'units':'nanometers'}

    if envi_output_filename is not None:
        envi.save_image(envi_output_filename, xnew, dtype=np.float32, force=True,
                ext=None,interleave='bil', metadata=meta)
    return np.squeeze(xnew)

def main():
    '''
    Example usage
    '''
    eco_path = '/export/proj1/data/jfahlen/ECOSTRESS_spec_lib/ecospeclib-all/'
    output_filename = '/home/jfahlen/test_isofit_data/ecostress_plus_mixtures_ALL_BANDS.hdr'

    # If in units of nm
    #wl_file = '/export/proj1/data/jfahlen/isofit_runs/vegetation/data/avirisc_hytes_wavelengths_FWHM.txt'
    #temp = np.loadtxt(wl_file)
    #wl_nm = temp[:,1]
    #wl_um = temp[:,1] / 1000.

    # If in units of um
    wl_file = '/export/proj1/data/jfahlen/isofit_runs/tahoe_5_29/data/avirisc_hytes_wavelengths_FWHM_um.txt'
    temp = np.loadtxt(wl_file)
    wl_um = temp[:,1]
    wl_nm = temp[:,1] * 1000.

    group_reflectivity, group_filenames_dict = \
        convert_lib_text_files_to_list_grouped(wl_um, eco_path, allow_extrapolation=True)

    ecostress_plus_mixtures = make_mixtures(wl_nm, group_reflectivity, envi_output_filename=output_filename)

if __name__ == "__main__":
  main()
