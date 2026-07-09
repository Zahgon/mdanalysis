
import multiprocessing

import numpy as np
import numpy.testing
import scipy
import scipy.spatial.distance

import MDAnalysis


def determine_container_limits(
    topology_file_path, trajectory_file_path, buffer_value
):
    pass


def produce_grid(tuple_of_limits, grid_spacing):
    pass


def split_grid(grid, num_cores):
    pass


def per_core_work(
    start_frame_coord_array,
    end_frame_coord_array,
    dictionary_cube_data_this_core,
    MDA_selection,
    start_frame,
    end_frame,
):
    pass


def produce_coordinate_arrays_single_process(
    topology_file_path,
    trajectory_file_path,
    MDA_selection,
    start_frame,
    end_frame,
):
    pass


def generate_streamlines_3d(
    topology_file_path,
    trajectory_file_path,
    grid_spacing,
    MDA_selection,
    start_frame,
    end_frame,
    xmin,
    xmax,
    ymin,
    ymax,
    zmin,
    zmax,
    maximum_delta_magnitude=2.0,
    num_cores="maximum",
):
    pass
