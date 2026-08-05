# cython: language_level=3, c_string_type=str, c_string_encoding=ascii, boundscheck=False, wraparound=False, profile=False, nonecheck=False, cdivision=True, initializedcheck=False, binding=False
from bisect import bisect_right
import numpy as np
from libc.math cimport floor, sqrt, sqrtf
from libcpp cimport bool

cdef extern from "streamline_utils.hpp":
    int smooth_c(
        float* ptr_npaFiberI, int nP, float* ptr_npaFiberO, float ratio, float segment_len
    ) nogil

cdef extern from "streamline_utils.hpp":
    int rdp_red_c(
        float* ptr_npaFiberI, int nP, float* ptr_npaFiberO, float epsilon, int n_pts_red
    ) nogil

cdef extern from "streamline_utils.hpp":
    int create_replicas_point(
        float* ptr_pts_in, double* ptr_pts_out, double* ptr_blur_rho, double* ptr_blur_angle, int n_replicas, float fiberShiftX, float fiberShiftY, float fiberShiftZ
    ) nogil

cdef extern from "streamline_utils.hpp":
    void create_replicas_streamline(
        float* fiber, unsigned int pts, float* fiber_out, float* pts_replica, int nReplicas, double* ptrBlurRho, double* ptrBlurAngle, double* ptrBlurWeights, bool doApplyBlur
    ) nogil


cdef void apply_xform_to_point(float[:] in_P, double[:,::1] M, float[:] out_P) noexcept nogil:
    """Apply a trasformation to a point.

    Parameters
    ----------
    in_P : 3x1 float array
        The point to be trasformed.
    M : 4x4 double array
        Trasformation matrix.
    out_P : 3x1 float array
        The point after trasformation.
    """
    out_P[0] = <float>(in_P[0]*M[0,0] + in_P[1]*M[0,1] + in_P[2]*M[0,2] + M[0,3])
    out_P[1] = <float>(in_P[0]*M[1,0] + in_P[1]*M[1,1] + in_P[2]*M[1,2] + M[1,3])
    out_P[2] = <float>(in_P[0]*M[2,0] + in_P[1]*M[2,1] + in_P[2]*M[2,2] + M[2,3])


cpdef length( float [:,:] streamline, int n=0 ):
    """Compute the length of a streamline.

    Parameters
    ----------
    streamline : Nx3 numpy array
        The streamline data
    n : int
        Writes first n points of the streamline. If n<=0 (default), writes all points

    Returns
    -------
    length : double
        Length of the streamline in mm
    """
    if n<0:
        n = streamline.shape[0]
    cdef float* ptr     = &streamline[0,0]
    cdef float* ptr_end = ptr+n*3-3
    cdef double length = 0.0
    while ptr<ptr_end:
        length += sqrt( (ptr[3]-ptr[0])**2 + (ptr[4]-ptr[1])**2 + (ptr[5]-ptr[2])**2 )
        ptr += 3
    return length


cpdef smooth( streamline, n_pts, control_point_ratio, segment_len ):
    """Wrapper for streamline smoothing.

    Parameters
    ----------
    streamline : Nx3 numpy array
        The streamline data
    n_pts : int
        Number of points in the streamline
    control_point_ratio : float
        Ratio of control points w.r.t. the number of points of the input streamline
    segment_len : float
        Min length of the segments in mm

    Returns
    -------
    streamline_out : Nx3 numpy array
        The smoothed streamline data
    n : int
        Number of points in the smoothed streamline
    """

    cdef float [:,:] streamline_in = streamline
    cdef float [:,:] streamline_out = np.ascontiguousarray( np.zeros( (3*1000,1) ).astype(np.float32) )

    n = smooth_c( &streamline_in[0,0], n_pts, &streamline_out[0,0], control_point_ratio, segment_len )
    if n != 0 :
        streamline = np.reshape( streamline_out[:3*n].copy(), (n,3) )
    return streamline, n


cpdef rdp_reduction( streamline, n_pts, epsilon, n_pts_red=0 ):
    """Wrapper for streamline point reduction.

    Parameters
    ----------
    streamline : Nx3 numpy array
        The streamline data
    n_pts : int
        Number of points in the streamline
    epsilon : float
        Distance threshold used by Ramer-Douglas-Peucker algorithm to choose the control points
    n_pts_red : int
        Number of points in the reduced streamline. If n_pts_red=0 (default), the number of points depends on the result of the RDP algorithm using epsilon.

    Returns
    -------
    streamline : Nx3 numpy array
        The smoothed streamline data
    n : int
        Number of points in the smoothed streamline
    """

    cdef float [:,:] streamline_in = streamline
    cdef float [:,:] streamline_out = np.ascontiguousarray( np.zeros( (3*1000,1) ).astype(np.float32) )
    cdef int nPtsred = n_pts_red

    n = rdp_red_c( &streamline_in[0,0], n_pts, &streamline_out[0,0], epsilon, nPtsred)
    if n != 0 :
        streamline = np.reshape( streamline_out[:3*n].copy(), (n,3) )

    return streamline, n


cpdef apply_smoothing(fib_ptr, n_pts_in, alpha = 0.5, epsilon = 0.3, n_pts_red = 0, n_pts_eval = None, seg_len_eval = 0.5, do_resample = False, segment_len = 0, n_pts_final = 0):
    """Perform smoothing on one streamline.

    Parameters
    ----------
    fib_ptr : Nx3 numpy array
        The streamline data
    n_pts_in : int
        Number of points in the streamline
    alpha : float
        Parameter defining the spline type: 0.5 = 'centripetal', 0.0 = 'uniform' or 1.0 = 'chordal' (default : 0.5).
    epsilon : float
        Distance threshold used by Ramer-Douglas-Peucker algorithm to choose the control points of the spline (default : 0.3)
    n_pts_red : int
        Number of points in the reduced streamline. If n_pts_red=0 (default), the number of points depends on the result of the Ramer-Douglas-Peucker algorithm using epsilon.
    n_pts_eval : int
        Number of points used for evaluating the spline
    seg_len_eval : float
        Segment length used for compute the number of points used for evaluating the spline as length(reduced_streamline)/seg_len_eval
    do_resample : bool
        Resample the streamline to have a equidistant points
    segment_len : float
        Min length of the segments in mm
    n_pts_final : int
        Number of points in the final smoothed streamline

    Returns
    -------
    resampled_fib : Nx3 numpy array
        The smoothed streamline data
    n_pts_out : int
        Number of points in the smoothed streamline
    """

    cdef int nPtsred = n_pts_red

    # reduce number of points
    fib_red_ptr, n_red = rdp_reduction(fib_ptr, n_pts_in, epsilon, nPtsred)

    cdef float [:,::1] smoothed_fib
    cdef resampled_fib = np.zeros((3000,3), dtype=np.float32)
    cdef int n_pts_tot = 0
    cdef int n_pts_out
    cdef float fib_len
    cdef float[:] lengths = np.zeros(3000, dtype=np.float32)
    cdef float[:, ::1] matrix = np.array([ [2, -2, 1, 1],
                                        [-3, 3, -2, -1],
                                        [0, 0, 1, 0],
                                        [1, 0, 0, 0]]).astype(np.float32)
    # check number of points
    if n_red==2: # no need to smooth
        smoothed_fib = fib_red_ptr
        n_pts_tot = n_red
    else:
        vertices = fib_red_ptr.astype(np.float32)
        # compute number of points for evaluation
        if n_pts_eval is None:
            len_red = length( vertices, n_red )
            n_pts_eval = int(len_red / seg_len_eval)
        # compute and evaluate the spline
        smoothed_fib = CatmullRom_smooth(vertices, matrix, alpha, n_pts_eval)
        n_pts_tot = n_pts_eval

    if do_resample:
        # compute streamline length
        fib_len = length( smoothed_fib, n_pts_tot )
        # compute number of final points
        if segment_len!=0:
            n_pts_out = int(fib_len / segment_len)
        if n_pts_final!=0:
            n_pts_out = n_pts_final
        if n_pts_out < 2:
            n_pts_out = 2
        # resample smoothed streamline
        set_number_of_points( smoothed_fib, smoothed_fib.shape[0], resampled_fib, n_pts_out, lengths )
        resampled_fib[0][0] = fib_ptr[0][0]
        resampled_fib[0][1] = fib_ptr[0][1]
        resampled_fib[0][2] = fib_ptr[0][2]
        resampled_fib[n_pts_out-1][0] = fib_ptr[n_pts_in-1][0]
        resampled_fib[n_pts_out-1][1] = fib_ptr[n_pts_in-1][1]
        resampled_fib[n_pts_out-1][2] = fib_ptr[n_pts_in-1][2]
        return resampled_fib, n_pts_out

    else:
        smoothed_fib[0][0] = fib_ptr[0][0]
        smoothed_fib[0][1] = fib_ptr[0][1]
        smoothed_fib[0][2] = fib_ptr[0][2]
        smoothed_fib[n_pts_tot-1][0] = fib_ptr[n_pts_in-1][0]
        smoothed_fib[n_pts_tot-1][1] = fib_ptr[n_pts_in-1][1]
        smoothed_fib[n_pts_tot-1][2] = fib_ptr[n_pts_in-1][2]
        return smoothed_fib, n_pts_tot


cpdef float [:,::1] create_replicas( float [:,::1] in_pts, double [:] blurRho, double [:] blurAngle, int nReplicas, float fiber_shiftX, float fiber_shiftY, float fiber_shiftZ):
    """ Generate the replicas of an ending point given the grid coordinates.

    Parameters
    -----------------

    TODO

    """

    cdef double [:,:] pts_out = np.ascontiguousarray( np.zeros( (3*nReplicas,1) ).astype(np.float64) )
    n = create_replicas_point( &in_pts[0,0], &pts_out[0,0], &blurRho[0], &blurAngle[0], nReplicas, fiber_shiftX, fiber_shiftY, fiber_shiftZ )
    if n != 0 :
        out_pts_m = np.reshape( pts_out[:3*n].copy(), (n,3) ).astype(np.float32)

    return out_pts_m

cpdef create_streamline_replicas( float [:,::1] in_str, int n_pts_str, int nReplicas, double [:] blurRho, double [:] blurAngle, double [:] blurWeights, bool blurApply):
    """ Generate the replicas of an entire streamline given the grid coordinates.

    Parameters
    ----------

    in_str : n_pts_strX3 numpy array
        Input streamline data

    n_pts_str : int
        Number of points in the streamline

    nReplicas : int
        Number of replicas to generate

    blurRho : nReplicas numpy array
        Distance values for the replicas

    blurAngle : nReplicas numpy array
        Angle values for the replicas

    blurWeights : nReplicas numpy array
        Weights for the replicas

    blurApply : bool
        Apply the blur or not


    Returns
    -------
    str_replicas_reshape : nReplicasXn_pts_strX3 numpy array
        Replicas of the streamline data

    n_pt_replicas : nReplicas numpy array
        Number of points in each replica

    """

    cdef float [::1] str_replicas = np.ascontiguousarray(np.zeros( (nReplicas*n_pts_str*3), dtype=np.float32 ))
    cdef float [::1] n_pt_replicas = np.ascontiguousarray(np.zeros( (nReplicas), dtype=np.float32 ))

    create_replicas_streamline( &in_str[0,0], n_pts_str, &str_replicas[0], &n_pt_replicas[0], nReplicas, &blurRho[0], &blurAngle[0], &blurWeights[0], blurApply)
    str_replicas_reshape = np.reshape( str_replicas[:nReplicas*n_pts_str*3].copy(), (nReplicas, n_pts_str, 3) ).astype(np.float32)

    return str_replicas_reshape, n_pt_replicas


# cpdef sampling(float [:,::1] streamline_view, float [:,:,::1] img_view, int npoints, float [:,:,::1] mask_view, option=None):
#     """Compute the length of a streamline.

#     Parameters
#     ----------
#     streamline : Nx3 numpy array
#         The streamline data, coordinates
#     img : numpy array
#         data of the image
#     npoints : int
#         points of the streamline
#     Returns
#     -------
#     value : numpy array of dim (npoint,)
#         values that correspond to coordinates of streamline in the image space

#     """

#     value = np.empty([npoints,], dtype= float)
#     opt_value = 0
#     cdef size_t ii

#     for ii in range(npoints):
#         vox_coords = np.array([int(streamline_view[ii,0]), int(streamline_view[ii,1]), int(streamline_view[ii,2])])
#         if mask_view[<int>vox_coords[0], <int>vox_coords[1], <int>vox_coords[2]] == 0:
#             value[ii] = np.nan
#         else:
#             value[ii] = img_view[<int>streamline_view[ii,0],<int>streamline_view[ii,1],<int>streamline_view[ii,2]] #cast int values


#     if option == "mean":
#         opt_value = np.nanmean(value)
#         return opt_value
#     elif option == "median":
#         opt_value = np.nanmedian(value)
#         return opt_value
#     elif option == "min":
#         opt_value = value.min()
#         return opt_value
#     elif option == "max":
#         opt_value = value.max()
#         return opt_value
#     else: #none case
#         return value

cpdef void set_number_of_points(float[:,::1] in_streamline, int in_n_pts, float[:,::1] out_streamline, int out_n_pts, float[:] lengths) noexcept nogil:
    cdef:
        size_t i, j
        double target_len, ratio, segment_len, total_length, step_size

    if out_n_pts < 2:
        out_n_pts = 2

    # Handle endpoints explicitly to eliminate precision errors
    out_streamline[0, 0] = in_streamline[0, 0]
    out_streamline[0, 1] = in_streamline[0, 1]
    out_streamline[0, 2] = in_streamline[0, 2]
    out_streamline[out_n_pts-1, 0] = in_streamline[in_n_pts-1, 0]
    out_streamline[out_n_pts-1, 1] = in_streamline[in_n_pts-1, 1]
    out_streamline[out_n_pts-1, 2] = in_streamline[in_n_pts-1, 2]

    # Pre-calculate step-related multiplier to avoid division inside the loop
    cumulative_lengths(in_streamline, in_n_pts, lengths)
    total_length = lengths[in_n_pts-1]
    step_size = total_length / <double>(out_n_pts-1)

    # Loop over the destination points (excluding first and last to prevent precision drift issues)
    for j in range(1, out_n_pts-1):
        target_len = <double>j * step_size

        # Advance the input index until we find the segment containing target_len
        while i < in_n_pts and lengths[i] < target_len:
            i += 1
        segment_len = lengths[i] - lengths[i-1]

        # Avoid division by zero if two sequential input points are identical
        if segment_len > 0.0:
            ratio = (target_len - lengths[i-1]) / segment_len
        else:
            ratio = 0.0

        out_streamline[j, 0] = in_streamline[i-1, 0] + ratio * (in_streamline[i, 0] - in_streamline[i-1, 0])
        out_streamline[j, 1] = in_streamline[i-1, 1] + ratio * (in_streamline[i, 1] - in_streamline[i-1, 1])
        out_streamline[j, 2] = in_streamline[i-1, 2] + ratio * (in_streamline[i, 2] - in_streamline[i-1, 2])


cpdef void set_number_of_points_f64(float[:,::1] in_streamline, int in_n_pts, double[:,::1] out_streamline, int out_n_pts, float[:] lengths) noexcept nogil:
    cdef:
        size_t i, j
        double target_len, ratio, segment_len, total_length, step_size

    if out_n_pts < 2:
        out_n_pts = 2

    # Handle endpoints explicitly to eliminate precision errors
    out_streamline[0, 0] = in_streamline[0, 0]
    out_streamline[0, 1] = in_streamline[0, 1]
    out_streamline[0, 2] = in_streamline[0, 2]
    out_streamline[out_n_pts-1, 0] = in_streamline[in_n_pts-1, 0]
    out_streamline[out_n_pts-1, 1] = in_streamline[in_n_pts-1, 1]
    out_streamline[out_n_pts-1, 2] = in_streamline[in_n_pts-1, 2]

    # Pre-calculate step-related multiplier to avoid division inside the loop
    cumulative_lengths(in_streamline, in_n_pts, lengths)
    total_length = lengths[in_n_pts-1]
    step_size = total_length / <double>(out_n_pts-1)

    # Loop over the destination points (excluding first and last to prevent precision drift issues)
    for j in range(1, out_n_pts-1):
        target_len = <double>j * step_size

        # Advance the input index until we find the segment containing target_len
        while i < in_n_pts and lengths[i] < target_len:
            i += 1
        segment_len = lengths[i] - lengths[i-1]

        # Avoid division by zero if two sequential input points are identical
        if segment_len > 0.0:
            ratio = (target_len - lengths[i-1]) / segment_len
        else:
            ratio = 0.0

        out_streamline[j, 0] = in_streamline[i-1, 0] + ratio * (in_streamline[i, 0] - in_streamline[i-1, 0])
        out_streamline[j, 1] = in_streamline[i-1, 1] + ratio * (in_streamline[i, 1] - in_streamline[i-1, 1])
        out_streamline[j, 2] = in_streamline[i-1, 2] + ratio * (in_streamline[i, 2] - in_streamline[i-1, 2])


cdef void cumulative_lengths( float[:,::1] in_streamline, int n_pts, float[:] out_lengths ) noexcept nogil:
    """Compute the cumulative lenght of the segments along a streamline.

    Parameters
    ----------
    in_streamline : 2D float array
        The input streamline.
    out_lenghts : 1D float array
        The compute lenghts.
    """
    cdef size_t i = 0
    out_lengths[0] = 0.0
    for i in xrange(1,n_pts):
        out_lengths[i] = out_lengths[i-1] + sqrtf(
            (in_streamline[i,0]-in_streamline[i-1,0])*(in_streamline[i,0]-in_streamline[i-1,0]) +
            (in_streamline[i,1]-in_streamline[i-1,1])*(in_streamline[i,1]-in_streamline[i-1,1]) +
            (in_streamline[i,2]-in_streamline[i-1,2])*(in_streamline[i,2]-in_streamline[i-1,2])
        )


cdef float[:] compute_tangent(float[:,:] points, float[:] grid):
    cdef float[:] x0 = points[0]
    cdef float[:] x1 = points[1]
    cdef float[:] x2 = points[2]
    cdef float t0 = grid[0]
    cdef float t1 = grid[1]
    cdef float t2 = grid[2]
    cdef float delta0 = t2 -t1
    cdef float delta1 = t1 - t0
    cdef float[:] v0 = np.empty((3,), dtype=np.float32)
    cdef float[:] v1 = np.empty((3,), dtype=np.float32)
    cdef float[:] tangent = np.empty((3,), dtype=np.float32)
    cdef size_t i = 0

    for i in range(3):
        v0[i] = (x2[i] - x1[i]) / delta0
        v1[i] = (x1[i] - x0[i]) / delta1
    for i in range(3):
        tangent[i] = (delta0 * v1[i] + delta1 * v0[i]) / (delta0 + delta1)

    return tangent


cdef float[:, ::1] CatmullRom_smooth(float[:, ::1] vertices, float[:, ::1] matrix, float alpha=0.5, int num_pts=10):
    """
    Cython implementation of the Catmull-Rom spline algorithm from https://github.com/AudioSceneDescriptionFormat/splines
    """
    cdef size_t i = 0
    cdef size_t j = 0
    cdef size_t k = 0
    cdef int idx_temp = 0
    cdef float t0 = 0
    cdef float t1 = 0

    cdef float[:] t = np.empty((num_pts,), dtype=np.float32)
    cdef float[:,::1] tangent = np.empty((vertices.shape[0]-2, 3), dtype=np.float32)
    cdef float[:,::1] tangents = np.empty((2*tangent.shape[0]+2, 3), dtype=np.float32)
    cdef float[:,:,::1] segments = np.empty((vertices.shape[0]-1, 4, 3), dtype=np.float32)
    cdef float[:] grid = np.empty(vertices.shape[0], dtype=np.float32)
    cdef float[:,::1] prod = np.empty((4, 3), dtype=np.float32)

    grid = check_grid(grid, alpha, vertices)
    cdef float[:,::1] smoothed = np.empty((num_pts, 3), dtype=np.float32)

    for i in range(vertices.shape[0]):
        # compute tangent over triplets of vertices and grid points
        if i < vertices.shape[0]-2:
            tangent[i] = compute_tangent(vertices[i:i+3], grid[i:i+3])

    # fill tangents array by duplicating each value of tangent starting from the second
    for i in range(tangent.shape[0]):
        tangents[2*i+1] = tangent[i]
        tangents[2*i+2] = tangent[i]


    # Calculate tangent for "natural" end condition
    x0, x1 = vertices[0], vertices[1]
    t0, t1 = grid[0], grid[1]
    delta = t1 - t0

    for i in range(3):
        tangents[0][i] = 3 * (x1[i] - x0[i]) / (2*delta) - tangent[0][i] / 2

    x0, x1 = vertices[vertices.shape[0]-2], vertices[vertices.shape[0]-1]
    t0, t1 = grid[grid.shape[0]-2], grid[grid.shape[0]-1]
    delta = t1 - t0
    for i in range(3):
        tangents[tangents.shape[0]-1][i] = 3 * (x1[i] - x0[i]) / (2*delta) - tangent[tangent.shape[0]-1][i] / 2

    for i in range(vertices.shape[0]-1):
        x0 = np.asarray(vertices[i])
        x1 = np.asarray(vertices[i+1])
        v0 = np.asarray(tangents[2*i])
        v1 = np.asarray(tangents[2*i+1])
        t0 = grid[i]
        t1 = grid[i+1]

        # for j in range(4):
        #     for k in range(3):
        #         prod[j][k] = matrix[j][0] * x0[k] + matrix[j][1] * x1[k] + matrix[j][2] * v0[k] + matrix[j][3] * v1[k]
        prod = matrix @ np.array([x0, x1, (t1 - t0) * v0, (t1 - t0) * v1])
        for j in range(4):
            for k in range(3):
                segments[i][j][k] = prod[j][k]

    t = np.linspace(0, np.array(grid).max(), num_pts).astype(np.float32)
    for i in range(t.shape[0]):
        if t[i] < grid[grid.shape[0]-1]:
            idx_temp = bisect_right(grid, t[i]) - 1
        else:
            idx_temp = len(grid) - 2

        t0 = grid[idx_temp:idx_temp+2][0]
        t1 = grid[idx_temp:idx_temp+2][1]
        tt = (t[i] - t0) / (t1 - t0)
        coefficients = segments[idx_temp]
        powers = np.arange(len(coefficients))[::-1]
        new_val = tt**powers @ coefficients
        for j in range(3):
            smoothed[i][j] = new_val[j]
    return smoothed


cdef float[:] check_grid(float[:] grid, float alpha, float[:,::1] vertices):
    cdef size_t i = 1
    cdef size_t ii = 0
    cdef size_t jj = 0
    cdef float diff = 0
    cdef float[:] x0 = np.empty((3,), dtype=np.float32)
    cdef float[:] x1 = np.empty((3,), dtype=np.float32)

    if alpha == 0:
        # NB: This is the same as alpha=0, except the type is int
        for jj in range(vertices.shape[0]):
            grid[jj] = jj

    grid[0] = 0
    for ii in range(vertices.shape[0]-1):
        for jj in range(3):
            x0[jj] = vertices[ii][jj]
            x1[jj] = vertices[ii+1][jj]

        # rewrite diff to avoid numpy overhead
        diff = sqrt((x1[0] - x0[0])**2 + (x1[1] - x0[1])**2 + (x1[2] - x0[2])**2)**alpha
        # x0 = np.asarray(vertices[ii])
        # x1 = np.asarray(vertices[ii+1])
        # diff = np.linalg.norm(x1 - x0)**alpha

        if diff == 0:
            raise ValueError(
                'Repeated vertices are not possible with alpha != 0')
        grid[i] = grid[i-1] + diff
        i += 1
    return grid


cpdef bint is_flipped( float[:,::1] fib_in, float[:,::1] ref_fib):

    cdef float dist_d=0
    cdef float dist_i=0
    cdef int i = 0

    d1_x = (ref_fib[0][0] - fib_in[0][0])**2
    d1_y = (ref_fib[0][1] - fib_in[0][1])**2
    d1_z = (ref_fib[0][2] - fib_in[0][2])**2

    dist_d = sqrt(d1_x + d1_y + d1_z)

    d1_x = (ref_fib[0][0] - fib_in[-1][0])**2
    d1_y = (ref_fib[0][1] - fib_in[-1][1])**2
    d1_z = (ref_fib[0][2] - fib_in[-1][2])**2

    dist_i = sqrt(d1_x + d1_y + d1_z)

    if dist_d > dist_i:
        return True
    else:
        return False


# cpdef double [:,::1] space_tovox(streamline, header,curr_space = None ):
#     """Method to change space reference of streamlines (.tck)
#     Note that if curr_space is None, space is interpreted as RASmm

#     Allowed spaces tranformation:
#     voxmm --> vox
#     rasmm --> vox

#     Parameters:

#     -----------

#     streamline : Numpy array Nx3
#         Data of the streamline, coordinates
#     header : NiftiHeader
#         header of the image
#     curr space : string
#         coordinates space of streamline to transform
#     """
#     streamline = np.asarray(streamline)
#     voxsize = np.asarray(header["pixdim"][1:4]) #resolution
#     affine = np.asarray([header["srow_x"],header["srow_y"],header["srow_z"],[0,0,0,1]]) #affine retrieved from the header
#     inverse = np.linalg.inv(affine) #inverse of affine
#     small = inverse[:-1,:-1].T
#     val = inverse[:-1,-1]
#     # if curr_space == "voxmm":
#     #     streamline /= voxsize
#     # elif curr_space == "rasmm":
#     #     streamline = np.matmul(streamline,inverse[:-1,:-1].T) + inverse[:-1,-1]
#     #     streamline += voxsize/2 #to point center of the voxel
#     #     streamline = np.floor(streamline) #cast


#     if not streamline.flags['C_CONTIGUOUS']:
#         streamline = np.ascontiguousarray(streamline)
#     if not small.flags['C_CONTIGUOUS']:
#         small = np.ascontiguousarray(small)
#     if not val.flags['C_CONTIGUOUS']:
#         val = np.ascontiguousarray(val)
#     if not small.flags['C_CONTIGUOUS']:
#         small = np.ascontiguousarray(small)

#     cdef double [:,::1] streamline_view = np.double(streamline)
#     cdef double [:,::1] small_view = small
#     cdef float  [::1] voxsize_view = voxsize
#     cdef double [::1] val_view = val
#     cdef double somma = 0.0
#     cdef size_t ii, yy

#     if curr_space == "voxmm":
#         for ii in range(streamline_view.shape[0]):
#             for yy in range(streamline_view.shape[1]):
#                 streamline_view[ii][yy] = streamline_view[ii][yy]/voxsize_view[yy]
#     else :     #rasmm
#         for ii in range(streamline_view.shape[0]):
#             for yy in range(streamline_view.shape[1]):
#                 somma = ((streamline_view[ii,0]*small_view[0,yy] + streamline_view[ii,1]*small_view[1,yy] + streamline_view[ii,2]*small_view[2,yy]) + val_view[yy])
#                 somma += (voxsize_view[yy]/2)
#                 streamline_view[ii][yy] = floor(somma)

#     return streamline_view