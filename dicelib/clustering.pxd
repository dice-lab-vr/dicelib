# cython: boundscheck=False, wraparound=False, profile=False, language_level=3
cdef class DistanceMetric:
    cdef:
        int n_pts
    cdef (double, int) calculate(self, const double[:,::1] f, const double[:,::1] g) noexcept nogil
    cdef (double, int, int) closest_centroid(self, const double[:,::1] streamline, const float[:,:,::1] centroids, int n_clusters, float thr) noexcept nogil

cdef class AverageEuclideanDistance(DistanceMetric):
    cdef (double, int) calculate(self, const double[:,::1] f, const double[:,::1] g) noexcept nogil
    cdef (double, int, int) closest_centroid(self, const double[:,::1] streamline, const float[:,:,::1] centroids, int n_clusters, float thr) noexcept nogil

cdef class AverageSquaredEuclideanDistance(DistanceMetric):
    cdef (double, int) calculate(self, const double[:,::1] f, const double[:,::1] g) noexcept nogil
    cdef (double, int, int) closest_centroid(self, const double[:,::1] streamline, const float[:,:,::1] centroids, int n_clusters, float thr) noexcept nogil

cdef class AverageSquaredEuclideanDistanceDCT(DistanceMetric):
    cdef:
        int n_dct
    cdef (double, int) calculate(self, const double[:,::1] f, const double[:,::1] g) noexcept nogil
    cdef (double, int, int) closest_centroid(self, const double[:,::1] streamline, const float[:,:,::1] centroids, int n_clusters, float thr) noexcept nogil