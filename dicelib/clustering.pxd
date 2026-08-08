# cython: boundscheck=False, wraparound=False, profile=False, language_level=3
cdef class DistanceMetric:
    cdef:
        int n_pts
    cdef (double, int) calculate(self, double[:,::1] f, double[:,::1] g) nogil
    cdef (double, int, int) closest_centroid(self, double[:,::1] streamline, float[:,:,::1] centroids, int n_clusters, float thr) nogil

cdef class AverageEuclideanDistance(DistanceMetric):
    cdef (double, int) calculate(self, double[:,::1] f, double[:,::1] g) nogil
    cdef (double, int, int) closest_centroid(self, double[:,::1] streamline, float[:,:,::1] centroids, int n_clusters, float thr) nogil

cdef class AverageSquaredEuclideanDistance(DistanceMetric):
    cdef (double, int) calculate(self, double[:,::1] f, double[:,::1] g) nogil
    cdef (double, int, int) closest_centroid(self, double[:,::1] streamline, float[:,:,::1] centroids, int n_clusters, float thr) nogil

cdef class AverageSquaredEuclideanDistanceDCT(DistanceMetric):
    cdef:
        int n_dct
    cdef (double, int) calculate(self, double[:,::1] f, double[:,::1] g) nogil
    cdef (double, int, int) closest_centroid(self, double[:,::1] streamline, float[:,:,::1] centroids, int n_clusters, float thr) nogil