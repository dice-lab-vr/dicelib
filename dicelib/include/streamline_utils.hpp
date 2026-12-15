#ifndef STREAMLINE_UTILS_H
#define STREAMLINE_UTILS_H

#include "Catmull.h"
#include "psimpl_v7_src/psimpl.h"
#include "Vector.h"
#include <vector>
#include <iterator>
#include <cstring>

// =========================
// Function called by CYTHON
// =========================
int smooth_c( float* ptr_npaFiberI, int nP, float* ptr_npaFiberO, float ratio, float segment_len )
{
    std::vector<float>          polyline_simplified;
    std::vector<Vector<float>>  CPs;
    Catmull                     FIBER;
    int                         n;

    if ( nP<=2 )
    {
        // if input streamline has less than 2 points, just copy input to output
        for( int j=0; j<3*nP; j++ )
            *(ptr_npaFiberO++) = *(ptr_npaFiberI++);
        return nP;
    }
    else
    {
        // check that at least 3 points are considered
        n = nP*ratio;
        if ( n<3 )
            n = 3;

        // simplify input polyline down to n points
        psimpl::simplify_douglas_peucker_n<3>( ptr_npaFiberI, ptr_npaFiberI+3*nP, n, std::back_inserter(polyline_simplified) );

        CPs.resize( polyline_simplified.size()/3 );
        for( int j=0,index=0; j < polyline_simplified.size(); j=j+3 )
            CPs[index++].Set( polyline_simplified[j], polyline_simplified[j+1], polyline_simplified[j+2] );

        // perform interpolation
        FIBER.set( CPs );
        FIBER.eval( FIBER.L/segment_len );
        FIBER.arcLengthReparametrization( segment_len );

        // copy coordinates of the smoothed streamline back to python
        for( int j=0; j<FIBER.P.size(); j++ )
        {
            *(ptr_npaFiberO++) = FIBER.P[j].x;
            *(ptr_npaFiberO++) = FIBER.P[j].y;
            *(ptr_npaFiberO++) = FIBER.P[j].z;
        }
        return FIBER.P.size();
    }
}


int rdp_red_c( float* ptr_npaFiberI, int nP, float* ptr_npaFiberO, float epsilon, int n_pts_red )
{
    std::vector<float>          polyline_simplified;
    int                         n_out;

    if ( nP<=2 )
    {
        // if input streamline has less than 2 points, just copy input to output
        for( int j=0; j<3*nP; j++ )
            *(ptr_npaFiberO++) = *(ptr_npaFiberI++);
        return nP;
    }
    else
    {
        if ( n_pts_red>0 )
        {
            // simplify input polyline using to n points
            psimpl::simplify_douglas_peucker_n<3>( ptr_npaFiberI, ptr_npaFiberI+3*nP, n_pts_red, std::back_inserter(polyline_simplified) );
        }
        else
        {
            // simplify input polyline 
            psimpl::simplify_douglas_peucker<3>( ptr_npaFiberI, ptr_npaFiberI+3*nP, epsilon, std::back_inserter(polyline_simplified) );
        }

        for( int j=0; j<polyline_simplified.size(); j++ )
            *(ptr_npaFiberO++) = polyline_simplified[j];
        n_out = polyline_simplified.size()/3;

        return n_out;
    }
}


int create_replicas_point( float* ptr_pts_in, double* ptr_pts_out, double* ptr_blur_rho, double* ptr_blur_angle, int n_replicas, float fiberShiftX, float fiberShiftY, float fiberShiftZ )
{
    // From trk2dictionary, few little changes

    thread_local static Vector<double> S1, S2, q, n, nr, qxn, qxqxn, dir2;
    thread_local static double         alpha, w, R;
    thread_local static int            k;
    std::vector<double>                coord_replicas;

    // create duplicate points
    S1.x = ptr_pts_in[0]+fiberShiftX;
    S1.y = ptr_pts_in[1]+fiberShiftY;
    S1.z = ptr_pts_in[2]+fiberShiftZ;
    dir2.x = (ptr_pts_in[3]+fiberShiftX) - S1.x;
    dir2.y = (ptr_pts_in[4]+fiberShiftY) - S1.y;
    dir2.z = (ptr_pts_in[5]+fiberShiftZ) - S1.z;
    dir2.Normalize();
    n.x = dir2.y-dir2.z;
    n.y = dir2.z-dir2.x;
    n.z = dir2.x-dir2.y;
    n.Normalize();

    // duplicate first point and move to corresponding grid locations
    for(k=0; k<n_replicas ;k++)
    {
        R = ptr_blur_rho[k];
        alpha = ptr_blur_angle[k];

        // quaternion (q.x, q.y, q.z, w) for rotation
        w = sin(alpha/2.0);
        q.x = dir2.x * w;
        q.y = dir2.y * w;
        q.z = dir2.z * w;
        w = cos(alpha/2.0);

        // rotate the segment's normal
        qxn.x = 2.0 * ( q.y * n.z - q.z * n.y );
        qxn.y = 2.0 * ( q.z * n.x - q.x * n.z );
        qxn.z = 2.0 * ( q.x * n.y - q.y * n.x );
        qxqxn.x = q.y * qxn.z - q.z * qxn.y;
        qxqxn.y = q.z * qxn.x - q.x * qxn.z;
        qxqxn.z = q.x * qxn.y - q.y * qxn.x;
        nr.x = n.x + w * qxn.x + qxqxn.x;
        nr.y = n.y + w * qxn.y + qxqxn.y;
        nr.z = n.z + w * qxn.z + qxqxn.z;
        nr.Normalize();

        // move first point to corresponding grid location
        *(ptr_pts_out++) = S1.x + R*nr.x;
        *(ptr_pts_out++) = S1.y + R*nr.y;
        *(ptr_pts_out++) = S1.z + R*nr.z;
    }

    return n_replicas;
}


static inline void lineMeet( const Vector<float>& p1, const Vector<float>& d1,
                             const Vector<float>& p2, const Vector<float>& d2, Vector<float>& o )
{
    float wx = p1.x-p2.x, wy = p1.y-p2.y, wz = p1.z-p2.z;
    float b = d1.x*d2.x + d1.y*d2.y + d1.z*d2.z;
    float d = d1.x*wx   + d1.y*wy   + d1.z*wz;
    float e = d2.x*wx   + d2.y*wy   + d2.z*wz;
    float den = 1.0f - b*b;
    if ( den < 1e-6f ) // (nearly) parallel lines; 1e-8f is below float precision of 1-b*b and would never trigger
    {
        o.x = 0.5f*( p1.x + p2.x );
        o.y = 0.5f*( p1.y + p2.y );
        o.z = 0.5f*( p1.z + p2.z );
        return;
    }
    float s = (b*e - d)/den, t = (e - b*d)/den;
    o.x = 0.5f*( (p1.x + s*d1.x) + (p2.x + t*d2.x) );
    o.y = 0.5f*( (p1.y + s*d1.y) + (p2.y + t*d2.y) );
    o.z = 0.5f*( (p1.z + s*d1.z) + (p2.z + t*d2.z) );
}

void create_replicas_streamline( float* fiber, int pts, float* fiber_out, int* pts_replica,
                                 int nReplicas, double* ptrBlurRho, double* ptrBlurAngle,
                                 double* ptrBlurWeights, bool doApplyBlur)
{
    thread_local static Vector<float> S1, S2, P_old, q, n, nr, qxn, qxqxn, E, dir1, n0;
    thread_local static double len, alpha, w, R, dot, sl;
    thread_local static int i, j, k, M, nOut; // M = state of the current replica: 0 clean (nothing removed yet), >0 stack size; nOut : number of points of the final replica
    // scratch buffers, all of size pts and shared by the replicas (one replica at a time)
    // D[i]  : unit direction of segment (i-1 -> i) (line i)
    // Npl[i]: normal of the plane at point i, already divided by dot(dir1, n)
    // V[i]  : "true" mitre vertices of the current replica (never clipped)
    // L[j]  : stack of the surviving offset-line ids of the current replica
    // (the final polyline of the replica is written directly into fiber_out)
    thread_local static std::vector<Vector<float>> D, Npl, V;
    thread_local static std::vector<int> L;
    const double EPS = 1e-2; // min signed length of a surviving offset line (mm) TODO: set it equal to the minimum segment length?

    if ( pts <= 2 )
    {
        pts_replica[0] = pts;
        return;
    }

    // does any active replica need the offset geometry (rho != 0)? If not, phase 1 and its buffers are not needed
    bool needMitre = false;
    for(k=0; k<nReplicas; k++)
    {
        if ( !doApplyBlur && k>0 )
            break;
        if ( ptrBlurWeights[k] >= 1e-3 && ptrBlurRho[k] != 0.0 )
        {
            needMitre = true;
            break;
        }
    }

    // resize each buffer only when the current streamline needs more room than it already has
    if ( needMitre && D.size() < (size_t)pts )
    {
        D.resize( pts );
        Npl.resize( pts );
        V.resize( pts );
        L.resize( pts );
    }
    Vector<float>* Vk = V.data();
    int*           Lk = L.data();

    /* ---------- phase 1: quantities that do not depend on the replica ---------- */
    if ( needMitre )
    {
        S1.x = fiber[0];
        S1.y = fiber[1];
        S1.z = fiber[2];
        // compute the direction of the segments
        for(i=1; i<pts ;i++)
        {
            S2.x = fiber[3*i+0];
            S2.y = fiber[3*i+1];
            S2.z = fiber[3*i+2];
            dir1.x = S2.x - S1.x;
            dir1.y = S2.y - S1.y;
            dir1.z = S2.z - S1.z;
            dir1.Normalize();
            D[i] = dir1;
            S1 = S2;
        }
        // compute the normal of the planes
        for(i=1; i<pts ;i++)
        {
            const Vector<float>& d1 = D[i];
            const Vector<float>& d2 = ( i == pts-1 ) ? D[i] : D[i+1];
            n.x = 0.5*(d1.x+d2.x);
            n.y = 0.5*(d1.y+d2.y);
            n.z = 0.5*(d1.z+d2.z);

            // normalize to avoid computations later on
            dot = d1.x*n.x + d1.y*n.y + d1.z*n.z;
            if ( dot < 1e-6 ) dot = 1e-6; // avoid division by 0 (when streamline makes a almost complete U-turn)
            Npl[i].x = n.x / dot;
            Npl[i].y = n.y / dot;
            Npl[i].z = n.z / dot;
        }

        // normal to the first direction (same for all replicas)
        n0.x = D[1].y - D[1].z;
        n0.y = D[1].z - D[1].x;
        n0.z = D[1].x - D[1].y;
        n0.Normalize();

        // first point of the streamline (unrotated)
        S1.x = fiber[0];
        S1.y = fiber[1];
        S1.z = fiber[2];
    }

    /* ---------- phase 2: one replica at a time ---------- */
    for(k=0; k<nReplicas ;k++)
    {
        if ( !doApplyBlur && k>0 )
            continue;
        if ( ptrBlurWeights[k] < 1e-3 ) // inactive replica
            continue;

        float* Ok = &fiber_out[(size_t)k*pts*3]; // output of replica k
        R = ptrBlurRho[k];

        if ( R == 0.0 )
        {
            // the centroid itself: no offset, no clipping
            std::memcpy( Ok, fiber, (size_t)pts*3*sizeof(float) );
            pts_replica[k] = pts;
            continue;
        }

        alpha = ptrBlurAngle[k];

        // quaternion (q.x, q.y, q.z, w) for rotation around the first direction
        w = sin(alpha/2.0);
        q.x = D[1].x * w;
        q.y = D[1].y * w;
        q.z = D[1].z * w;
        w = cos(alpha/2.0);

        // rotate the segment's normal
        qxn.x = 2.0 * ( q.y * n0.z - q.z * n0.y );
        qxn.y = 2.0 * ( q.z * n0.x - q.x * n0.z );
        qxn.z = 2.0 * ( q.x * n0.y - q.y * n0.x );
        qxqxn.x = q.y * qxn.z - q.z * qxn.y;
        qxqxn.y = q.z * qxn.x - q.x * qxn.z;
        qxqxn.z = q.x * qxn.y - q.y * qxn.x;
        nr.x = n0.x + w * qxn.x + qxqxn.x;
        nr.y = n0.y + w * qxn.y + qxqxn.y;
        nr.z = n0.z + w * qxn.z + qxqxn.z;
        nr.Normalize();

        // move first point to corresponding grid location
        Vk[0].x = S1.x + R*nr.x;
        Vk[0].y = S1.y + R*nr.y;
        Vk[0].z = S1.z + R*nr.z;

        Ok[0] = Vk[0].x;
        Ok[1] = Vk[0].y;
        Ok[2] = Vk[0].z;
        nOut = 1;
        M = 0; // 0 = clean (nothing removed yet), >0 = stack size

    // move all remaining points
    for(i=1; i<pts ;i++)
    {
        // S2 = point on the plane
        S2.x = fiber[3*i+0];
        S2.y = fiber[3*i+1];
        S2.z = fiber[3*i+2];

            const Vector<float>& d1 = D[i];
            const Vector<float>& np = Npl[i];
            Vector<float>& Pn = Vk[i];

            // true mitre vertex of the offset lines i and i+1: ALWAYS advance, never skip
            P_old.x = Vk[i-1].x;
            P_old.y = Vk[i-1].y;
            P_old.z = Vk[i-1].z;
            len = (S2.x-P_old.x)*np.x + (S2.y-P_old.y)*np.y + (S2.z-P_old.z)*np.z;
            Pn.x = P_old.x + d1.x * len;
            Pn.y = P_old.y + d1.y * len;
            Pn.z = P_old.z + d1.z * len;

            if ( M == 0 )
            { // normal case: nothing removed yet
                if ( len > EPS ) // no need for correction (common case)
                {
                    Ok[i*3+0] = Pn.x;
                    Ok[i*3+1] = Pn.y;
                    Ok[i*3+2] = Pn.z;
                    if ( i == pts-1 ) pts_replica[k] = pts;
                    continue;
                }
                // else = first reversed (bad) line: this replica needs clipping for the first time
                M = i; // change state to "clipped"
                for(j=0; j<M ;j++) Lk[j] = j+1; // materialise the id stack (until now it was implicit: lines 1..i)
            }
            else
            { // clipped: top line = Lk[M-1], starting at Ok[M-1] (different from Vk[i-1] because some lines have been popped)
                const Vector<float>& dt = D[ Lk[M-1] ];
                sl = (Pn.x-Ok[(M-1)*3+0])*dt.x + (Pn.y-Ok[(M-1)*3+1])*dt.y + (Pn.z-Ok[(M-1)*3+2])*dt.z; // signed length of the top line (Ok[m-1] --> Pn)
                if ( sl > EPS || ( i == pts-1 && M == 1 ) ) // line is still fine or it's the last vertex (the last remaining line is never dropped)
                {
                    Ok[M*3+0] = Pn.x;
                    Ok[M*3+1] = Pn.y;
                    Ok[M*3+2] = Pn.z;
                    if ( i == pts-1 ) 
                        pts_replica[k] = M+1;
                    else
                    {
                        Lk[M] = i+1;
                        ++M;
                    }
                    continue;
                }
            }

            // ---- top line is reversed -> pop it (and any further reversed ones) ----
            E.x = Pn.x; // end vertex of the top line
            E.y = Pn.y;
            E.z = Pn.z;
            while( 1 )
            {
                if ( --M == 0 ) break; // next line starts at the first point Ok[0]
                if ( i < pts-1 ) // new end of the new top = meet with line i+1
                    lineMeet( Vk[ Lk[M-1] ], D[ Lk[M-1] ], Pn, D[i+1], E );
                const Vector<float>& dt2 = D[ Lk[M-1] ];
                sl = (E.x-Ok[(M-1)*3+0])*dt2.x + (E.y-Ok[(M-1)*3+1])*dt2.y + (E.z-Ok[(M-1)*3+2])*dt2.z;
                if ( sl > EPS || ( i == pts-1 && M == 1 ) ) break;
            }

            if ( i == pts-1 )
            {
                Ok[M*3+0] = Pn.x;
                Ok[M*3+1] = Pn.y;
                Ok[M*3+2] = Pn.z;
                pts_replica[k] = M+1;
            }
            else
            {
                if ( M > 0 )
                {
                    Ok[M*3+0] = E.x;
                    Ok[M*3+1] = E.y;
                    Ok[M*3+2] = E.z;
                }
                Lk[M] = i+1; // push line i+1
                ++M;
            }
        }
    }
}

#endif
