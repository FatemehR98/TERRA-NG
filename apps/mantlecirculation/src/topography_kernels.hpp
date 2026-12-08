#pragma once

#include <cmath>
#include <fstream>
#include <iomanip>
#include <optional>
#include <string>
#include <vector>

#include "diagnostics.hpp"
#include "grid/grid_types.hpp"
#include "grid/shell/spherical_shell.hpp"
#include "kokkos/kokkos_wrapper.hpp"
#include "linalg/vector_q1.hpp"
#include "linalg/vector_q1isoq2_q1.hpp"
#include "mpi/mpi.hpp"
#include "parameters.hpp"
#include "shell/spherical_harmonics.hpp"
#include "util/logging.hpp"

namespace terra::mantlecirculation {

/// @brief T = amplitude * Y on all nodes of the radial shell with radius r_shell (|r - r_shell| < tol), 0 elsewhere.
///
/// All copies of a node (owned and non-owned) get the same value, as for a field computed node-wise from the
/// coordinates, so no communication is needed.
inline void set_shell_sph_forcing(
    grid::Grid4DDataScalar< ScalarType >&       T,
    const grid::Grid3DDataScalar< ScalarType >& Y,
    const grid::Grid2DDataScalar< ScalarType >& coords_radii,
    const ScalarType                            r_shell,
    const ScalarType                            tol,
    const ScalarType                            amplitude )
{
    Kokkos::parallel_for(
        "topography_kernel_shell_forcing",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
            { 0, 0, 0, 0 },
            { static_cast< int >( T.extent( 0 ) ),
              static_cast< int >( T.extent( 1 ) ),
              static_cast< int >( T.extent( 2 ) ),
              static_cast< int >( T.extent( 3 ) ) } ),
        KOKKOS_LAMBDA( const int sd, const int x, const int y, const int r ) {
            T( sd, x, y, r ) =
                ( Kokkos::abs( coords_radii( sd, r ) - r_shell ) < tol ) ? amplitude * Y( sd, x, y ) : ScalarType( 0 );
        } );
    Kokkos::fence();
}

/// @brief L2 inner product ∫ f g dΩ over the unit sphere of two (subdomain, x, y) fields on the surface or CMB
///        boundary mesh (all ranks).
///
/// f and g are interpolated with P1 on the flat triangles of the unit-sphere grid (exact P1 mass matrix
/// M_tri = |tri| / 12 * [[2, 1, 1], [1, 2, 1], [1, 1, 2]], same triangles as add_consistent_boundary_mass()).
/// Only subdomains on the selected boundary contribute, so every triangle is counted exactly once.
inline ScalarType boundary_inner_product(
    const grid::Grid3DDataScalar< ScalarType >&                     f,
    const grid::Grid3DDataScalar< ScalarType >&                     g,
    const grid::Grid3DDataVec< ScalarType, 3 >&                     coords_shell,
    const grid::Grid4DDataScalar< grid::shell::ShellBoundaryFlag >& boundary_mask,
    const bool                                                      at_surface )
{
    const int num_subdomains = static_cast< int >( f.extent( 0 ) );
    const int nx             = static_cast< int >( f.extent( 1 ) );
    const int nr             = static_cast< int >( boundary_mask.extent( 3 ) );

    const int  r_b = at_surface ? ( nr - 1 ) : 0;
    const auto expected_flag =
        at_surface ? grid::shell::ShellBoundaryFlag::SURFACE : grid::shell::ShellBoundaryFlag::CMB;

    ScalarType local_sum = 0;
    Kokkos::parallel_reduce(
        "topography_kernel_boundary_inner_product",
        Kokkos::MDRangePolicy< Kokkos::Rank< 3 > >( { 0, 0, 0 }, { num_subdomains, nx - 1, nx - 1 } ),
        KOKKOS_LAMBDA( const int sd, const int xc, const int yc, ScalarType& sum ) {
            if ( boundary_mask( sd, xc, yc, r_b ) != expected_flag )
                return;

            const int tri_x[2][3] = { { xc, xc + 1, xc }, { xc + 1, xc, xc + 1 } };
            const int tri_y[2][3] = { { yc, yc, yc + 1 }, { yc + 1, yc + 1, yc } };

            for ( int w = 0; w < 2; ++w )
            {
                dense::Vec< ScalarType, 3 > p[3];
                for ( int i = 0; i < 3; ++i )
                    for ( int d = 0; d < 3; ++d )
                        p[i]( d ) = coords_shell( sd, tri_x[w][i], tri_y[w][i], d );

                const ScalarType area_12 = ( p[1] - p[0] ).cross( p[2] - p[0] ).norm() / ScalarType( 24 );

                ScalarType fg = 0, f_sum = 0, g_sum = 0;
                for ( int i = 0; i < 3; ++i )
                {
                    const ScalarType fi = f( sd, tri_x[w][i], tri_y[w][i] );
                    const ScalarType gi = g( sd, tri_x[w][i], tri_y[w][i] );
                    fg += fi * gi;
                    f_sum += fi;
                    g_sum += gi;
                }
                // f^T M_tri g = |tri| / 12 * ( Σ f_i g_i + Σ f_i Σ g_j )
                sum += area_12 * ( fg + f_sum * g_sum );
            }
        },
        local_sum );

    MPI_Allreduce( MPI_IN_PLACE, &local_sum, 1, mpi::mpi_datatype< ScalarType >(), MPI_SUM, MPI_COMM_WORLD );
    return local_sum;
}

/// @brief Response kernels of the surface and CMB topography to a δ-function density forcing of SH degree l.
///
/// For every interior radial shell k (or every n-th one, --topography-kernel-shell-stride) the temperature
/// deviation is set to T'_k = Y_lm on shell k and 0 elsewhere (a P1 hat function in radius), the Stokes system is
/// solved and the radial stress σ_rr on the surface and the CMB is recovered with the consistent boundary flux
/// method (BoundaryRadialStressCBF). The SH coefficient of σ_rr is obtained by L2 projection onto the same Y_lm:
///
///   σ_lm = ∫ σ_rr Y_lm dΩ / ∫ Y_lm Y_lm dΩ
///
/// Nondimensional momentum equation: -∇·(2η ε(u)) + ∇p = Ra T' r̂, i.e. (dimensional) the density anomaly is
/// δρ = -ρ_0 α ΔT T' and the hat function carries the mass δρ Δr_k per unit area, Δr_k = (r_{k+1} - r_{k-1}) / 2.
/// With the dynamic topography h = -σ_rr / (Δρ_b g) (Δρ_b = ρ_0 - ρ_w at the surface, ρ_0 - ρ_c at the CMB),
/// the dimensionless kernels h Δρ_b / (δρ Δr) are, for both boundaries,
///
///   K(r_k) = σ_lm / ( Ra T'_lm Δr_k )     (all quantities nondimensional, T'_lm = 1).
///
/// K_surface is in [-1, 0] and K_CMB in [0, 1] (free slip); they correspond to the toposurf_kernel / topocmb_kernel
/// of the propagator code multiplied by (ρ_0 - ρ_w) and (ρ_0 - ρ_c) respectively (without self-gravitation).
///
/// Writes <outdir>/topography_kernel_l<l>_m<m>.csv with one row per forcing shell. `sph_fit` =
/// (∫σY)² / (∫σ² ∫Y²) is the fraction of the boundary stress power in Y_lm (1 = pure degree-l response).
template < typename StokesType >
void compute_topography_kernels(
    StokesType&                                                     stokes,
    linalg::VectorQ1Scalar< ScalarType >&                           Tdev,
    const std::optional< linalg::VectorQ1IsoQ2Q1< ScalarType > >&   plate_velocities,
    const grid::Grid2DDataScalar< ScalarType >&                     rho_profile,
    const grid::Grid2DDataScalar< ScalarType >&                     alpha_profile,
    const grid::shell::DistributedDomain&                           domain,
    const grid::Grid3DDataVec< ScalarType, 3 >&                     coords_shell,
    const grid::Grid2DDataScalar< ScalarType >&                     coords_radii,
    const grid::Grid4DDataScalar< grid::shell::ShellBoundaryFlag >& boundary_mask,
    const grid::Grid4DDataScalar< grid::NodeOwnershipFlag >&        ownership_mask,
    const Parameters&                                               prm )
{
    using util::logroot;

    const int l = prm.physics_parameters.initial_temperature.sph_degree_l;
    const int m = prm.physics_parameters.initial_temperature.sph_order_m;

    if ( prm.physics_parameters.compressible )
        Kokkos::abort( "--topography-kernel requires an incompressible model (compressible = false)." );
    if ( l < 1 || m < -l || m > l )
        Kokkos::abort( "--topography-kernel requires --initial-temperature-sph-degree >= 1 and |order| <= degree." );
    if ( prm.kernel_parameters.shell_stride < 1 )
        Kokkos::abort( "--topography-kernel-shell-stride must be >= 1." );

    const auto& radii      = domain.domain_info().radii();
    const int   num_shells = static_cast< int >( radii.size() );

    double min_dr = radii.back() - radii.front();
    for ( int k = 0; k + 1 < num_shells; ++k )
        min_dr = std::min( min_dr, radii[k + 1] - radii[k] );

    const ScalarType Ra        = prm.physics_parameters.rayleigh_number;
    const ScalarType amplitude = 1.0; // linear problem: the kernel does not depend on it

    // Forcing harmonic on the unit-sphere grid, and its norm on both boundary meshes.
    const auto Y = shell::spherical_harmonics_coefficients_grid< ScalarType, ScalarType >( l, m, coords_shell );
    const ScalarType YY_surf = boundary_inner_product( Y, Y, coords_shell, boundary_mask, true );
    const ScalarType YY_cmb  = boundary_inner_product( Y, Y, coords_shell, boundary_mask, false );

    BoundaryRadialStressCBF cbf( domain, coords_shell, coords_radii, boundary_mask, ownership_mask );

    const std::string path = prm.io_parameters.outdir + "/topography_kernel_l" + std::to_string( l ) + "_m" +
                             std::to_string( m ) + ".csv";
    std::ofstream csv;
    if ( mpi::rank() == 0 )
    {
        csv.open( path );
        csv << "l,m,shell,radius_nondim,depth_km,dr_nondim,sigma_surface_lm,sigma_cmb_lm,"
               "kernel_surface,kernel_cmb,sph_fit_surface,sph_fit_cmb\n";
        csv << std::scientific << std::setprecision( 16 );
    }

    logroot << "\n--------- Topography kernels: l = " << l << ", m = " << m << ", " << num_shells - 2
            << " interior shells, stride " << prm.kernel_parameters.shell_stride << " ---------\n"
            << std::endl;

    for ( int k = 1; k < num_shells - 1; k += prm.kernel_parameters.shell_stride )
    {
        const double depth_km = ( radii.back() - radii[k] ) * prm.mesh_parameters.mantle_thickness_m / 1e3;
        const double dr       = 0.5 * ( radii[k + 1] - radii[k - 1] );

        set_shell_sph_forcing(
            Tdev.grid_data(), Y, coords_radii, ScalarType( radii[k] ), ScalarType( 0.25 * min_dr ), amplitude );

        stokes.solve(
            Tdev, plate_velocities, rho_profile, alpha_profile, /*compressible=*/false, /*log_convergence=*/true );
        cbf.compute( stokes.compute_momentum_residual( Tdev, rho_profile, alpha_profile ) );

        const auto& s_surf = cbf.sigma_rr_surface();
        const auto& s_cmb  = cbf.sigma_rr_cmb();

        const ScalarType sY_surf = boundary_inner_product( s_surf, Y, coords_shell, boundary_mask, true );
        const ScalarType sY_cmb  = boundary_inner_product( s_cmb, Y, coords_shell, boundary_mask, false );
        const ScalarType ss_surf = boundary_inner_product( s_surf, s_surf, coords_shell, boundary_mask, true );
        const ScalarType ss_cmb  = boundary_inner_product( s_cmb, s_cmb, coords_shell, boundary_mask, false );

        const ScalarType sigma_surf_lm = sY_surf / YY_surf;
        const ScalarType sigma_cmb_lm  = sY_cmb / YY_cmb;
        const ScalarType K_surf        = sigma_surf_lm / ( Ra * amplitude * dr );
        const ScalarType K_cmb         = sigma_cmb_lm / ( Ra * amplitude * dr );
        const ScalarType fit_surf      = ss_surf > 0 ? sY_surf * sY_surf / ( ss_surf * YY_surf ) : ScalarType( 0 );
        const ScalarType fit_cmb       = ss_cmb > 0 ? sY_cmb * sY_cmb / ( ss_cmb * YY_cmb ) : ScalarType( 0 );

        logroot << "Kernel l = " << l << ", shell " << k << " / " << num_shells - 1 << " (depth " << depth_km
                << " km): K_surface = " << K_surf << ", K_cmb = " << K_cmb << ", sph fit (surface, cmb) = ("
                << fit_surf << ", " << fit_cmb << ")" << std::endl;

        if ( mpi::rank() == 0 )
        {
            csv << l << "," << m << "," << k << "," << radii[k] << "," << depth_km << "," << dr << ","
                << sigma_surf_lm << "," << sigma_cmb_lm << "," << K_surf << "," << K_cmb << "," << fit_surf << ","
                << fit_cmb << "\n";
            csv.flush();
        }
    }

    logroot << "\nTopography kernels written to " << path << std::endl;
}

} // namespace terra::mantlecirculation
