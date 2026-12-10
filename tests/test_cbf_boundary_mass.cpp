/// Tests the consistent boundary mass kernel of the CBF (consistent boundary flux) radial stress,
/// add_consistent_boundary_mass() in apps/mantlecirculation/src/diagnostics.hpp.
///
/// The boundary mass matrix is  M_ij = ∫_Γ φ_i φ_j dΓ  on the surface or the CMB. We check
///
///  1. 1^T M 1 = |Γ| = 4 π r^2, converging with O(h^2) (the flat triangles are inscribed in the sphere), i.e. the
///     error drops by ~4 per refinement level.
///  2. M is symmetric: x^T (M y) = y^T (M x) for two smooth fields x, y.
///  3. The diagonal (diagonal_only = true) sums to exactly |Γ_h| / 2 (each triangle contributes 3 * 2|T|/12).
///  4. CBFBoundaryMassOperator applies M on surface and CMB nodes and the identity on all other nodes.
///
/// The domain is split into several radial and lateral subdomains, so that the additive halo exchange and the
/// handling of radial subdomain interfaces are exercised as well.

#include <Kokkos_Core.hpp>
#include <cmath>
#include <iostream>

#include "../apps/mantlecirculation/src/diagnostics.hpp"
#include "communication/shell/communication.hpp"
#include "terra/grid/grid_types.hpp"
#include "terra/grid/shell/spherical_shell.hpp"
#include "terra/kernels/common/grid_operations.hpp"
#include "util/init.hpp"

using namespace terra;

using grid::Grid4DDataScalar;
using grid::shell::DistributedDomain;
using grid::shell::ShellBoundaryFlag;
using linalg::VectorW1Scalar;
using mantlecirculation::ScalarType;

struct Result
{
    ScalarType area;
    ScalarType area_exact;
    ScalarType symmetry_error;
    ScalarType diagonal_error;
    ScalarType operator_error;
};

/// dst = M src on the selected boundary (0 elsewhere), including the additive halo exchange.
void apply_boundary_mass(
    const DistributedDomain&                                  domain,
    VectorW1Scalar< ScalarType >&                             dst,
    const VectorW1Scalar< ScalarType >&                       src,
    const grid::Grid3DDataVec< ScalarType, 3 >&               coords_shell,
    const grid::Grid2DDataScalar< ScalarType >&               coords_radii,
    const Grid4DDataScalar< grid::shell::ShellBoundaryFlag >& boundary_mask,
    const bool                                                at_surface,
    const bool                                                diagonal_only )
{
    auto dst_data = dst.grid_data();
    Kokkos::deep_copy( dst_data, ScalarType( 0 ) );
    mantlecirculation::add_consistent_boundary_mass(
        dst_data, src.grid_data(), coords_shell, coords_radii, boundary_mask, at_surface, diagonal_only );
    Kokkos::fence();
    communication::shell::send_recv( domain, dst_data, communication::CommunicationReduction::SUM );
}

/// max_i | (A x)_i - expected_i |, expected = (M_surface + M_cmb) x on boundary nodes and x elsewhere (all ranks).
ScalarType operator_error(
    const VectorW1Scalar< ScalarType >&                       Ax,
    const VectorW1Scalar< ScalarType >&                       Mx,
    const VectorW1Scalar< ScalarType >&                       x,
    const Grid4DDataScalar< grid::shell::ShellBoundaryFlag >& boundary_mask )
{
    const auto Ax_d = Ax.grid_data();
    const auto Mx_d = Mx.grid_data();
    const auto x_d  = x.grid_data();
    const int  nr   = static_cast< int >( x_d.extent( 3 ) );

    ScalarType err = 0;
    Kokkos::parallel_reduce(
        "operator_error",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
            { 0, 0, 0, 0 },
            { static_cast< int >( x_d.extent( 0 ) ),
              static_cast< int >( x_d.extent( 1 ) ),
              static_cast< int >( x_d.extent( 2 ) ),
              nr } ),
        KOKKOS_LAMBDA( const int sd, const int i, const int j, const int r, ScalarType& e ) {
            const ScalarType expected = mantlecirculation::is_cbf_boundary_node( boundary_mask, sd, i, j, r, nr ) ?
                                            Mx_d( sd, i, j, r ) :
                                            x_d( sd, i, j, r );
            e = Kokkos::max( e, Kokkos::abs( Ax_d( sd, i, j, r ) - expected ) );
        },
        Kokkos::Max< ScalarType >( err ) );
    MPI_Allreduce( MPI_IN_PLACE, &err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
    return err;
}

/// Fills `v` with a smooth function of the node coordinates (same value on all copies of a node).
void fill_smooth(
    VectorW1Scalar< ScalarType >&               v,
    const grid::Grid3DDataVec< ScalarType, 3 >& coords_shell,
    const grid::Grid2DDataScalar< ScalarType >& coords_radii,
    const int                                   variant )
{
    auto data = v.grid_data();
    Kokkos::parallel_for(
        "fill_smooth",
        Kokkos::MDRangePolicy< Kokkos::Rank< 4 > >(
            { 0, 0, 0, 0 },
            { static_cast< int >( data.extent( 0 ) ),
              static_cast< int >( data.extent( 1 ) ),
              static_cast< int >( data.extent( 2 ) ),
              static_cast< int >( data.extent( 3 ) ) } ),
        KOKKOS_LAMBDA( const int sd, const int x, const int y, const int r ) {
            const auto p = grid::shell::coords( sd, x, y, r, coords_shell, coords_radii );
            data( sd, x, y, r ) =
                variant == 0 ? ScalarType( 1 ) + p( 0 ) + ScalarType( 0.5 ) * p( 2 ) * p( 2 ) : p( 1 ) * p( 1 ) - p( 2 );
        } );
    Kokkos::fence();
}

Result test( const int level, const bool at_surface )
{
    constexpr ScalarType r_inner = 0.5;
    constexpr ScalarType r_outer = 1.0;

    // Two lateral and two radial subdomains per diamond: exercises halo exchange and radial interfaces.
    const auto domain = DistributedDomain::create_uniform( level, level, r_inner, r_outer, 1, 1 );

    const auto ownership_mask = grid::setup_node_ownership_mask_data( domain );
    const auto boundary_mask  = grid::shell::setup_boundary_mask_data( domain );
    const auto coords_shell   = grid::shell::subdomain_unit_sphere_single_shell_coords< ScalarType >( domain );
    const auto coords_radii   = grid::shell::subdomain_shell_radii< ScalarType >( domain );

    const auto flag       = at_surface ? ShellBoundaryFlag::SURFACE : ShellBoundaryFlag::CMB;
    const auto r_boundary = at_surface ? r_outer : r_inner;

    VectorW1Scalar< ScalarType > x( "x", domain, ownership_mask );
    VectorW1Scalar< ScalarType > y( "y", domain, ownership_mask );
    VectorW1Scalar< ScalarType > Mx( "Mx", domain, ownership_mask );
    VectorW1Scalar< ScalarType > My( "My", domain, ownership_mask );

    // 1. Area: M 1, summed over the owned boundary nodes.
    linalg::assign( x, ScalarType( 1 ) );
    apply_boundary_mass( domain, Mx, x, coords_shell, coords_radii, boundary_mask, at_surface, false );
    const ScalarType area = kernels::common::masked_sum(
        Mx.grid_data(), ownership_mask, boundary_mask, grid::NodeOwnershipFlag::OWNED, flag );

    // 3. Diagonal: sums to half of the discrete area.
    apply_boundary_mass( domain, My, x, coords_shell, coords_radii, boundary_mask, at_surface, true );
    const ScalarType diagonal_sum = kernels::common::masked_sum(
        My.grid_data(), ownership_mask, boundary_mask, grid::NodeOwnershipFlag::OWNED, flag );

    // 2. Symmetry: x^T M y = y^T M x.
    fill_smooth( x, coords_shell, coords_radii, 0 );
    fill_smooth( y, coords_shell, coords_radii, 1 );
    apply_boundary_mass( domain, Mx, x, coords_shell, coords_radii, boundary_mask, at_surface, false );
    apply_boundary_mass( domain, My, y, coords_shell, coords_radii, boundary_mask, at_surface, false );
    const ScalarType xMy = linalg::dot( x, My );
    const ScalarType yMx = linalg::dot( y, Mx );

    // 4. CBF operator: M on both boundaries, identity elsewhere. Mx := (M_surface + M_cmb) x.
    {
        auto Mx_data = Mx.grid_data();
        Kokkos::deep_copy( Mx_data, ScalarType( 0 ) );
        for ( const bool s : { true, false } )
            mantlecirculation::add_consistent_boundary_mass(
                Mx_data, x.grid_data(), coords_shell, coords_radii, boundary_mask, s, false );
        Kokkos::fence();
        communication::shell::send_recv( domain, Mx_data, communication::CommunicationReduction::SUM );
    }
    mantlecirculation::CBFBoundaryMassOperator A( domain, coords_shell, coords_radii, boundary_mask );
    linalg::apply( A, x, My );
    const ScalarType op_error = operator_error( My, Mx, x, boundary_mask ) / linalg::norm_inf( x );

    return Result{
        .area           = area,
        .area_exact     = 4.0 * Kokkos::numbers::pi * r_boundary * r_boundary,
        .symmetry_error = std::abs( xMy - yMx ) / std::abs( xMy ),
        .diagonal_error = std::abs( diagonal_sum - 0.5 * area ) / area,
        .operator_error = op_error };
}

int main( int argc, char** argv )
{
    util::terra_initialize( &argc, &argv );

    for ( const bool at_surface : { false, true } )
    {
        ScalarType prev_error = 0;
        for ( int level = 1; level <= 5; ++level )
        {
            const auto       res   = test( level, at_surface );
            const ScalarType error = std::abs( res.area - res.area_exact );
            const ScalarType order = level > 1 ? prev_error / error : 0;

            std::cout << ( at_surface ? "surface" : "CMB    " ) << " level " << level << ": area " << res.area
                      << " (exact " << res.area_exact << "), error " << error << ", error ratio " << order
                      << ", symmetry error " << res.symmetry_error << ", diagonal error " << res.diagonal_error
                      << ", operator error " << res.operator_error << std::endl;

            if ( res.symmetry_error > 1e-12 || res.diagonal_error > 1e-12 || res.operator_error > 1e-12 )
            {
                std::cout << "FAILED: boundary mass matrix not symmetric, wrong diagonal or wrong CBF operator."
                          << std::endl;
                return EXIT_FAILURE;
            }
            if ( level > 2 && order < 3.2 )
            {
                std::cout << "FAILED: area does not converge with O(h^2)." << std::endl;
                return EXIT_FAILURE;
            }
            prev_error = error;
        }
    }

    return EXIT_SUCCESS;
}
