#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "grid/grid_types.hpp"
#include "grid/shell/spherical_shell.hpp"
#include "interpolators.hpp"
#include "io.hpp"
#include "kokkos/kokkos_wrapper.hpp"
#include "linalg/vector_q1.hpp"
#include "parameters.hpp"
#include "shell/spherical_harmonics.hpp"
#include "util/logging.hpp"

namespace terra::mantlecirculation {

struct ComputeConductiveProfile
{
    ScalarType                     r_min_, r_max_, T_min_;
    Grid2DDataScalar< ScalarType > radii_;
    Grid2DDataScalar< ScalarType > radial_profile_;

    KOKKOS_INLINE_FUNCTION
    void operator()( const int id, const int r ) const
    {
        // Guard against zero radius (non-owned ghost nodes may have zero coordinates).
        const ScalarType radius = radii_( id, r );
        if ( radius < ScalarType( 1e-15 ) )
        {
            radial_profile_( id, r ) = ScalarType( 0 );
            return;
        }
        radial_profile_( id, r ) = ( r_min_ * r_max_ / radius - r_min_ ) / ( r_max_ - r_min_ ) + T_min_;
    }
};

struct ComputePowerLawProfile
{
    ScalarType                     r_min_, r_max_, T_min_, T_max_;
    Grid2DDataScalar< ScalarType > radii_;
    Grid2DDataScalar< ScalarType > radial_profile_;
    ScalarType                     exponent_ = 5.0;

    KOKKOS_INLINE_FUNCTION
    void operator()( const int id, const int r ) const
    {
        const ScalarType radius = radii_( id, r );
        const ScalarType frac   = ( r_max_ - radius ) / ( r_max_ - r_min_ );

        radial_profile_( id, r ) = T_min_ + ( T_max_ - T_min_ ) * Kokkos::pow( frac, exponent_ );
    }
};

/// Adds a cylindrical temperature anomaly whose axis is the radial line through the unit vector axis_.
/// For a node at Cartesian position x:  s = x . axis (coordinate along the axis),
/// rho = |x - s * axis| (perpendicular distance to the axis). The node is inside if
/// |s - s_center| <= H/2 and rho <= D/2 (and s > 0, i.e. the same hemisphere as the axis).
/// With edge_width > 0 the step is replaced by a smoothstep of that width centred on the boundary.
struct CylinderPerturbationAdder
{
    ScalarType                                  eps_;
    ScalarType                                  T_min_, T_max_;
    ScalarType                                  axis_x_, axis_y_, axis_z_; // unit vector
    ScalarType                                  s_center_;                 // radius of cylinder centre
    ScalarType                                  half_height_, radius_, edge_width_;
    Grid3DDataVec< ScalarType, 3 >              grid_;
    Grid2DDataScalar< ScalarType >              radii_;
    Grid4DDataScalar< ScalarType >              data_;
    Grid4DDataScalar< grid::NodeOwnershipFlag > mask_;

    KOKKOS_INLINE_FUNCTION
    ScalarType profile( const ScalarType signed_dist_inside ) const
    {
        // signed_dist_inside > 0 inside, < 0 outside
        if ( edge_width_ <= ScalarType( 0 ) )
        {
            return signed_dist_inside >= ScalarType( 0 ) ? ScalarType( 1 ) : ScalarType( 0 );
        }
        const ScalarType t =
            Kokkos::clamp( signed_dist_inside / edge_width_ + ScalarType( 0.5 ), ScalarType( 0 ), ScalarType( 1 ) );
        return t * t * ( ScalarType( 3 ) - ScalarType( 2 ) * t );
    }

    KOKKOS_INLINE_FUNCTION
    void operator()( const int id, const int x, const int y, const int r ) const
    {
        const auto process_owns_point = util::has_flag( mask_( id, x, y, r ), grid::NodeOwnershipFlag::OWNED );
        if ( !process_owns_point )
        {
            data_( id, x, y, r ) = ScalarType( 0 );
            return;
        }

        const dense::Vec< ScalarType, 3 > p = grid::shell::coords( id, x, y, r, grid_, radii_ );

        const ScalarType s = p( 0 ) * axis_x_ + p( 1 ) * axis_y_ + p( 2 ) * axis_z_;
        if ( s <= ScalarType( 0 ) )
        {
            return;
        }
        const ScalarType dx  = p( 0 ) - s * axis_x_;
        const ScalarType dy  = p( 1 ) - s * axis_y_;
        const ScalarType dz  = p( 2 ) - s * axis_z_;
        const ScalarType rho = Kokkos::sqrt( dx * dx + dy * dy + dz * dz );

        const ScalarType w_lateral = profile( radius_ - rho );
        const ScalarType w_axial   = profile( half_height_ - Kokkos::abs( s - s_center_ ) );
        const ScalarType w         = w_lateral * w_axial;

        if ( w > ScalarType( 0 ) )
        {
            data_( id, x, y, r ) = Kokkos::clamp( data_( id, x, y, r ) + eps_ * w, T_min_, T_max_ );
        }
    }
};

/// Set T (Q1) from the configured initial-condition profile,
/// and add an optional noise or spherical-harmonic perturbation of maximum size
/// parameters.physics_parameters.initial_temperature.perturbation_amplitude.
///
/// Three profiles are supported:
///   * CONDUCTIVE: Spherical steady-state conduction solution.
///   * POWER_LAW: Radial exponential T_min + (T_max - T_min) * radius_frac^5,
///     with radius_frac = (r_max - radius) / (r_max - r_min).
///   * FROM_FILE: Reading custom temperature profile from csv file.
template < typename ScalarType >
void initialize_temperature_fields(
    linalg::VectorQ1Scalar< ScalarType >&                           T,
    grid::Grid2DDataScalar< ScalarType >&                           T_ref,
    const grid::shell::DistributedDomain&                           domain,
    const grid::Grid3DDataVec< ScalarType, 3 >&                     coords_shell,
    const grid::Grid2DDataScalar< ScalarType >&                     coords_radii,
    const grid::Grid4DDataScalar< grid::NodeOwnershipFlag >&        ownership_mask,
    const grid::Grid4DDataScalar< grid::shell::ShellBoundaryFlag >& boundary_mask,
    const Parameters&                                               prm )
{
    using util::logroot;
    const auto& init_temp = prm.physics_parameters.initial_temperature;

    if ( init_temp.profile == InitialTemperatureProfile::FROM_FILE )
    {
        util::logroot << "Reading reference temperature from: '" << init_temp.Tref_profile_csv_path << "'" << std::endl;

        // Read and populate reference temperature profile
        T_ref = shell::interpolate_radial_profile_into_subdomains_from_csv(
            init_temp.Tref_profile_csv_path,
            prm.physics_parameters.radial_profiles_radii_key,
            init_temp.Tref_profile_value_key,
            coords_radii,
            ScalarType( 1 ) / prm.mesh_parameters.mantle_thickness_m,
            ScalarType( 1 ) / prm.boundary_parameters.delta_T_K );
    }

    else if ( init_temp.profile == InitialTemperatureProfile::CONDUCTIVE )
    {
        util::logroot << "Computing conductive reference temperature profile" << std::endl;

        Kokkos::parallel_for(
            "ComputeConductiveProfile",
            grid::shell::local_domain_md_range_policy_radial( domain ),
            ComputeConductiveProfile{
                prm.mesh_parameters.radius_min,
                prm.mesh_parameters.radius_max,
                prm.boundary_parameters.temperature_min,
                coords_radii,
                T_ref } );
    }

    else if ( init_temp.profile == InitialTemperatureProfile::POWER_LAW )
    {
        util::logroot << "Computing power-law reference temperature profile" << std::endl;

        Kokkos::parallel_for(
            "ComputePowerLawProfile",
            grid::shell::local_domain_md_range_policy_radial( domain ),
            ComputePowerLawProfile{
                prm.mesh_parameters.radius_min,
                prm.mesh_parameters.radius_max,
                prm.boundary_parameters.temperature_min,
                prm.boundary_parameters.temperature_max,
                coords_radii,
                T_ref } );
    }

    // Broadcast reference profile to Q1 nodes
    Kokkos::parallel_for(
        "RadialProfileToQ1",
        grid::shell::local_domain_md_range_policy_nodes( domain ),
        RadialProfileToQ1{ T.grid_data(), T_ref } );
    Kokkos::fence();

    // Add initial perturbation
    if ( init_temp.perturbation == InitialPerturbation::NOISE )
    {
        util::logroot << "Adding random noise..." << std::endl;

        // Add noise
        Kokkos::parallel_for(
            "noise to Q1 temperature",
            grid::shell::local_domain_md_range_policy_nodes( domain ),
            NoiseAdder{
                init_temp.perturbation_amplitude,
                prm.boundary_parameters.temperature_min,
                prm.boundary_parameters.temperature_max,
                prm.mesh_parameters.radius_min,
                prm.mesh_parameters.radius_max,
                true, /* taper_near_boundaries */
                coords_shell,
                coords_radii,
                T.grid_data(),
                ownership_mask } );
        Kokkos::fence();

        // Communicate to ghost nodes
        communication::shell::send_recv( domain, T.grid_data(), communication::CommunicationReduction::MAX );
    }

    else if ( init_temp.perturbation == InitialPerturbation::SPHERICAL_HARMONICS )
    {
        const bool sph = ( init_temp.sph_degree_l > 0 && init_temp.perturbation_amplitude != 0.0 );
        const bool sph_2 =
            ( init_temp.sph_degree_l_2 > 0 && init_temp.sph_factor_2 != 0.0 &&
              init_temp.perturbation_amplitude != 0.0 );

        if ( sph )
        {
            util::logroot << "Adding spherical harmonic perturbation..." << std::endl;

            grid::Grid3DDataScalar< ScalarType > sph_coeffs;

            sph_coeffs = shell::spherical_harmonics_coefficients_grid< ScalarType, ScalarType >(
                init_temp.sph_degree_l, init_temp.sph_order_m, coords_shell );

            if ( sph_2 )
            {
                grid::Grid3DDataScalar< ScalarType > sph_coeffs_2;

                sph_coeffs_2 = shell::spherical_harmonics_coefficients_grid< ScalarType, ScalarType >(
                    init_temp.sph_degree_l_2, init_temp.sph_order_m_2, coords_shell );
                const ScalarType factor_2 = static_cast< ScalarType >( init_temp.sph_factor_2 );

                // Combine spherical harmonics
                Kokkos::parallel_for(
                    "combine spherical harmonics",
                    Kokkos::MDRangePolicy< Kokkos::Rank< 3 > >(
                        { 0, 0, 0 },
                        { static_cast< int >( sph_coeffs.extent( 0 ) ),
                          static_cast< int >( sph_coeffs.extent( 1 ) ),
                          static_cast< int >( sph_coeffs.extent( 2 ) ) } ),
                    KOKKOS_LAMBDA( int sd, int x, int y ) {
                        sph_coeffs( sd, x, y ) += factor_2 * sph_coeffs_2( sd, x, y );
                    } );
                Kokkos::fence();
            }

            // Normalize sph-coefficients to [-1, 1], so the user-chosen perturbation amplitude remains meaningful
            ScalarType max_abs_sph;

            Kokkos::parallel_reduce(
                "sph_coeffs_max_abs",
                Kokkos::MDRangePolicy< Kokkos::Rank< 3 > >(
                    { 0, 0, 0 }, { sph_coeffs.extent( 0 ), sph_coeffs.extent( 1 ), sph_coeffs.extent( 2 ) } ),
                KOKKOS_LAMBDA( int id, int x, int y, ScalarType& max_tmp ) {
                    max_tmp = Kokkos::max( max_tmp, Kokkos::abs( sph_coeffs( id, x, y ) ) );
                },
                Kokkos::Max< ScalarType >( max_abs_sph ) );

            // Normalize in-place
            Kokkos::parallel_for(
                "normalize sph_coeffs",
                Kokkos::MDRangePolicy< Kokkos::Rank< 3 > >(
                    { 0, 0, 0 }, { sph_coeffs.extent( 0 ), sph_coeffs.extent( 1 ), sph_coeffs.extent( 2 ) } ),
                KOKKOS_LAMBDA( int id, int x, int y ) { sph_coeffs( id, x, y ) /= max_abs_sph; } );
            Kokkos::fence();

            SphericalHarmonicPerturbationAdder adder{
                init_temp.perturbation_amplitude,
                prm.boundary_parameters.temperature_min,
                prm.boundary_parameters.temperature_max,
                prm.mesh_parameters.radius_min,
                prm.mesh_parameters.radius_max,
                true, /*taper_near_boundaries*/
                coords_radii,
                sph_coeffs,
                T.grid_data(),
                ownership_mask };

            // Optionally restrict the perturbation to a single radial layer
            if ( init_temp.sph_layer >= 0 )
            {
                const auto& radii      = domain.domain_info().radii();
                const int   num_layers = static_cast< int >( radii.size() ) - 1;

                if ( init_temp.sph_layer >= num_layers )
                {
                    Kokkos::abort(
                        ( "--initial-temperature-sph-layer = " + std::to_string( init_temp.sph_layer ) +
                          " is out of range: the mesh has " + std::to_string( num_layers ) +
                          " radial layers (valid: 0 ... " + std::to_string( num_layers - 1 ) + ")." )
                            .c_str() );
                }

                const int    i      = init_temp.sph_layer;
                const double r_lo   = radii[i];
                const double r_hi   = radii[i + 1];
                double       min_dr = r_hi - r_lo;
                for ( int k = 0; k < num_layers; ++k )
                {
                    min_dr = std::min( min_dr, radii[k + 1] - radii[k] );
                }

                adder.restrict_to_layer_ = true;
                adder.layer_r_lo_        = static_cast< ScalarType >( r_lo );
                adder.layer_r_hi_        = static_cast< ScalarType >( r_hi );
                adder.layer_tol_         = static_cast< ScalarType >( 0.25 * min_dr );

                util::logroot << "Restricting spherical harmonic perturbation to radial layer " << i << " of "
                              << num_layers << " (r in [" << r_lo << ", " << r_hi << "], nondimensional)"
                              << std::endl;
            }

            // Add spherical harmonic perturbation
            Kokkos::parallel_for(
                "SphericalHarmonicPerturbationAdder", grid::shell::local_domain_md_range_policy_nodes( domain ), adder );
            Kokkos::fence();

            // Communicate to ghost nodes
            communication::shell::send_recv( domain, T.grid_data(), communication::CommunicationReduction::MAX );
        }
    }

    else if ( init_temp.perturbation == InitialPerturbation::CYLINDER )
    {
        // Length scale: km -> nondimensional mesh units (or identity for nondimensional input).
        const double L = prm.devel_parameters.nondimensional_input ?
                             1.0 :
                             1000.0 / prm.mesh_parameters.mantle_thickness_m;

        const double deg2rad = M_PI / 180.0;
        const double lon     = init_temp.cylinder_lon_deg * deg2rad;
        const double lat     = init_temp.cylinder_lat_deg * deg2rad;

        const double r_surface   = prm.mesh_parameters.radius_max;
        const double s_center    = r_surface - init_temp.cylinder_center_depth_km * L;
        const double half_height = 0.5 * init_temp.cylinder_height_km * L;
        const double radius      = 0.5 * init_temp.cylinder_diameter_km * L;
        const double edge_width  = init_temp.cylinder_edge_width_km * L;

        if ( init_temp.cylinder_diameter_km <= 0.0 || init_temp.cylinder_height_km <= 0.0 )
        {
            Kokkos::abort( "Cylinder perturbation: diameter and height must be positive." );
        }
        if ( s_center <= prm.mesh_parameters.radius_min || s_center >= r_surface )
        {
            Kokkos::abort( "Cylinder perturbation: centre depth lies outside the mantle (CMB ... surface)." );
        }

        util::logroot << "Adding cylindrical perturbation: lon = " << init_temp.cylinder_lon_deg
                      << " deg, lat = " << init_temp.cylinder_lat_deg << " deg, D = " << init_temp.cylinder_diameter_km
                      << ", H = " << init_temp.cylinder_height_km << ", centre depth = "
                      << init_temp.cylinder_center_depth_km << ", edge width = " << init_temp.cylinder_edge_width_km
                      << ", amplitude = " << init_temp.perturbation_amplitude << std::endl;
        if ( s_center - half_height < prm.mesh_parameters.radius_min || s_center + half_height > r_surface )
        {
            util::logroot << "WARNING: cylinder extends beyond the mantle; it is truncated at the boundaries."
                          << std::endl;
        }

        Kokkos::parallel_for(
            "CylinderPerturbationAdder",
            grid::shell::local_domain_md_range_policy_nodes( domain ),
            CylinderPerturbationAdder{
                static_cast< ScalarType >( init_temp.perturbation_amplitude ),
                prm.boundary_parameters.temperature_min,
                prm.boundary_parameters.temperature_max,
                static_cast< ScalarType >( std::cos( lat ) * std::cos( lon ) ),
                static_cast< ScalarType >( std::cos( lat ) * std::sin( lon ) ),
                static_cast< ScalarType >( std::sin( lat ) ),
                static_cast< ScalarType >( s_center ),
                static_cast< ScalarType >( half_height ),
                static_cast< ScalarType >( radius ),
                static_cast< ScalarType >( edge_width ),
                coords_shell,
                coords_radii,
                T.grid_data(),
                ownership_mask } );
        Kokkos::fence();

        // Communicate to ghost nodes
        communication::shell::send_recv( domain, T.grid_data(), communication::CommunicationReduction::MAX );
    }
}

// Read custom radial profiles (if given), nondimensionalise and fill respective 2D array.
// Fill radially constant otherwise.
template < typename ScalarType >
void radial_profile_init(
    grid::Grid2DDataScalar< ScalarType >&       rho_profile,
    grid::Grid2DDataScalar< ScalarType >&       alpha_profile,
    grid::Grid2DDataScalar< ScalarType >&       cp_profile,
    const grid::shell::DistributedDomain&       domain,
    const grid::Grid2DDataScalar< ScalarType >& coords_radii,
    const Parameters&                           prm )
{
    const auto& phys = prm.physics_parameters;

    // Density
    if ( !phys.density_profile_csv_path.empty() )
    {
        rho_profile = shell::interpolate_radial_profile_into_subdomains_from_csv(
            phys.density_profile_csv_path,
            phys.radial_profiles_radii_key,
            phys.density_profile_value_key,
            coords_radii,
            ScalarType( 1 ) / prm.mesh_parameters.mantle_thickness_m,
            ScalarType( 1 ) / phys.reference_density );
    }
    else if ( phys.compressible )
    {
        const ScalarType surface_density = phys.surface_density_nondim;
        const ScalarType dissipation_nr  = phys.dissipation_number;
        const ScalarType radius_max      = prm.mesh_parameters.radius_max;
        const ScalarType grueneisen_prm  = phys.grueneisen_parameter;

        // Adiabatic compression
        Kokkos::parallel_for(
            "adiabatic compression",
            grid::shell::local_domain_md_range_policy_radial( domain ),
            KOKKOS_LAMBDA( int id, int r ) {
                rho_profile( id, r ) =
                    surface_density *
                    Kokkos::exp( dissipation_nr * ( radius_max - coords_radii( id, r ) ) / grueneisen_prm );
            } );
        Kokkos::fence();
    }
    else // Fill with ones if incompressible
    {
        Kokkos::deep_copy( rho_profile, ScalarType( 1 ) );
    }

    // alpha
    if ( !phys.alpha_profile_csv_path.empty() )
    {
        alpha_profile = shell::interpolate_radial_profile_into_subdomains_from_csv(
            phys.alpha_profile_csv_path,
            phys.radial_profiles_radii_key,
            phys.alpha_profile_value_key,
            coords_radii,
            ScalarType( 1 ) / prm.mesh_parameters.mantle_thickness_m,
            ScalarType( 1 ) / phys.thermal_expansivity );
    }
    else // Fill with ones
    {
        Kokkos::deep_copy( alpha_profile, ScalarType( 1 ) );
    }

    // Cp
    if ( !phys.cp_profile_csv_path.empty() )
    {
        cp_profile = shell::interpolate_radial_profile_into_subdomains_from_csv(
            phys.cp_profile_csv_path,
            phys.radial_profiles_radii_key,
            phys.cp_profile_value_key,
            coords_radii,
            ScalarType( 1 ) / prm.mesh_parameters.mantle_thickness_m,
            ScalarType( 1 ) / phys.specific_heat_capacity );
    }
    else // Fill with ones
    {
        Kokkos::deep_copy( cp_profile, ScalarType( 1 ) );
    }
}

template < typename ScalarType >
void subtract_radial_profile(
    linalg::VectorQ1Scalar< ScalarType >&       dst,
    const linalg::VectorQ1Scalar< ScalarType >& src,
    const grid::Grid2DDataScalar< ScalarType >& profile,
    const grid::shell::DistributedDomain&       domain )
{
    Kokkos::parallel_for(
        "subtract_radial_profile",
        grid::shell::local_domain_md_range_policy_nodes( domain ),
        SubtractRadialProfile{ profile, src.grid_data(), dst.grid_data() } );
    Kokkos::fence();
}

/// Spherical steady-state conduction profile  T_cond(r) = r_min·r_max/r − r_min.
/// Used as the reference temperature for the Nusselt-number diagnostic and
/// added to XDMF output for visualisation.
template < typename ScalarType >
void compute_reference_conductive_profile(
    linalg::VectorQ1Scalar< ScalarType >&       T_cond,
    const grid::shell::DistributedDomain&       domain,
    const grid::Grid3DDataVec< ScalarType, 3 >& coords_shell,
    const grid::Grid2DDataScalar< ScalarType >& coords_radii,
    const Parameters&                           prm )
{
    Kokkos::parallel_for(
        "conductive profile T_cond",
        grid::shell::local_domain_md_range_policy_nodes( domain ),
        ConductiveProfileInterpolator{
            domain.domain_info().radii().front(),
            domain.domain_info().radii().back(),
            ScalarType( 0 ),
            prm.boundary_parameters.temperature_min,
            coords_shell,
            coords_radii,
            T_cond.grid_data(),
            {},
            false } );
    Kokkos::fence();
    // NOTE: do NOT call send_recv here.  Same rationale as in the IC kernel:
    // every subdomain copy of a shared node already gets the correct value, so
    // a SUM exchange would multiply it by the sharing count.
}

/// Load (u, T) from an XDMF checkpoint.
template < typename ScalarType >
void load_temperature_checkpoint(
    linalg::VectorQ1Vec< ScalarType, 3 >&       u_velocity,
    linalg::VectorQ1Scalar< ScalarType >&       T,
    const grid::shell::DistributedDomain&       domain,
    const grid::Grid3DDataVec< ScalarType, 3 >& coords_shell,
    const grid::Grid2DDataScalar< ScalarType >& coords_radii,
    const Parameters&                           prm )
{
    using util::logroot;

    logroot << "Loading checkpoint from " << prm.io_parameters.checkpoint_dir << " at simulation step "
            << prm.io_parameters.checkpoint_step << std::endl;

    // Checking if checkpoint is dimensional or nondimensional
    auto metadata_result = io::read_xdmf_checkpoint_metadata( prm.io_parameters.checkpoint_dir );
    if ( metadata_result.is_err() )
    {
        Kokkos::abort( metadata_result.error().c_str() );
    }
    const auto& metadata = metadata_result.unwrap();

    if ( metadata.is_dimensional == -1 )
    {
        // Checkpoint version 0 or 1 - no flag present.
        logroot << "\nWARNING: Checkpoint predates is_dimensional flag (version " << metadata.version
                << "). Assuming nondimensional.\n"
                << std::endl;
    }

    else if ( static_cast< bool >( metadata.is_dimensional ) != prm.devel_parameters.output_dimensional )
    {
        logroot
            << "\nWARNING: Read and write checkpoint details are inconsistent - one is dimensional, one is nondimensional.\n"
            << std::endl;
    }

    if ( static_cast< bool >( metadata.is_dimensional ) && prm.devel_parameters.nondimensional_input )
    {
        logroot
            << "\n Nondimensional input selected, but the checkpoint you are trying to read is dimensional. This will produce garbage. Exiting..."
            << std::endl;
        Kokkos::abort( "Error: Nondimensional input inconsistent with dimensional checkpoint." );
    }

    auto success_vel = io::read_xdmf_checkpoint_grid(
        prm.io_parameters.checkpoint_dir,
        std::string( "u_u" ),
        prm.io_parameters.checkpoint_step,
        domain,
        u_velocity.grid_data() );
    if ( success_vel.is_err() )
    {
        Kokkos::abort( success_vel.error().c_str() );
    }

    auto success_temp = io::read_xdmf_checkpoint_grid(
        prm.io_parameters.checkpoint_dir,
        std::string( "T" ),
        prm.io_parameters.checkpoint_step,
        domain,
        T.grid_data() );
    if ( success_temp.is_err() )
    {
        Kokkos::abort( success_temp.error().c_str() );
    }

    // Nondimensionalise checkpoint, if necessary
    if ( metadata.is_dimensional )
    {
        scale( T.grid_data(), ScalarType( 1 ) / prm.boundary_parameters.delta_T_K );
        scale( u_velocity.grid_data(), ScalarType( 1 ) / prm.physics_parameters.calc_cm_per_year );
    }
}

} // namespace terra::mantlecirculation
