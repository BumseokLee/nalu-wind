// Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC
// (NTESS), National Renewable Energy Laboratory, University of Texas Austin,
// Northwest Research Associates. Under the terms of Contract DE-NA0003525
// with NTESS, the U.S. Government retains certain rights in this software.
//
// This software is released under the BSD 3-clause license. See LICENSE file
// for more details.

#include <AFTGammaEquationSystem.h>
#include <AlgorithmDriver.h>
#include <AssembleScalarNonConformalSolverAlgorithm.h>
#include <AssembleNodeSolverAlgorithm.h>
#include <AssembleNodalGradNonConformalAlgorithm.h>
#include <AuxFunctionAlgorithm.h>
#include <ConstantAuxFunction.h>
#include <CopyFieldAlgorithm.h>
#include <DirichletBC.h>
#include <EquationSystem.h>
#include <EquationSystems.h>
#include <Enums.h>
#include <FieldFunctions.h>
#include <LinearSolvers.h>
#include <LinearSolver.h>
#include <LinearSystem.h>
#include <KynemaUGFEnv.h>
#include <KynemaUGFParsing.h>
#include <Realm.h>
#include <Realms.h>
#include <Simulation.h>
#include <SolutionOptions.h>
#include <SolverAlgorithmDriver.h>

#include <AlgTraits.h>
#include <kernel/KernelBuilder.h>
#include <kernel/KernelBuilderLog.h>

#include <AssembleElemSolverAlgorithm.h>

#include <edge_kernels/ScalarEdgeSolverAlg.h>
#include <edge_kernels/ScalarOpenEdgeKernel.h>

#include <node_kernels/AFTGammaNodeKernel.h>
#include <node_kernels/NodeKernelUtils.h>
#include <node_kernels/ScalarMassBDFNodeKernel.h>
#include <node_kernels/ScalarGclNodeKernel.h>

#include "ngp_utils/NgpFieldBLAS.h"
#include "ngp_algorithms/NodalGradEdgeAlg.h"
#include "ngp_algorithms/NodalGradElemAlg.h"
#include "ngp_algorithms/NodalGradBndryElemAlg.h"
#include "ngp_algorithms/EffDiffFluxCoeffAlg.h"

#include <overset/UpdateOversetFringeAlgorithmDriver.h>

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/FieldParallel.hpp>
#include <stk_mesh/base/MetaData.hpp>

#include <stk_io/IossBridge.hpp>

#include <iomanip>

namespace sierra {
namespace kynema_ugf {

AFTGammaEquationSystem::AFTGammaEquationSystem(EquationSystems& eqSystems)
  : EquationSystem(eqSystems, "AFTGammaEQS", "aft_gamma"),
    managePNG_(realm_.get_consistent_mass_matrix_png("aft_gamma")),
    aftGamma_(NULL),
    dgammadx_(NULL),
    gammaTmp_(NULL),
    visc_(NULL),
    tvisc_(NULL),
    evisc_(NULL),
    nodalGradAlgDriver_(realm_, "aft_gamma", "dgammadx")
{
  dofName_ = "aft_gamma";

  std::string solverName =
    realm_.equationSystems_.get_solver_block_name("aft_gamma");
  LinearSolver* solver = realm_.root()->linearSolvers_->create_solver(
    solverName, realm_.name(), EQ_AFT_GAMMA);
  linsys_ = LinearSystem::create(realm_, 1, this, solver);

  set_nodal_gradient("aft_gamma");
  KynemaUGFEnv::self().kynema_ugfOutputP0()
    << "Edge projected nodal gradient for aft_gamma: " << edgeNodalGradient_
    << std::endl;

  realm_.push_equation_to_systems(this);

  if (managePNG_)
    throw std::runtime_error(
      "AFTGammaEquationSystem::Error managePNG is not complete");

  // AFT has no k/omega to compute a local Tu, so a constant Tu is required
  if (realm_.get_turb_model_constant(TM_fsti) <= 0.0)
    throw std::runtime_error(
      "AFTGammaEquationSystem: the AFT transition model requires a "
      "positive freestream turbulence intensity; set "
      "turbulence_model_constants: fsti: <Tu in %> in solution_options");

  // The AFT2022 N_crit fit (Eq. 22) turns negative above Tu of about 9.5%
  const double nCritical =
    aft2022_critical_amplification(realm_.get_turb_model_constant(TM_fsti));
  if (nCritical <= 0.0)
    throw std::runtime_error(
      "AFTGammaEquationSystem: the AFT2022 critical amplification factor is "
      "not positive for the given fsti; the calibrated fit is valid for Tu "
      "below about 9.5%");
}

AFTGammaEquationSystem::~AFTGammaEquationSystem() = default;

void
AFTGammaEquationSystem::register_nodal_fields(
  const stk::mesh::PartVector& part_vec)
{
  stk::mesh::MetaData& meta_data = realm_.meta_data();

  const int nDim = meta_data.spatial_dimension();
  const int numStates = realm_.number_of_states();
  stk::mesh::Selector selector = stk::mesh::selectUnion(part_vec);

  aftGamma_ = &(meta_data.declare_field<double>(
    stk::topology::NODE_RANK, "aft_gamma", numStates));
  stk::mesh::put_field_on_mesh(*aftGamma_, selector, nullptr);
  realm_.augment_restart_variable_list("aft_gamma");

  dgammadx_ =
    &(meta_data.declare_field<double>(stk::topology::NODE_RANK, "dgammadx"));
  stk::mesh::put_field_on_mesh(*dgammadx_, selector, nDim, nullptr);
  stk::io::set_field_output_type(
    *dgammadx_, stk::io::FieldOutputType::VECTOR_3D);

  gammaTmp_ =
    &(meta_data.declare_field<double>(stk::topology::NODE_RANK, "aftGammaTmp"));
  stk::mesh::put_field_on_mesh(*gammaTmp_, selector, nullptr);

  visc_ =
    &(meta_data.declare_field<double>(stk::topology::NODE_RANK, "viscosity"));
  stk::mesh::put_field_on_mesh(*visc_, selector, nullptr);

  tvisc_ = &(meta_data.declare_field<double>(
    stk::topology::NODE_RANK, "turbulent_viscosity"));
  stk::mesh::put_field_on_mesh(*tvisc_, selector, nullptr);

  evisc_ = &(meta_data.declare_field<double>(
    stk::topology::NODE_RANK, "effective_viscosity_aft_gamma"));
  stk::mesh::put_field_on_mesh(*evisc_, selector, nullptr);

  if (
    numStates > 2 &&
    (!realm_.restarted_simulation() || realm_.support_inconsistent_restart())) {
    ScalarFieldType& aftGammaN = aftGamma_->field_of_state(stk::mesh::StateN);
    ScalarFieldType& aftGammaNp1 =
      aftGamma_->field_of_state(stk::mesh::StateNP1);

    CopyFieldAlgorithm* theCopyAlg = new CopyFieldAlgorithm(
      realm_, part_vec, &aftGammaNp1, &aftGammaN, 0, 1,
      stk::topology::NODE_RANK);
    copyStateAlg_.push_back(theCopyAlg);
  }
}

void
AFTGammaEquationSystem::register_interior_algorithm(stk::mesh::Part* part)
{
  const AlgorithmType algType = INTERIOR;

  ScalarFieldType& aftGammaNp1 = aftGamma_->field_of_state(stk::mesh::StateNP1);
  VectorFieldType& dgammadxNone =
    dgammadx_->field_of_state(stk::mesh::StateNone);

  if (edgeNodalGradient_ && realm_.realmUsesEdges_) {
    nodalGradAlgDriver_.register_edge_algorithm<ScalarNodalGradEdgeAlg>(
      algType, part, "aft_gamma_nodal_grad", &aftGammaNp1, &dgammadxNone);
  } else {
    nodalGradAlgDriver_.register_elem_algorithm<ScalarNodalGradElemAlg>(
      algType, part, "aft_gamma_nodal_grad", &aftGammaNp1, &dgammadxNone,
      edgeNodalGradient_);
  }

  if (!realm_.solutionOptions_->useConsolidatedSolverAlg_) {
    auto itsi = solverAlgDriver_->solverAlgMap_.find(algType);
    if (itsi == solverAlgDriver_->solverAlgMap_.end()) {
      SolverAlgorithm* theAlg = NULL;
      if (realm_.realmUsesEdges_) {
        theAlg = new ScalarEdgeSolverAlg(
          realm_, part, this, aftGamma_, dgammadx_, evisc_);
      } else {
        throw std::runtime_error(
          "AFTGAMMA: Attempt to use non-NGP element solver algorithm");
      }
      solverAlgDriver_->solverAlgMap_[algType] = theAlg;

      auto isrc = realm_.solutionOptions_->elemSrcTermsMap_.find("aft_gamma");
      if (isrc != realm_.solutionOptions_->elemSrcTermsMap_.end()) {
        throw std::runtime_error(
          "AFTGammaEquationSystem::Error can not use element source terms "
          "for an edge-based scheme");
      }
    } else {
      itsi->second->partVec_.push_back(part);
    }

    std::vector<std::string> checkAlgNames = {
      "aft_gamma_time_derivative", "lumped_aft_gamma_time_derivative"};
    bool elementMassAlg = supp_alg_is_requested(checkAlgNames);

    auto& solverAlgMap = solverAlgDriver_->solverAlgMap_;
    process_ngp_node_kernels(
      solverAlgMap, realm_, part, this,
      [&](AssembleNGPNodeSolverAlgorithm& nodeAlg) {
        if (!elementMassAlg)
          nodeAlg.add_kernel<ScalarMassBDFNodeKernel>(
            realm_.bulk_data(), aftGamma_);
        nodeAlg.add_kernel<AFTGammaNodeKernel>(realm_.meta_data());
      },
      [&](AssembleNGPNodeSolverAlgorithm& nodeAlg, std::string& srcName) {
        if (srcName == "gcl") {
          nodeAlg.add_kernel<ScalarGclNodeKernel>(
            realm_.bulk_data(), aftGamma_);
        } else {
          throw std::runtime_error("AFTGAMMA: Invalid source term: " + srcName);
        }
      });
  } else {
    throw std::runtime_error("AFTGAMMA: Element terms not supported");
  }

  if (!effDiffFluxAlg_) {
    effDiffFluxAlg_.reset(new EffDiffFluxCoeffAlg(
      realm_, part, visc_, tvisc_, evisc_, 1.0, 1.0, realm_.is_turbulent()));
  } else {
    effDiffFluxAlg_->partVec_.push_back(part);
  }
}

void
AFTGammaEquationSystem::register_inflow_bc(
  stk::mesh::Part* part,
  const stk::topology& /*theTopo*/,
  const InflowBoundaryConditionData& inflowBCData)
{
  const AlgorithmType algType = INFLOW;

  ScalarFieldType& aftGammaNp1 = aftGamma_->field_of_state(stk::mesh::StateNP1);
  VectorFieldType& dgammadxNone =
    dgammadx_->field_of_state(stk::mesh::StateNone);

  stk::mesh::MetaData& meta_data = realm_.meta_data();

  ScalarFieldType* theBcField = &(
    meta_data.declare_field<double>(stk::topology::NODE_RANK, "aft_gamma_bc"));
  stk::mesh::put_field_on_mesh(*theBcField, *part, nullptr);

  // AFT2022: gamma = 1 at inflow and open boundaries
  std::vector<double> userSpec(1, 1.0);
  ConstantAuxFunction* theAuxFunc = new ConstantAuxFunction(0, 1, userSpec);
  AuxFunctionAlgorithm* auxAlg = new AuxFunctionAlgorithm(
    realm_, part, theBcField, theAuxFunc, stk::topology::NODE_RANK);

  InflowUserData userData = inflowBCData.userData_;
  if (userData.externalData_)
    realm_.initCondAlg_.push_back(auxAlg);
  else
    bcDataAlg_.push_back(auxAlg);

  CopyFieldAlgorithm* theCopyAlg = new CopyFieldAlgorithm(
    realm_, part, theBcField, &aftGammaNp1, 0, 1, stk::topology::NODE_RANK);
  bcDataMapAlg_.push_back(theCopyAlg);

  nodalGradAlgDriver_.register_face_algorithm<ScalarNodalGradBndryElemAlg>(
    algType, part, "aft_gamma_nodal_grad", &aftGammaNp1, &dgammadxNone,
    edgeNodalGradient_);

  auto itd = solverAlgDriver_->solverDirichAlgMap_.find(algType);
  if (itd == solverAlgDriver_->solverDirichAlgMap_.end()) {
    DirichletBC* theAlg =
      new DirichletBC(realm_, this, part, &aftGammaNp1, theBcField, 0, 1);
    solverAlgDriver_->solverDirichAlgMap_[algType] = theAlg;
  } else {
    itd->second->partVec_.push_back(part);
  }
}

void
AFTGammaEquationSystem::register_open_bc(
  stk::mesh::Part* part,
  const stk::topology& partTopo,
  const OpenBoundaryConditionData& /*openBCData*/)
{
  const AlgorithmType algType = OPEN;

  ScalarFieldType& aftGammaNp1 = aftGamma_->field_of_state(stk::mesh::StateNP1);
  VectorFieldType& dgammadxNone =
    dgammadx_->field_of_state(stk::mesh::StateNone);

  stk::mesh::MetaData& meta_data = realm_.meta_data();

  ScalarFieldType* theBcField = &(meta_data.declare_field<double>(
    stk::topology::NODE_RANK, "open_aft_gamma_bc"));
  stk::mesh::put_field_on_mesh(*theBcField, *part, nullptr);

  // AFT2022: gamma = 1 at inflow and open boundaries
  std::vector<double> userSpec(1, 1.0);
  ConstantAuxFunction* theAuxFunc = new ConstantAuxFunction(0, 1, userSpec);
  AuxFunctionAlgorithm* auxAlg = new AuxFunctionAlgorithm(
    realm_, part, theBcField, theAuxFunc, stk::topology::NODE_RANK);
  bcDataAlg_.push_back(auxAlg);

  nodalGradAlgDriver_.register_face_algorithm<ScalarNodalGradBndryElemAlg>(
    algType, part, "aft_gamma_nodal_grad", &aftGammaNp1, &dgammadxNone,
    edgeNodalGradient_);

  if (realm_.realmUsesEdges_) {
    auto& solverAlgMap = solverAlgDriver_->solverAlgorithmMap_;
    AssembleElemSolverAlgorithm* elemSolverAlg = nullptr;
    bool solverAlgWasBuilt = false;

    std::tie(elemSolverAlg, solverAlgWasBuilt) =
      build_or_add_part_to_face_bc_solver_alg(
        *this, *part, solverAlgMap, "open");

    auto& dataPreReqs = elemSolverAlg->dataNeededByKernels_;
    auto& activeKernels = elemSolverAlg->activeKernels_;

    build_face_topo_kernel_automatic<ScalarOpenEdgeKernel>(
      partTopo, *this, activeKernels, "AFTGamma_open", realm_.meta_data(),
      *realm_.solutionOptions_, aftGamma_, theBcField, dataPreReqs);
  } else {
    throw std::runtime_error(
      "AFTGAMMA: Attempt to use non-NGP element open algorithm");
  }
}

void
AFTGammaEquationSystem::register_wall_bc(
  stk::mesh::Part* part,
  const stk::topology& /*theTopo*/,
  const WallBoundaryConditionData& /*wallBCData*/)
{
  const AlgorithmType algType = WALL;

  ScalarFieldType& aftGammaNp1 = aftGamma_->field_of_state(stk::mesh::StateNP1);
  VectorFieldType& dgammadxNone =
    dgammadx_->field_of_state(stk::mesh::StateNone);

  nodalGradAlgDriver_.register_face_algorithm<ScalarNodalGradBndryElemAlg>(
    algType, part, "aft_gamma_nodal_grad", &aftGammaNp1, &dgammadxNone,
    edgeNodalGradient_);
}

void
AFTGammaEquationSystem::register_symmetry_bc(
  stk::mesh::Part* part,
  const stk::topology& /*theTopo*/,
  const SymmetryBoundaryConditionData& /*symmetryBCData*/)
{
  const AlgorithmType algType = SYMMETRY;

  ScalarFieldType& aftGammaNp1 = aftGamma_->field_of_state(stk::mesh::StateNP1);
  VectorFieldType& dgammadxNone =
    dgammadx_->field_of_state(stk::mesh::StateNone);

  nodalGradAlgDriver_.register_face_algorithm<ScalarNodalGradBndryElemAlg>(
    algType, part, "aft_gamma_nodal_grad", &aftGammaNp1, &dgammadxNone,
    edgeNodalGradient_);
}

void
AFTGammaEquationSystem::register_overset_bc()
{
  create_constraint_algorithm(aftGamma_);

  equationSystems_.register_overset_field_update(aftGamma_, 1, 1);
}

void
AFTGammaEquationSystem::initialize()
{
  solverAlgDriver_->initialize_connectivity();
  linsys_->finalizeLinearSystem();
}

void
AFTGammaEquationSystem::reinitialize_linear_system()
{
  if (decoupledOverset_ && linsys_->config().reuseLinSysIfPossible())
    return;

  delete linsys_;

  std::string solverName =
    realm_.equationSystems_.get_solver_block_name("aft_gamma");
  LinearSolver* solver = realm_.root()->linearSolvers_->reinitialize_solver(
    solverName, realm_.name(), EQ_AFT_GAMMA);
  linsys_ = LinearSystem::create(realm_, 1, this, solver);

  solverAlgDriver_->initialize_connectivity();
  linsys_->finalizeLinearSystem();
}

void
AFTGammaEquationSystem::solve_and_update()
{
  assemble_nodal_gradient();
  compute_effective_diff_flux_coeff();

  for (int k = 0; k < maxIterations_; ++k) {
    KynemaUGFEnv::self().kynema_ugfOutputP0()
      << " " << k + 1 << "/" << maxIterations_ << std::setw(15) << std::right
      << userSuppliedName_ << std::endl;

    for (int oi = 0; oi < numOversetIters_; ++oi) {
      assemble_and_solve(gammaTmp_);
      update_and_clip();

      if (decoupledOverset_ && realm_.hasOverset_)
        realm_.overset_field_update(aftGamma_, 1, 1);
    }

    assemble_nodal_gradient();
  }
}

void
AFTGammaEquationSystem::update_and_clip()
{
  using MeshIndex = kynema_ugf_ngp::NGPMeshTraits<>::MeshIndex;

  const auto& meshInfo = realm_.mesh_info();
  const auto& meta = meshInfo.meta();
  const auto& ngpMesh = meshInfo.ngp_mesh();
  const auto& fieldMgr = meshInfo.ngp_field_manager();

  auto& aftGammaNp1 =
    fieldMgr.get_field<double>(aftGamma_->mesh_meta_data_ordinal());
  const auto& gammaTmp =
    fieldMgr.get_field<double>(gammaTmp_->mesh_meta_data_ordinal());
  auto* turbViscosity =
    meta.get_field<double>(stk::topology::NODE_RANK, "turbulent_viscosity");

  const stk::mesh::Selector sel =
    (meta.locally_owned_part() | meta.globally_shared_part()) &
    stk::mesh::selectField(*turbViscosity);

  aftGammaNp1.sync_to_device();

  // AFT2022: maximum change per update relative to the previous value
  const double maxRelativeChange = 0.5;

  kynema_ugf_ngp::run_entity_algorithm(
    "AFTGamma::update_and_clip", ngpMesh, stk::topology::NODE_RANK, sel,
    KOKKOS_LAMBDA(const MeshIndex& mi) {
      // Limit the update to 50% of the previous value (floored at 1 so that
      // a zero field can still evolve), then bound gamma to [0, 1]
      const double gammaOld = aftGammaNp1.get(mi, 0);
      const double maxDelta =
        maxRelativeChange * stk::math::max(stk::math::abs(gammaOld), 1.0);
      const double delta = stk::math::min(
        stk::math::max(gammaTmp.get(mi, 0), -maxDelta), maxDelta);
      aftGammaNp1.get(mi, 0) =
        stk::math::min(stk::math::max(gammaOld + delta, 0.0), 1.0);
    });

  aftGammaNp1.modify_on_device();
}

void
AFTGammaEquationSystem::assemble_nodal_gradient()
{
  const double timeA = -KynemaUGFEnv::self().kynema_ugf_time();
  nodalGradAlgDriver_.execute();
  timerMisc_ += (KynemaUGFEnv::self().kynema_ugf_time() + timeA);
}

void
AFTGammaEquationSystem::compute_effective_diff_flux_coeff()
{
  const double timeA = -KynemaUGFEnv::self().kynema_ugf_time();
  effDiffFluxAlg_->execute();
  timerMisc_ += (KynemaUGFEnv::self().kynema_ugf_time() + timeA);
}

void
AFTGammaEquationSystem::predict_state()
{
  const auto& ngpMesh = realm_.ngp_mesh();
  const auto& fieldMgr = realm_.ngp_field_manager();
  const auto& aftGammaN = fieldMgr.get_field<double>(
    aftGamma_->field_of_state(stk::mesh::StateN).mesh_meta_data_ordinal());
  auto& aftGammaNp1 = fieldMgr.get_field<double>(
    aftGamma_->field_of_state(stk::mesh::StateNP1).mesh_meta_data_ordinal());

  const auto& meta = realm_.meta_data();
  const stk::mesh::Selector sel =
    (meta.locally_owned_part() | meta.globally_shared_part() |
     meta.aura_part()) &
    stk::mesh::selectField(*aftGamma_);
  kynema_ugf_ngp::field_copy(ngpMesh, sel, aftGammaNp1, aftGammaN);
  aftGammaNp1.modify_on_device();
}

} // namespace kynema_ugf
} // namespace sierra