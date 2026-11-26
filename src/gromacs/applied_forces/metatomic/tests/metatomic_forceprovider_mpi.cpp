/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 2026- The GROMACS Authors
 * and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
 * Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
 *
 * GROMACS is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License
 * as published by the Free Software Foundation; either version 2.1
 * of the License, or (at your option) any later version.
 *
 * GROMACS is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with GROMACS; if not, see
 * https://www.gnu.org/licenses, or write to the Free Software Foundation,
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
 *
 * If you want to redistribute modifications to GROMACS, please
 * consider that scientific software is very special. Version
 * control is crucial - bugs must be traceable. We will be happy to
 * consider code for inclusion in the official distribution, but
 * derived work must not be called official GROMACS. Details are found
 * in the README & COPYING files - if they are missing, get the
 * official version at https://www.gromacs.org.
 *
 * To help us fund GROMACS development, we humbly ask that you cite
 * the research papers on the package. Check out https://www.gromacs.org.
 */
/*! \internal \file
 * \brief
 * Tests of the MetatomicForceProvider with domain decomposition over two ranks
 *
 * \author Eric Boittier <eric.boittier@epfl.ch>
 * \ingroup module_applied_forces
 */
#include "gmxpre.h"

#include "config.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "gromacs/applied_forces/metatomic/metatomic_forceprovider.h"
#include "gromacs/applied_forces/metatomic/metatomic_options.h"
#include "gromacs/domdec/localatomset.h"
#include "gromacs/domdec/localatomsetmanager.h"
#include "gromacs/mdrunutility/mdmodulesnotifiers.h"
#include "gromacs/mdtypes/enerdata.h"
#include "gromacs/mdtypes/forceoutput.h"
#include "gromacs/mdtypes/iforceprovider.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/topology/atoms.h"
#include "gromacs/utility/gmxmpi.h"
#include "gromacs/utility/logger.h"
#include "gromacs/utility/loggerbuilder.h"
#include "gromacs/utility/mpicomm.h"
#include "gromacs/utility/stringstream.h"
#include "gromacs/utility/vec.h"

#include "testutils/mpitest.h"
#include "testutils/testasserts.h"

#include "linkcaps.h"
#include "testmodel.h"

namespace gmx
{
namespace test
{
namespace
{

using ::testing::HasSubstr;
using ::testing::Not;

//! What one evaluation of the force provider gave on this rank.
struct Evaluation
{
    //! The warnings of the main rank
    std::string warnings;
    //! The energy of the home atoms of this rank
    double energy;
    //! The forces on the home atoms of this rank
    std::vector<RVec> forces;
    //! The virial of this rank
    matrix virial;
};

/*! \brief Evaluate the recorder model once on the argon atoms at \p positions.
 *
 * \p homeAtoms are the global indices of the atoms on this rank, \p modelOptions the
 * options of the recorder model, and the uncertainty threshold is 10 kJ/mol. With
 * \p nonConservative the forces and the virial are the non-conservative outputs.
 */
Evaluation evaluate(const MpiComm&           mpiComm,
                    const std::vector<RVec>& positions,
                    const std::vector<int>&  homeAtoms,
                    const std::string&       modelOptions,
                    bool                     nonConservative = false)
{
    const int           numAtoms = static_cast<int>(positions.size());
    MetatomicOptions    options;
    LocalAtomSetManager atomSets;
    init_t_atoms(&options.params_.atoms_, numAtoms, false);
    for (int atom = 0; atom < numAtoms; ++atom)
    {
        options.params_.atoms_.atom[atom].atomnumber = 18;
        options.params_.mtaIndices_.push_back(atom);
    }
    options.params_.active               = true;
    options.params_.modelPath_           = "gromacs-test-recorder-model";
    options.params_.modelOptions         = modelOptions;
    options.params_.uncertaintyThreshold = "10";
    options.params_.checkConsistency     = true;
    options.params_.nonConservative      = nonConservative;
    options.params_.numAtoms_            = numAtoms;
    options.params_.mtaAtoms_            = std::make_unique<LocalAtomSet>(
            atomSets.add(ArrayRef<const Index>(options.params_.mtaIndices_)));
    options.params_.pbcType_ = std::make_unique<PbcType>(PbcType::Xyz);

    // as in mdrun, only the main rank logs
    StringOutputStream warnings;
    LoggerBuilder      builder;
    if (mpiComm.rank() == 0)
    {
        builder.addTargetStream(MDLogger::LogLevel::Warning, &warnings);
    }
    const LoggerOwner logger = builder.build();

    Evaluation evaluation;
    {
        MetatomicForceProvider provider(options, logger.logger(), mpiComm);

        const matrix      box = { { 3, 0, 0 }, { 0, 3, 0 }, { 0, 0, 3 } };
        std::vector<RVec> x;
        for (int atom : homeAtoms)
        {
            x.push_back(positions[atom]);
        }
        provider.gatherAtomNumbersIndices(MDModulesAtomsRedistributedSignal(
                box, x, {}, {}, mpiComm.isParallel() ? std::optional(ArrayRef<const int>(homeAtoms)) : std::nullopt));

        evaluation.forces.assign(x.size(), RVec(0, 0, 0));
        ForceWithVirial     forceWithVirial(evaluation.forces, true);
        gmx_enerdata_t      enerd(1, nullptr);
        ForceProviderOutput output(&forceWithVirial, &enerd);
        provider.calculateForces(
                ForceProviderInput(x, static_cast<int>(x.size()), {}, {}, 0.0, 0, box, mpiComm, nullptr),
                &output);
        evaluation.energy = enerd.term[InteractionFunction::MetatomicPotentialEnergy];
        copy_mat(forceWithVirial.getVirial(), evaluation.virial);
    }
    done_atom(&options.params_.atoms_);
    evaluation.warnings = warnings.toString();
    return evaluation;
}

//! Two argon atoms far apart, each with an energy uncertainty of 12 kJ/mol or more.
const std::vector<RVec> c_farApart = { RVec(0.5, 0.5, 0.5), RVec(2, 2, 2) };

TEST(MetatomicForceProviderMpi, CountsAtomsAboveTheUncertaintyThresholdOnAllRanks)
{
    GMX_MPI_TEST(RequireRankCount<2>);
    ASSERT_TRUE(registerRecorderPlugin());
    const MpiComm mpiComm(MPI_COMM_WORLD);
    // one atom on each rank
    const auto evaluation = evaluate(mpiComm, c_farApart, { mpiComm.rank() }, R"(uncertainty="12")");
    if (mpiComm.rank() == 0)
    {
        EXPECT_THAT(evaluation.warnings, HasSubstr("uncertainty on atomic energies for 2 atoms is larger"));
    }
}

TEST(MetatomicForceProviderMpi, CountsUncertaintiesWithARankWithoutAtoms)
{
    GMX_MPI_TEST(RequireRankCount<2>);
    ASSERT_TRUE(registerRecorderPlugin());
    const MpiComm mpiComm(MPI_COMM_WORLD);
    // both atoms on rank 1: rank 0 evaluates nothing but logs the count of rank 1
    const auto evaluation = evaluate(mpiComm,
                                     c_farApart,
                                     mpiComm.rank() == 1 ? std::vector<int>{ 0, 1 } : std::vector<int>{},
                                     R"(uncertainty="12")");
    if (mpiComm.rank() == 0)
    {
        EXPECT_THAT(evaluation.warnings, HasSubstr("uncertainty on atomic energies for 2 atoms is larger"));
    }
}

/* A model with an energy per atom only: each rank sums the energies of its home atoms,
 * and the gradients of these energies with respect to the atoms of the other rank are
 * forces on those atoms. The two ranks together give the energy, forces and virial of
 * one rank.
 */
TEST(MetatomicForceProviderMpi, SumsTheEnergyPerAtomOverRanks)
{
    GMX_MPI_TEST(RequireRankCount<2>);
    ASSERT_TRUE(registerRecorderPlugin());
    const MpiComm mpiComm(MPI_COMM_WORLD);
    // within 2 nm of each other, so that every rank sees all atoms
    const std::vector<RVec> positions = {
        RVec(0.5, 0.5, 0.5), RVec(0.9, 0.6, 0.5), RVec(1.6, 0.7, 0.6), RVec(2.1, 0.5, 0.4)
    };
    const std::string modelOptions = R"(sample_kinds="atom_energy" interaction_range="2")";

    const auto reference =
            evaluate(MpiComm(MpiComm::SingleRank{}), positions, { 0, 1, 2, 3 }, modelOptions);
    const std::vector<int> homeAtoms =
            mpiComm.rank() == 0 ? std::vector<int>{ 0, 1 } : std::vector<int>{ 2, 3 };
    const auto parallel = evaluate(mpiComm, positions, homeAtoms, modelOptions);

    double energy = parallel.energy;
    mpiComm.sumReduce(1, &energy);
    EXPECT_REAL_EQ_TOL(reference.energy, energy, relativeToleranceAsFloatingPoint(reference.energy, 1e-6));
    for (size_t k = 0; k < homeAtoms.size(); ++k)
    {
        for (int d = 0; d < DIM; ++d)
        {
            EXPECT_REAL_EQ_TOL(reference.forces[homeAtoms[k]][d],
                               parallel.forces[k][d],
                               relativeToleranceAsFloatingPoint(10, 1e-6))
                    << "atom " << homeAtoms[k] << ", dimension " << d;
        }
    }
    matrix virial;
    copy_mat(parallel.virial, virial);
    mpiComm.sumReduce(DIM * DIM, virial[0]);
    for (int a = 0; a < DIM; ++a)
    {
        for (int b = 0; b < DIM; ++b)
        {
            EXPECT_REAL_EQ_TOL(reference.virial[a][b], virial[a][b], relativeToleranceAsFloatingPoint(10, 1e-6))
                    << "virial " << a << ", " << b;
        }
    }
}

/*! \brief Link caps of linkcaps.h with the atoms in \p homeAtoms on each rank.
 *
 * Checks the energy and virial summed over the ranks, and the forces on the home atoms
 * of each rank, against those of linkcaps.h.
 */
void checkLinkCaps(const MpiComm&                       mpiComm,
                   const LinkCapSystem&                 system,
                   const std::vector<std::vector<int>>& homeAtoms)
{
    const int           numAtoms = static_cast<int>(system.positions.size());
    MetatomicOptions    options;
    LocalAtomSetManager atomSets;
    init_t_atoms(&options.params_.atoms_, numAtoms, false);
    for (int i = 0; i < numAtoms; ++i)
    {
        options.params_.atoms_.atom[i].atomnumber = 18;
        options.params_.mtaIndices_.push_back(i);
    }
    options.params_.active       = true;
    options.params_.modelPath_   = "metatomic-lj-model";
    options.params_.modelOptions = system.modelOptions();
    options.params_.numAtoms_    = numAtoms;
    options.params_.mtaAtoms_    = std::make_unique<LocalAtomSet>(
            atomSets.add(ArrayRef<const Index>(options.params_.mtaIndices_)));
    options.params_.pbcType_      = std::make_unique<PbcType>(PbcType::Xyz);
    options.params_.linkFrontier_ = system.linkFrontier();
    if (!system.sites.empty())
    {
        options.params_.mtaSites_         = system.sites;
        options.params_.siteChargeValues_ = { 0, 0 };
        options.params_.siteSpinValues_   = { 1, 1 };
    }

    matrix box;
    for (int a = 0; a < DIM; ++a)
    {
        for (int b = 0; b < DIM; ++b)
        {
            box[a][b] = static_cast<real>(system.box[a][b]);
        }
    }
    const auto&       home = homeAtoms[mpiComm.rank()];
    std::vector<RVec> x;
    for (const int atom : home)
    {
        x.push_back(system.positions[atom].toRVec());
    }

    const MDLogger         logger;
    MetatomicForceProvider provider(options, logger, mpiComm);
    provider.gatherAtomNumbersIndices(
            MDModulesAtomsRedistributedSignal(box, x, {}, {}, ArrayRef<const int>(home)));
    std::vector<RVec>   forces(x.size(), RVec(0, 0, 0));
    ForceWithVirial     forceWithVirial(forces, true);
    gmx_enerdata_t      enerd(1, nullptr);
    ForceProviderOutput output(&forceWithVirial, &enerd);
    provider.calculateForces(
            ForceProviderInput(x, static_cast<int>(x.size()), {}, {}, 0.0, 0, box, mpiComm, nullptr),
            &output);

    std::vector<double> sums = { enerd.term[InteractionFunction::MetatomicPotentialEnergy] };
    for (int a = 0; a < DIM; ++a)
    {
        for (int b = 0; b < DIM; ++b)
        {
            sums.push_back(forceWithVirial.getVirial()[a][b]);
        }
    }
    mpiComm.sumReduce(sums.size(), sums.data());

    constexpr double tolerance = GMX_DOUBLE ? 1e-8 : 1e-4;
    const double     energy    = system.energy();
    EXPECT_NEAR(sums[0], energy, tolerance * std::abs(energy));
    const auto expectedForces = system.forces();
    for (size_t k = 0; k < home.size(); ++k)
    {
        for (int d = 0; d < DIM; ++d)
        {
            const double expected = expectedForces[home[k]][d];
            EXPECT_NEAR(forces[k][d], expected, 1e-3 * (1 + std::abs(expected)))
                    << "atom " << home[k] << ", dimension " << d;
        }
    }
    const auto expectedVirial = system.virial();
    for (int a = 0; a < DIM; ++a)
    {
        for (int b = 0; b < DIM; ++b)
        {
            EXPECT_NEAR(sums[1 + 3 * a + b], expectedVirial[a][b], 1e-3 * (1 + std::abs(expectedVirial[a][b])))
                    << "virial " << a << ", " << b;
        }
    }
    done_atom(&options.params_.atoms_);
}

TEST(MetatomicForceProviderMpi, SpreadsTheForcesOnLinkCapsAcrossRanks)
{
    GMX_MPI_TEST(RequireRankCount<2>);
    if (!std::filesystem::exists(std::filesystem::path(GMX_METATOMIC_PLUGINS_DIR) / "metatomic-lj-plugin.so"))
    {
        GTEST_SKIP() << "the Lennard-Jones plugin of metatomic-core is not installed";
    }
    const MpiComm mpiComm(MPI_COMM_WORLD);
    // MM atom 3 and one of its embedded atoms on rank 0, its other embedded atom on rank 1:
    // rank 0 evaluates the cap of the other on a row of its own
    {
        SCOPED_TRACE("caps of atom 3 from both ranks");
        checkLinkCaps(mpiComm, LinkCapSystem(), { { 0, 3 }, { 1, 2, 4 } });
    }
    {
        SCOPED_TRACE("every capped bond across ranks");
        checkLinkCaps(mpiComm, LinkCapSystem(), { { 1, 3 }, { 0, 2, 4 } });
    }
    // two sites, each across the ranks
    {
        SCOPED_TRACE("two sites across ranks");
        checkLinkCaps(mpiComm, LinkCapSystem::inTwoSites(), { { 0, 1 }, { 2, 3, 4 } });
    }
    // rank 0 has the MM atom only, and its cap needs embedded atom 1, beyond the interaction
    // range of the MM atom
    {
        SCOPED_TRACE("a neighbour of a cap beyond the range of its MM atom");
        checkLinkCaps(
                mpiComm, LinkCapSystem::withANeighbourBeyondTheRangeOfTheMMAtom(), { { 2 }, { 0, 1 } });
    }
}

/* The non-conservative force of a home atom comes from its own rank, and the stress of
 * each rank is that of its home atoms: summed over the ranks, the virial is that of one
 * rank. A model that gave the stress of all the atoms it sees would count it once per rank.
 */
TEST(MetatomicForceProviderMpi, SumsTheNonConservativeStressOverRanks)
{
    GMX_MPI_TEST(RequireRankCount<2>);
    ASSERT_TRUE(registerRecorderPlugin());
    const MpiComm mpiComm(MPI_COMM_WORLD);
    // within 2 nm of each other, so that every rank sees all atoms
    const std::vector<RVec> positions = {
        RVec(0.5, 0.5, 0.5), RVec(0.9, 0.6, 0.5), RVec(1.6, 0.7, 0.6), RVec(2.1, 0.5, 0.4)
    };
    const std::string modelOptions = R"(non_conservative="" interaction_range="2")";

    const auto reference =
            evaluate(MpiComm(MpiComm::SingleRank{}), positions, { 0, 1, 2, 3 }, modelOptions, true);
    const std::vector<int> homeAtoms =
            mpiComm.rank() == 0 ? std::vector<int>{ 0, 1 } : std::vector<int>{ 2, 3 };
    const auto parallel = evaluate(mpiComm, positions, homeAtoms, modelOptions, true);

    // the home atoms of a rank come first in the system it gives the model, in order
    const double forceFactor =
            metatomic::unit_conversion_factor(RecorderModel::c_ncForceUnit, "kJ/mol/nm");
    for (size_t k = 0; k < homeAtoms.size(); ++k)
    {
        for (int d = 0; d < DIM; ++d)
        {
            const double force = forceFactor * RecorderModel::ncForce(k, d);
            EXPECT_REAL_EQ_TOL(force, parallel.forces[k][d], relativeToleranceAsFloatingPoint(force, 1e-6))
                    << "atom " << homeAtoms[k] << ", dimension " << d;
        }
    }
    const double stressFactor =
            metatomic::unit_conversion_factor(RecorderModel::c_ncStressUnit, "kJ/mol/nm^3");
    matrix virial;
    copy_mat(parallel.virial, virial);
    mpiComm.sumReduce(DIM * DIM, virial[0]);
    for (int a = 0; a < DIM; ++a)
    {
        for (int b = 0; b < DIM; ++b)
        {
            // half the stress of the four atoms times the volume of the 3 nm box
            const double expected = 0.5 * 27 * stressFactor * 4 * RecorderModel::ncStress(a, b);
            EXPECT_REAL_EQ_TOL(expected, reference.virial[a][b], relativeToleranceAsFloatingPoint(expected, 1e-6))
                    << "one-rank virial " << a << ", " << b;
            EXPECT_REAL_EQ_TOL(expected, virial[a][b], relativeToleranceAsFloatingPoint(expected, 1e-6))
                    << "virial " << a << ", " << b;
        }
    }
}

/*! \brief The force provider over several steps, with repartitions only when asked for.
 *
 * The atoms are argon in a 3 nm box, evaluated by the recorder model with \p modelOptions.
 */
class Steps
{
public:
    Steps(const MpiComm& mpiComm, int numAtoms, const std::string& modelOptions) : mpiComm_(mpiComm)
    {
        init_t_atoms(&options_.params_.atoms_, numAtoms, false);
        for (int atom = 0; atom < numAtoms; ++atom)
        {
            options_.params_.atoms_.atom[atom].atomnumber = 18;
            options_.params_.mtaIndices_.push_back(atom);
        }
        options_.params_.active           = true;
        options_.params_.modelPath_       = "gromacs-test-recorder-model";
        options_.params_.modelOptions     = modelOptions;
        options_.params_.checkConsistency = true;
        options_.params_.numAtoms_        = numAtoms;
        options_.params_.mtaAtoms_        = std::make_unique<LocalAtomSet>(
                atomSets_.add(ArrayRef<const Index>(options_.params_.mtaIndices_)));
        options_.params_.pbcType_ = std::make_unique<PbcType>(PbcType::Xyz);
        if (mpiComm.rank() == 0)
        {
            builder_.addTargetStream(MDLogger::LogLevel::Info, &log_);
        }
        logger_   = std::make_unique<LoggerOwner>(builder_.build());
        provider_ = std::make_unique<MetatomicForceProvider>(options_, logger_->logger(), mpiComm_);
    }
    ~Steps()
    {
        provider_.reset();
        done_atom(&options_.params_.atoms_);
    }

    //! Repartition: the home atoms of this rank are \p homeAtoms, at \p positions.
    void redistribute(const std::vector<RVec>& positions, const std::vector<int>& homeAtoms)
    {
        homeAtoms_   = homeAtoms;
        const auto x = homePositions(positions);
        provider_->gatherAtomNumbersIndices(MDModulesAtomsRedistributedSignal(
                c_box, x, {}, {}, std::optional(ArrayRef<const int>(homeAtoms_))));
    }

    //! The energy of all ranks with the atoms at \p positions.
    double energy(const std::vector<RVec>& positions)
    {
        auto                x = homePositions(positions);
        std::vector<RVec>   forces(x.size(), RVec(0, 0, 0));
        ForceWithVirial     forceWithVirial(forces, true);
        gmx_enerdata_t      enerd(1, nullptr);
        ForceProviderOutput output(&forceWithVirial, &enerd);
        provider_->calculateForces(
                ForceProviderInput(x, static_cast<int>(x.size()), {}, {}, 0.0, 0, c_box, mpiComm_, nullptr),
                &output);
        double energy = enerd.term[InteractionFunction::MetatomicPotentialEnergy];
        mpiComm_.sumReduce(1, &energy);
        return energy;
    }

    //! The log of the main rank, at the info level and above
    std::string log() const { return log_.toString(); }

private:
    std::vector<RVec> homePositions(const std::vector<RVec>& positions) const
    {
        std::vector<RVec> x;
        for (int atom : homeAtoms_)
        {
            x.push_back(positions[atom]);
        }
        return x;
    }

    static constexpr matrix c_box = { { 3, 0, 0 }, { 0, 3, 0 }, { 0, 0, 3 } };

    const MpiComm&                          mpiComm_;
    MetatomicOptions                        options_;
    LocalAtomSetManager                     atomSets_;
    StringOutputStream                      log_;
    LoggerBuilder                           builder_;
    std::unique_ptr<LoggerOwner>            logger_;
    std::unique_ptr<MetatomicForceProvider> provider_;
    std::vector<int>                        homeAtoms_;
};

//! Energy of the recorder model with energies per atom for two atoms \p r apart.
double twoAtomEnergy(double r)
{
    return 2 * (RecorderModel::c_atomEnergy + 0.5 * RecorderModel::c_spring * r * r);
}

/* The environment is searched at a repartition, with a 0.1 nm buffer beyond the 1 nm
 * interaction range. An atom 1.05 nm from the other rank's atom is in its environment,
 * and when it comes to 0.95 nm without a repartition, its new position is used.
 */
TEST(MetatomicForceProviderMpi, MovesTheEnvironmentBetweenRepartitions)
{
    GMX_MPI_TEST(RequireRankCount<2>);
    ASSERT_TRUE(registerRecorderPlugin());
    const MpiComm          mpiComm(MPI_COMM_WORLD);
    Steps                  steps(mpiComm, 2, R"(sample_kinds="atom_energy" interaction_range="1")");
    const std::vector<int> homeAtoms = { mpiComm.rank() };

    const std::vector<RVec> searched = { RVec(0.5, 0.5, 0.5), RVec(1.55, 0.5, 0.5) };
    steps.redistribute(searched, homeAtoms);
    const auto tolerance = relativeToleranceAsFloatingPoint(10, 1e-6);
    EXPECT_REAL_EQ_TOL(twoAtomEnergy(1.05), steps.energy(searched), tolerance);
    const std::vector<RVec> moved = { RVec(0.5, 0.5, 0.5), RVec(1.45, 0.5, 0.5) };
    EXPECT_REAL_EQ_TOL(twoAtomEnergy(0.95), steps.energy(moved), tolerance);
    EXPECT_THAT(steps.log(), Not(HasSubstr("changed by up to")));
}

/* An atom 1.5 nm from the other one is not in its environment. When it comes within
 * range without a repartition, the model misses it, and the next repartition notes it.
 */
TEST(MetatomicForceProviderMpi, NotesWhenAtomsMoveFurtherThanTheBuffer)
{
    GMX_MPI_TEST(RequireRankCount<2>);
    ASSERT_TRUE(registerRecorderPlugin());
    const MpiComm          mpiComm(MPI_COMM_WORLD);
    Steps                  steps(mpiComm, 2, R"(sample_kinds="atom_energy" interaction_range="1")");
    const std::vector<int> homeAtoms = { mpiComm.rank() };

    const std::vector<RVec> apart = { RVec(0.5, 0.5, 0.5), RVec(2.0, 0.5, 0.5) };
    steps.redistribute(apart, homeAtoms);
    const auto tolerance = relativeToleranceAsFloatingPoint(10, 1e-6);
    // each atom alone, without springs
    EXPECT_REAL_EQ_TOL(2 * RecorderModel::c_atomEnergy, steps.energy(apart), tolerance);
    const std::vector<RVec> close = { RVec(0.5, 0.5, 0.5), RVec(1.4, 0.5, 0.5) };
    EXPECT_REAL_EQ_TOL(2 * RecorderModel::c_atomEnergy, steps.energy(close), tolerance);
    EXPECT_THAT(steps.log(), Not(HasSubstr("changed by up to")));

    steps.redistribute(close, homeAtoms);
    EXPECT_REAL_EQ_TOL(twoAtomEnergy(0.9), steps.energy(close), tolerance);
    if (mpiComm.rank() == 0)
    {
        EXPECT_THAT(steps.log(), HasSubstr("changed by up to 1.200 nm"));
    }
}

} // namespace
} // namespace test
} // namespace gmx
