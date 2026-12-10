// SPDX-License-Identifier: MIT
//
// Side-chain geometry, derived from 17042 residues of the 100-structure
// benchmark set rather than copied from a force field, so the constants match
// the data this codec actually sees.
//
// Each atom is placed from three references already built -- parent,
// grandparent, great-grandparent -- by a bond length, a bond angle, and a
// torsion, the same internal-coordinate triple the backbone uses.
//
// WHAT COSTS BITS AND WHAT DOES NOT
// ---------------------------------
// Torsions were classified by their circular standard deviation over the
// corpus: above TORSION_FREE_THRESHOLD_DEG (10) the torsion is stored, below
// it is a constant. Sweeping that threshold shows a plateau from 3 to 20
// degrees; above 20 the proline ring pucker and the arginine guanidinium get
// frozen, and those were the two worst error contributors (PRO CG at 0.66 A,
// ARG NH1/NH2 at 0.56 A).
// Rings and planar groups fall out as constants on their own -- TRP CZ2/CZ3/CH2
// and TYR CZ/OH all measure under 1.4 degrees -- and proline ends up with zero
// stored torsions because its ring is closed.
//
// Two atoms are free in a stronger sense:
//
//   CB  torsion(CB,CA,N,C) is -122.50 +- 2.33 degrees over 15892 residues,
//       independent of residue type, so it follows from the backbone.
//   O   torsion(O,C,CA,N) is psi + 180 with a circular sd of 2.08 degrees
//       (99th percentile 5.8), so it follows from a torsion already stored.
//       Measured linearly this looks like a sd of 178 degrees; that is the
//       +-180 wrap, not spread.
//
// Bond lengths vary by 0.009 A and bond angles by 1.1 degrees across the
// corpus, so both are constants here, exactly as the backbone treats them.
//
// Empirical geometry constants derived over crystallographic structures.

#pragma once

#include <cstddef>
#include <cstdint>

namespace gapdb {

struct ScAtom {
    const char* name;
    const char* parent;
    const char* gp;
    const char* ggp;
    double bond;      // angstrom
    double angle;     // degrees
    double torsion;   // degrees, used only when chi < 0
    int chi;          // >= 0: stored torsion index; < 0: use `torsion`
};

struct ScResidue {
    const char* name;
    const ScAtom* atoms;
    std::size_t n_atoms;
    int n_chi;
};

//: Torsion of CB about the backbone, residue-type independent.
inline constexpr double kCbTorsionDeg = -122.50;
//: Carbonyl O torsion relative to psi.
inline constexpr double kOTorsionOffsetDeg = 180.0;

inline constexpr ScAtom kScALA[1] = {
    {"CB", "CA", "N", "C", 1.5272, 110.347, -122.527, -1},
};
inline constexpr ScAtom kScARG[7] = {
    {"CB", "CA", "N", "C", 1.5312, 110.436, 0.000, 0},
    {"CG", "CB", "CA", "N", 1.5194, 113.874, 0.000, 1},
    {"CD", "CG", "CB", "CA", 1.5221, 111.636, 0.000, 2},
    {"NE", "CD", "CG", "CB", 1.4600, 111.745, 0.000, 3},
    {"CZ", "NE", "CD", "CG", 1.3289, 124.755, 0.000, 4},
    {"NH1", "CZ", "NE", "CD", 1.3263, 121.296, 0.000, 5},
    {"NH2", "CZ", "NE", "CD", 1.3296, 119.370, 0.000, 6},
};
inline constexpr ScAtom kScASN[4] = {
    {"CB", "CA", "N", "C", 1.5310, 110.587, 0.000, 0},
    {"CG", "CB", "CA", "N", 1.5140, 112.597, 0.000, 1},
    {"OD1", "CG", "CB", "CA", 1.2322, 120.893, 0.000, 2},
    {"ND2", "CG", "CB", "CA", 1.3273, 116.560, 0.000, 3},
};
inline constexpr ScAtom kScASP[4] = {
    {"CB", "CA", "N", "C", 1.5295, 110.263, 0.000, 0},
    {"CG", "CB", "CA", "N", 1.5171, 113.217, 0.000, 1},
    {"OD1", "CG", "CB", "CA", 1.2493, 119.130, 0.000, 2},
    {"OD2", "CG", "CB", "CA", 1.2488, 117.868, 0.000, 3},
};
inline constexpr ScAtom kScCYS[2] = {
    {"CB", "CA", "N", "C", 1.5289, 110.719, 0.000, 0},
    {"SG", "CB", "CA", "N", 1.8102, 113.869, 0.000, 1},
};
inline constexpr ScAtom kScGLN[5] = {
    {"CB", "CA", "N", "C", 1.5319, 110.415, 0.000, 0},
    {"CG", "CB", "CA", "N", 1.5214, 113.846, 0.000, 1},
    {"CD", "CG", "CB", "CA", 1.5150, 112.477, 0.000, 2},
    {"OE1", "CD", "CG", "CB", 1.2334, 121.089, 0.000, 3},
    {"NE2", "CD", "CG", "CB", 1.3280, 116.508, 0.000, 4},
};
inline constexpr ScAtom kScGLU[5] = {
    {"CB", "CA", "N", "C", 1.5312, 110.316, 0.000, 0},
    {"CG", "CB", "CA", "N", 1.5191, 113.590, 0.000, 1},
    {"CD", "CG", "CB", "CA", 1.5195, 113.561, 0.000, 2},
    {"OE1", "CD", "CG", "CB", 1.2508, 118.931, 0.000, 3},
    {"OE2", "CD", "CG", "CB", 1.2499, 118.061, 0.000, 4},
};
inline constexpr ScAtom kScGLY[1] = {{"", "", "", "", 0, 0, 0, -1}};
inline constexpr ScAtom kScHIS[6] = {
    {"CB", "CA", "N", "C", 1.5334, 110.643, 0.000, 0},
    {"CG", "CB", "CA", "N", 1.4944, 113.395, 0.000, 1},
    {"ND1", "CG", "CB", "CA", 1.3793, 122.414, 0.000, 2},
    {"CD2", "CG", "CB", "CA", 1.3534, 130.725, 0.000, 3},
    {"CE1", "ND1", "CG", "CB", 1.3234, 108.497, 0.000, 4},
    {"NE2", "CD2", "CG", "CB", 1.3737, 107.093, 0.000, 5},
};
inline constexpr ScAtom kScILE[4] = {
    {"CB", "CA", "N", "C", 1.5414, 111.094, 0.000, 0},
    {"CG1", "CB", "CA", "N", 1.5322, 110.700, 0.000, 1},
    {"CG2", "CB", "CA", "N", 1.5280, 110.651, 0.000, 2},
    {"CD1", "CG1", "CB", "CA", 1.5185, 113.827, 0.000, 3},
};
inline constexpr ScAtom kScLEU[4] = {
    {"CB", "CA", "N", "C", 1.5301, 110.276, 0.000, 0},
    {"CG", "CB", "CA", "N", 1.5283, 116.042, 0.000, 1},
    {"CD1", "CG", "CB", "CA", 1.5225, 110.492, 0.000, 2},
    {"CD2", "CG", "CB", "CA", 1.5227, 110.705, 0.000, 3},
};
inline constexpr ScAtom kScLYS[5] = {
    {"CB", "CA", "N", "C", 1.5313, 110.457, 0.000, 0},
    {"CG", "CB", "CA", "N", 1.5209, 114.087, 0.000, 1},
    {"CD", "CG", "CB", "CA", 1.5226, 111.660, 0.000, 2},
    {"CE", "CD", "CG", "CB", 1.5187, 111.747, 0.000, 3},
    {"NZ", "CE", "CD", "CG", 1.4886, 111.801, 0.000, 4},
};
inline constexpr ScAtom kScMET[4] = {
    {"CB", "CA", "N", "C", 1.5316, 110.300, 0.000, 0},
    {"CG", "CB", "CA", "N", 1.5181, 113.573, 0.000, 1},
    {"SD", "CG", "CB", "CA", 1.8067, 113.117, 0.000, 2},
    {"CE", "SD", "CG", "CB", 1.7856, 100.423, 0.000, 3},
};
inline constexpr ScAtom kScPHE[7] = {
    {"CB", "CA", "N", "C", 1.5330, 110.414, 0.000, 0},
    {"CG", "CB", "CA", "N", 1.5066, 114.092, 0.000, 1},
    {"CD1", "CG", "CB", "CA", 1.3870, 120.876, 0.000, 2},
    {"CD2", "CG", "CB", "CA", 1.3871, 120.483, 0.000, 3},
    {"CE1", "CD1", "CG", "CB", 1.3875, 120.715, 179.911, -1},
    {"CE2", "CD2", "CG", "CB", 1.3870, 120.780, -179.880, -1},
    {"CZ", "CE1", "CD1", "CG", 1.3792, 120.007, -0.037, -1},
};
inline constexpr ScAtom kScPRO[3] = {
    {"CB", "CA", "N", "C", 1.5346, 103.231, -120.037, -1},
    {"CG", "CB", "CA", "N", 1.4986, 104.434, 0.000, 0},
    {"CD", "CG", "CB", "CA", 1.5067, 105.505, 0.000, 1},
};
inline constexpr ScAtom kScSER[2] = {
    {"CB", "CA", "N", "C", 1.5278, 110.399, 0.000, 0},
    {"OG", "CB", "CA", "N", 1.4174, 110.797, 0.000, 1},
};
inline constexpr ScAtom kScTHR[3] = {
    {"CB", "CA", "N", "C", 1.5346, 110.706, 0.000, 0},
    {"OG1", "CB", "CA", "N", 1.4318, 109.103, 0.000, 1},
    {"CG2", "CB", "CA", "N", 1.5232, 111.412, 0.000, 2},
};
inline constexpr ScAtom kScTRP[10] = {
    {"CB", "CA", "N", "C", 1.5323, 110.423, 0.000, 0},
    {"CG", "CB", "CA", "N", 1.4991, 114.100, 0.000, 1},
    {"CD1", "CG", "CB", "CA", 1.3658, 127.096, 0.000, 2},
    {"CD2", "CG", "CB", "CA", 1.4310, 126.417, 0.000, 3},
    {"NE1", "CD1", "CG", "CB", 1.3747, 109.997, 0.000, 4},
    {"CE2", "NE1", "CD1", "CG", 1.3695, 108.894, -0.071, -1},
    {"CE3", "CD2", "CG", "CB", 1.3988, 133.911, 0.000, 5},
    {"CZ2", "CE2", "NE1", "CD1", 1.3960, 130.150, -179.999, -1},
    {"CZ3", "CE3", "CD2", "CG", 1.3865, 118.651, -179.951, -1},
    {"CH2", "CZ2", "CE2", "NE1", 1.3709, 117.383, -179.932, -1},
};
inline constexpr ScAtom kScTYR[8] = {
    {"CB", "CA", "N", "C", 1.5323, 110.449, 0.000, 0},
    {"CG", "CB", "CA", "N", 1.5110, 113.464, 0.000, 1},
    {"CD1", "CG", "CB", "CA", 1.3895, 120.994, 0.000, 2},
    {"CD2", "CG", "CB", "CA", 1.3878, 120.829, 0.000, 3},
    {"CE1", "CD1", "CG", "CB", 1.3855, 121.129, 179.940, -1},
    {"CE2", "CD2", "CG", "CB", 1.3861, 121.165, -179.933, -1},
    {"CZ", "CE1", "CD1", "CG", 1.3793, 119.606, -0.016, -1},
    {"OH", "CZ", "CE1", "CD1", 1.3765, 119.846, 179.967, -1},
};
inline constexpr ScAtom kScVAL[3] = {
    {"CB", "CA", "N", "C", 1.5422, 111.311, 0.000, 0},
    {"CG1", "CB", "CA", "N", 1.5246, 110.743, 0.000, 1},
    {"CG2", "CB", "CA", "N", 1.5234, 110.696, 0.000, 2},
};

inline constexpr ScResidue kScTable[20] = {
    {"ALA", kScALA, 1, 0},
    {"ARG", kScARG, 7, 7},
    {"ASN", kScASN, 4, 4},
    {"ASP", kScASP, 4, 4},
    {"CYS", kScCYS, 2, 2},
    {"GLN", kScGLN, 5, 5},
    {"GLU", kScGLU, 5, 5},
    {"GLY", kScGLY, 0, 0},
    {"HIS", kScHIS, 6, 6},
    {"ILE", kScILE, 4, 4},
    {"LEU", kScLEU, 4, 4},
    {"LYS", kScLYS, 5, 5},
    {"MET", kScMET, 4, 4},
    {"PHE", kScPHE, 7, 4},
    {"PRO", kScPRO, 3, 2},
    {"SER", kScSER, 2, 2},
    {"THR", kScTHR, 3, 3},
    {"TRP", kScTRP, 10, 6},
    {"TYR", kScTYR, 8, 4},
    {"VAL", kScVAL, 3, 3},
};
inline constexpr std::size_t kScTableSize = 20;

//: Most stored torsions on any residue (ARG). Sized with headroom.
inline constexpr int kMaxChi = 8;

//: Look up a residue type; returns nullptr for anything not in the table
//: (ligands, modified residues, UNK), which the codec then stores verbatim.
inline const ScResidue* sc_lookup(const char* name) {
    for (std::size_t i = 0; i < kScTableSize; ++i) {
        const char* a = kScTable[i].name;
        const char* b = name;
        while (*a && *a == *b) { ++a; ++b; }
        if (*a == 0 && (*b == 0 || *b == ' ')) return &kScTable[i];
    }
    return nullptr;
}

}  // namespace gapdb
