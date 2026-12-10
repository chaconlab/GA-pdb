// SPDX-License-Identifier: MIT
//
// C++ structure I/O through gemmi (PDB, mmCIF, and .gz variants).
//
// Reads a chain into the exact flat layouts the spinor kernels, codecs and
// cost maps consume:
//   - backbone   : (3 * n_res, 3) row-major N, CA, C coordinates
//   - b_backbone : (3 * n_res)    B-factors / pLDDT for N, CA, C
//   - sidechains : gapdb::SideChains ordered to match kScTable
//
// Also converts back to a gemmi::Structure and writes PDB or mmCIF, so a
// C++ pipeline can read -> manipulate / compress / reconstruct -> write
// without leaving C++.

#pragma once

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <gemmi/mmread_gz.hpp>
#include <gemmi/modify.hpp>
#include <gemmi/polyheur.hpp>
#include <gemmi/to_cif.hpp>
#include <gemmi/to_mmcif.hpp>
#include <gemmi/to_pdb.hpp>

#include "gapdb/sidechain.hpp"

namespace gapdb {

struct Structure {
    std::vector<double> backbone;    // [3 * n_res * 3] row-major N, CA, C
    std::vector<double> b_backbone;  // [3 * n_res] B-factor or pLDDT per atom
    SideChains sidechains;           // side-chain coordinates in kScTable order
    std::vector<std::string> res_names;
    std::vector<int> res_ids;
    std::string chain;

    std::size_t n_res() const { return res_names.size(); }
    std::size_t n_atoms() const { return backbone.size() / 3; }

    std::size_t n_side_atoms() const {
        std::size_t cnt = 0;
        for (std::uint8_t p : sidechains.present) cnt += (p != 0);
        return cnt;
    }

    // Split row-major backbone coordinates into SoA vectors for to_internal(),
    // plane_normals() and cost_map().
    void split_backbone_soa(std::vector<double>& x, std::vector<double>& y,
                            std::vector<double>& z) const {
        const std::size_t n = n_atoms();
        x.resize(n);
        y.resize(n);
        z.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = backbone[3 * i + 0];
            y[i] = backbone[3 * i + 1];
            z[i] = backbone[3 * i + 2];
        }
    }
};

namespace detail {

inline const std::unordered_map<std::string, int>& sc_residue_index() {
    static const std::unordered_map<std::string, int> idx = [] {
        std::unordered_map<std::string, int> m;
        for (std::size_t i = 0; i < kScTableSize; ++i)
            m.emplace(kScTable[i].name, int(i));
        return m;
    }();
    return idx;
}

inline int sc_atom_slot(int rtype, const std::string& name) {
    if (rtype < 0 || std::size_t(rtype) >= kScTableSize) return -1;
    const ScResidue& rt = kScTable[rtype];
    for (std::size_t k = 0; k < rt.n_atoms; ++k)
        if (name == rt.atoms[k].name) return int(k);
    return -1;
}

inline gemmi::Element infer_protein_element(const char* atom_name) {
    if (!atom_name || !atom_name[0]) return gemmi::El::C;
    const char c = char(std::toupper(static_cast<unsigned char>(atom_name[0])));
    switch (c) {
        case 'N': return gemmi::El::N;
        case 'O': return gemmi::El::O;
        case 'S': return gemmi::El::S;
        case 'H': return gemmi::El::H;
        case 'P': return gemmi::El::P;
        default:  return gemmi::El::C;
    }
}

}  // namespace detail

// Extract one chain (first chain when `chain` is empty) from a gemmi::Structure,
// keeping residues with a complete N/CA/C triplet. Mirrors python/gapdb/structure.py.
inline Structure from_gemmi(gemmi::Structure st, const std::string& chain = "") {
    gemmi::setup_entities(st);
    gemmi::remove_alternative_conformations(st);
    gemmi::remove_ligands_and_waters(st);
    gemmi::remove_hydrogens(st);
    if (st.models.empty())
        throw std::runtime_error("from_gemmi: structure has no models");

    const gemmi::Chain* target = nullptr;
    for (const gemmi::Chain& ch : st.models[0].chains) {
        if (chain.empty() || ch.name == chain) {
            target = &ch;
            break;
        }
    }
    if (!target)
        throw std::runtime_error("from_gemmi: chain not found: " + chain);

    const auto& rindex = detail::sc_residue_index();

    Structure out;
    out.chain = target->name;

    std::vector<int> sc_types;
    std::vector<double> sc_xyz;
    std::vector<std::uint8_t> sc_present;

    for (const gemmi::Residue& res : target->residues) {
        const gemmi::Atom* aN = res.find_atom("N", '*');
        const gemmi::Atom* aCA = res.find_atom("CA", '*');
        const gemmi::Atom* aC = res.find_atom("C", '*');
        if (!aN || !aCA || !aC) continue;

        const gemmi::Atom* bb[3] = {aN, aCA, aC};
        for (int k = 0; k < 3; ++k) {
            out.backbone.push_back(bb[k]->pos.x);
            out.backbone.push_back(bb[k]->pos.y);
            out.backbone.push_back(bb[k]->pos.z);
            out.b_backbone.push_back(double(bb[k]->b_iso));
        }
        out.res_names.push_back(res.name);
        out.res_ids.push_back(res.seqid.num.has_value() ? res.seqid.num.value : 0);

        const auto it = rindex.find(res.name);
        const int rtype = (it != rindex.end()) ? it->second : -1;
        sc_types.push_back(rtype);

        const std::size_t base_xyz = sc_xyz.size();
        const std::size_t base_p = sc_present.size();
        sc_xyz.resize(base_xyz + kMaxSideAtoms * 3, 0.0);
        sc_present.resize(base_p + kMaxSideAtoms, 0);

        if (rtype >= 0) {
            for (const gemmi::Atom& a : res.atoms) {
                const int slot = detail::sc_atom_slot(rtype, a.name);
                if (slot >= 0) {
                    sc_xyz[base_xyz + 3 * std::size_t(slot) + 0] = a.pos.x;
                    sc_xyz[base_xyz + 3 * std::size_t(slot) + 1] = a.pos.y;
                    sc_xyz[base_xyz + 3 * std::size_t(slot) + 2] = a.pos.z;
                    sc_present[base_p + std::size_t(slot)] = 1;
                }
            }
        }
    }

    if (out.backbone.empty())
        throw std::runtime_error("from_gemmi: chain " + target->name +
                                 " has no complete residues");

    out.sidechains.type = std::move(sc_types);
    out.sidechains.xyz = std::move(sc_xyz);
    out.sidechains.present = std::move(sc_present);
    return out;
}

// Read a PDB, mmCIF, .pdb.gz, or .cif.gz file through gemmi.
inline Structure read_structure(const std::string& path,
                                const std::string& chain = "") {
    return from_gemmi(gemmi::read_structure_gz(path), chain);
}

// Convert a gapdb::Structure back into a gemmi::Structure for export to PDB or
// mmCIF. Includes backbone N/CA/C (with B-factors when provided) and any
// present side-chain atoms.
inline gemmi::Structure to_gemmi(const Structure& s,
                                 const std::string& name = "gapdb") {
    const std::size_t nr = s.n_res();
    if (s.backbone.size() != 9 * nr)
        throw std::invalid_argument("to_gemmi: backbone length mismatch");

    gemmi::Structure st;
    st.name = name;
    gemmi::Model model(1);
    gemmi::Chain ch(s.chain.empty() ? "A" : s.chain);

    const bool has_b = s.b_backbone.size() == 3 * nr;
    const bool has_sc = s.sidechains.n_res() == nr &&
                        s.sidechains.xyz.size() == nr * kMaxSideAtoms * 3 &&
                        s.sidechains.present.size() == nr * kMaxSideAtoms;

    static const char* kBBNames[3] = {"N", "CA", "C"};
    static const gemmi::El kBBEl[3] = {gemmi::El::N, gemmi::El::C, gemmi::El::C};

    int serial = 1;
    for (std::size_t r = 0; r < nr; ++r) {
        gemmi::Residue res;
        res.name = s.res_names[r];
        res.seqid = gemmi::SeqId(r < s.res_ids.size() ? s.res_ids[r] : int(r + 1),
                                 ' ');
        res.entity_type = gemmi::EntityType::Polymer;

        for (int k = 0; k < 3; ++k) {
            gemmi::Atom a;
            a.name = kBBNames[k];
            a.element = kBBEl[k];
            a.serial = serial++;
            a.occ = 1.0f;
            a.b_iso = has_b ? float(s.b_backbone[3 * r + k]) : 0.0f;
            const std::size_t off = 3 * (3 * r + k);
            a.pos = gemmi::Position(s.backbone[off], s.backbone[off + 1],
                                    s.backbone[off + 2]);
            res.atoms.push_back(a);
        }

        if (has_sc) {
            const int rtype = s.sidechains.type[r];
            if (rtype >= 0 && std::size_t(rtype) < kScTableSize) {
                const ScResidue& rt = kScTable[rtype];
                for (std::size_t k = 0; k < rt.n_atoms; ++k) {
                    if (!s.sidechains.present[r * kMaxSideAtoms + k]) continue;
                    const std::size_t off = 3 * (r * kMaxSideAtoms + k);
                    gemmi::Atom a;
                    a.name = rt.atoms[k].name;
                    a.element = detail::infer_protein_element(rt.atoms[k].name);
                    a.serial = serial++;
                    a.occ = 1.0f;
                    a.b_iso = has_b ? float(s.b_backbone[3 * r + 1]) : 0.0f;
                    a.pos = gemmi::Position(s.sidechains.xyz[off],
                                            s.sidechains.xyz[off + 1],
                                            s.sidechains.xyz[off + 2]);
                    res.atoms.push_back(a);
                }
            }
        }
        ch.residues.push_back(std::move(res));
    }

    model.chains.push_back(std::move(ch));
    st.models.push_back(std::move(model));
    gemmi::setup_entities(st);
    return st;
}

inline void write_pdb(const Structure& s, const std::string& path,
                      const std::string& name = "gapdb") {
    std::ofstream os(path);
    if (!os) throw std::runtime_error("write_pdb: cannot open " + path);
    gemmi::write_pdb(to_gemmi(s, name), os);
}

inline void write_mmcif(const Structure& s, const std::string& path,
                        const std::string& name = "gapdb") {
    std::ofstream os(path);
    if (!os) throw std::runtime_error("write_mmcif: cannot open " + path);
    const gemmi::cif::Document doc = gemmi::make_mmcif_document(to_gemmi(s, name));
    gemmi::cif::write_cif_to_stream(os, doc);
}

}  // namespace gapdb
