// SPDX-License-Identifier: MIT
//
// Python bindings for the spinor backbone kernel.
//
// Arrays follow the index convention of backbone.hpp: slot 0 of bond/val/dih
// is unused, so an n-atom chain takes length-n arrays. Coordinates are
// exposed as (n, 3) to match what structure-handling code expects, even
// though the kernel works on SoA internally.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <stdexcept>
#include <optional>
#include <string>
#include <vector>

#include "gapdb/backbone.hpp"
#include "gapdb/codec.hpp"
#include "gapdb/bfactor.hpp"
#include "gapdb/sidechain.hpp"
#include "gapdb/internal.hpp"

namespace nb = nanobind;
using namespace gapdb;
using T = double;

namespace {

using InArr = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using In2D = nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using OutXYZ = nb::ndarray<nb::numpy, T, nb::shape<-1, 3>>;
using OutXYZB = nb::ndarray<nb::numpy, T, nb::shape<-1, -1, 3>>;
using Out1D = nb::ndarray<nb::numpy, T, nb::ndim<1>>;

// Hand ownership of a heap buffer to numpy.
template <class Shape, class... Dims>
auto own(T* data, Dims... dims) {
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return Shape(data, {static_cast<std::size_t>(dims)...}, owner);
}

void check_same(std::size_t a, std::size_t b, const char* what) {
    if (a != b)
        throw std::invalid_argument(std::string(what) + ": length mismatch (" +
                                    std::to_string(a) + " vs " +
                                    std::to_string(b) + ")");
}

ICChain<T> chain_from(const InArr& bond, const InArr& val, const InArr& dih) {
    const std::size_t n = bond.shape(0);
    check_same(n, val.shape(0), "val");
    check_same(n, dih.shape(0), "dih");
    ICChain<T> ic;
    ic.bond.assign(bond.data(), bond.data() + n);
    ic.val.assign(val.data(), val.data() + n);
    ic.dih.assign(dih.data(), dih.data() + n);
    return ic;
}

// Interleave SoA into the (n, 3) layout numpy callers expect.
void pack(const std::vector<T>& x, const std::vector<T>& y,
          const std::vector<T>& z, T* out) {
    const std::size_t n = x.size();
    for (std::size_t i = 0; i < n; ++i) {
        out[3 * i + 0] = x[i];
        out[3 * i + 1] = y[i];
        out[3 * i + 2] = z[i];
    }
}

OutXYZ to_cartesian(InArr bond, InArr val, InArr dih, const std::string& direction,
                    std::size_t renorm_stride) {
    ICChain<T> ic = chain_from(bond, val, dih);
    const std::size_t n = ic.n_atoms();

    bool reverse_order = false;
    if (direction == "c2n") {
        ic = reverse_ic(ic);
        reverse_order = true;
    } else if (direction != "n2c") {
        throw std::invalid_argument("direction must be 'n2c' or 'c2n'");
    }

    T* out = new T[n * 3];
    {
        nb::gil_scoped_release release;
        ICPrepared<T> p;
        prepare(ic, p);
        std::vector<T> x(n), y(n), z(n);
        build_n2c(p, x.data(), y.data(), z.data(), T(0), T(0), T(0),
                  renorm_stride);
        if (reverse_order) {
            // The c2n build emerges C-terminus first; restore N->C order so
            // the caller always gets atoms in sequence order.
            std::reverse(x.begin(), x.end());
            std::reverse(y.begin(), y.end());
            std::reverse(z.begin(), z.end());
        }
        pack(x, y, z, out);
    }
    return own<OutXYZ>(out, n, 3);
}

OutXYZB to_cartesian_batch(InArr bond, InArr val, In2D dih,
                           std::size_t renorm_stride) {
    const std::size_t nb_conf = dih.shape(0), n = dih.shape(1);
    check_same(n, bond.shape(0), "bond");
    check_same(n, val.shape(0), "val");

    T* out = new T[nb_conf * n * 3];
    const T* dptr = dih.data();
    std::vector<T> bv(bond.data(), bond.data() + n);
    std::vector<T> vv(val.data(), val.data() + n);
    {
        nb::gil_scoped_release release;
        // Bond lengths and valence angles are shared across the batch, so
        // their trigonometry is done once for all conformations.
        ICPrepared<T> p;
        prepare_bond(bv, p);
        prepare_half(vv, p.rval);
        p.rdih.resize(n);
        std::vector<T> x(n), y(n), z(n);
        for (std::size_t b = 0; b < nb_conf; ++b) {
            const T* d = dptr + b * n;
            for (std::size_t i = 0; i < n; ++i) {
                const T h = T(0.5) * d[i];
                p.rdih[i] = {std::cos(h), std::sin(h)};
            }
            build_n2c(p, x.data(), y.data(), z.data(), T(0), T(0), T(0),
                      renorm_stride);
            pack(x, y, z, out + b * n * 3);
        }
    }
    return own<OutXYZB>(out, nb_conf, n, 3);
}

nb::tuple to_internal_py(In2D xyz) {
    const std::size_t n = xyz.shape(0);
    if (xyz.shape(1) != 3)
        throw std::invalid_argument("coordinates must be (n, 3)");

    T* bo = new T[n];
    T* vo = new T[n];
    T* dio = new T[n];
    {
        nb::gil_scoped_release release;
        std::vector<T> x(n), y(n), z(n);
        const T* p = xyz.data();
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = p[3 * i + 0];
            y[i] = p[3 * i + 1];
            z[i] = p[3 * i + 2];
        }
        ICChain<T> ic;
        to_internal(x.data(), y.data(), z.data(), n, ic);
        std::memcpy(bo, ic.bond.data(), n * sizeof(T));
        std::memcpy(vo, ic.val.data(), n * sizeof(T));
        std::memcpy(dio, ic.dih.data(), n * sizeof(T));
    }
    return nb::make_tuple(own<Out1D>(bo, n), own<Out1D>(vo, n),
                          own<Out1D>(dio, n));
}

nb::tuple reverse_ic_py(InArr bond, InArr val, InArr dih) {
    ICChain<T> r = reverse_ic(chain_from(bond, val, dih));
    const std::size_t n = r.n_atoms();
    T* bo = new T[n];
    T* vo = new T[n];
    T* dio = new T[n];
    std::memcpy(bo, r.bond.data(), n * sizeof(T));
    std::memcpy(vo, r.val.data(), n * sizeof(T));
    std::memcpy(dio, r.dih.data(), n * sizeof(T));
    return nb::make_tuple(own<Out1D>(bo, n), own<Out1D>(vo, n),
                          own<Out1D>(dio, n));
}

nb::object compress(In2D xyz, unsigned t_bits, unsigned v_bits,
                   unsigned delta_stride, unsigned abs_stride,
                   unsigned delta_bits, bool bidirectional, bool exact,
                   double grid, bool entropy, bool optimize_dihedrals,
                   bool return_decoded) {
    if (xyz.shape(1) != 3)
        throw std::invalid_argument("coordinates must be (n, 3)");
    CodecParams p;
    p.t_bits = t_bits;
    p.v_bits = v_bits;
    p.delta_stride = delta_stride;
    p.abs_stride = abs_stride;
    p.delta_bits = delta_bits;
    p.bidirectional = bidirectional;
    p.exact = exact;
    p.abs_quantum = grid;
    p.entropy = entropy;
    p.optimize_dihedrals = optimize_dihedrals;
    std::vector<std::uint8_t> blob;
    std::vector<T> dec;
    const T* data = xyz.data();
    const std::size_t n = xyz.shape(0);
    {
        nb::gil_scoped_release release;
        blob = encode(data, n, p, nullptr, return_decoded ? &dec : nullptr);
    }
    nb::bytes b(reinterpret_cast<const char*>(blob.data()), blob.size());
    if (!return_decoded) return nb::object(std::move(b));
    T* out = new T[n * 3];
    std::memcpy(out, dec.data(), n * 3 * sizeof(T));
    return nb::make_tuple(std::move(b), own<OutXYZ>(out, n, 3));
}

using OptU = std::optional<unsigned>;

nb::object compress_ca(In2D xyz, bool compact, bool exact, double grid,
                       bool optimize_dihedrals, OptU delta_stride, OptU t_bits,
                       OptU v_bits, OptU b_bits, unsigned abs_stride,
                       OptU delta_bits, bool bidirectional, bool entropy,
                       bool return_decoded) {
    if (xyz.shape(1) != 3)
        throw std::invalid_argument("coordinates must be (n, 3)");
    CodecParams p = compact ? ca_compact_params() : ca_params();
    auto set = [](const OptU& o, unsigned& f) { if (o) f = *o; };
    set(delta_stride, p.delta_stride);
    set(t_bits, p.t_bits);
    set(v_bits, p.v_bits);
    set(b_bits, p.b_bits);
    set(delta_bits, p.delta_bits);
    p.abs_stride = abs_stride;
    p.bidirectional = bidirectional;
    p.exact = exact;
    p.abs_quantum = grid;
    p.entropy = entropy;
    p.optimize_dihedrals = optimize_dihedrals;
    std::vector<std::uint8_t> blob;
    std::vector<T> dec;
    const T* data = xyz.data();
    const std::size_t n = xyz.shape(0);
    {
        nb::gil_scoped_release release;
        blob = encode_ca(data, n, p, nullptr, return_decoded ? &dec : nullptr);
    }
    nb::bytes b(reinterpret_cast<const char*>(blob.data()), blob.size());
    if (!return_decoded) return nb::object(std::move(b));
    T* out = new T[n * 3];
    std::memcpy(out, dec.data(), n * 3 * sizeof(T));
    return nb::make_tuple(std::move(b), own<OutXYZ>(out, n, 3));
}

bool is_ca_blob_py(nb::bytes blob) {
    return is_ca_blob(reinterpret_cast<const std::uint8_t*>(blob.c_str()),
                      blob.size());
}

OutXYZ decompress(nb::bytes blob, unsigned n_threads) {
    std::vector<T> xyz;
    const auto* p = reinterpret_cast<const std::uint8_t*>(blob.c_str());
    const std::size_t size = blob.size();
    {
        nb::gil_scoped_release release;
        xyz = decode(p, size, nullptr, n_threads);
    }
    const std::size_t n = xyz.size() / 3;
    T* out = new T[n * 3];
    std::memcpy(out, xyz.data(), n * 3 * sizeof(T));
    return own<OutXYZ>(out, n, 3);
}

using InU8 = nb::ndarray<const std::uint8_t, nb::ndim<2>, nb::c_contig,
                        nb::device::cpu>;
using In3D = nb::ndarray<const T, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using OutSC = nb::ndarray<nb::numpy, T, nb::shape<-1, -1, 3>>;
using OutMask = nb::ndarray<nb::numpy, std::uint8_t, nb::shape<-1, -1>>;
using OutI32 = nb::ndarray<nb::numpy, std::int32_t, nb::ndim<1>>;

// The side-chain atom table, so Python builds its arrays in exactly the order
// the codec expects rather than keeping a second copy that can drift.
std::vector<std::pair<std::string, std::vector<std::string>>> sidechain_table() {
    std::vector<std::pair<std::string, std::vector<std::string>>> out;
    for (std::size_t i = 0; i < kScTableSize; ++i) {
        const ScResidue& r = kScTable[i];
        std::vector<std::string> names;
        for (std::size_t k = 0; k < r.n_atoms; ++k)
            names.emplace_back(r.atoms[k].name);
        out.emplace_back(std::string(r.name), std::move(names));
    }
    return out;
}

SideChains sc_from_numpy(const std::vector<int>& types, In3D xyz, InU8 present) {
    SideChains sc;
    const std::size_t nres = types.size();
    if (xyz.shape(0) != nres || present.shape(0) != nres)
        throw std::invalid_argument("side chains: residue count mismatch");
    if (xyz.shape(1) != kMaxSideAtoms || present.shape(1) != kMaxSideAtoms)
        throw std::invalid_argument("side chains: second axis must be 10");
    sc.resize(nres);
    sc.type = types;
    std::memcpy(sc.xyz.data(), xyz.data(), sc.xyz.size() * sizeof(T));
    std::memcpy(sc.present.data(), present.data(), sc.present.size());
    return sc;
}

nb::bytes compress_sidechains(In2D bb, const std::vector<int>& types, In3D xyz,
                              InU8 present, unsigned chi_bits,
                              unsigned angle_bits, unsigned bond_bits,
                              bool exact, double grid,
                              std::optional<In2D> backbone_decoded,
                              bool optimize) {
    if (bb.shape(1) != 3) throw std::invalid_argument("backbone must be (n, 3)");
    SideChains sc = sc_from_numpy(types, xyz, present);
    const T* bbp = bb.data();
    // Exact mode measures its residual against what the DECODER will build, so
    // pass the reconstructed backbone when the backbone is compressed too.
    const T* bbd = backbone_decoded ? backbone_decoded->data() : nullptr;
    if (backbone_decoded && backbone_decoded->shape(0) != bb.shape(0))
        throw std::invalid_argument("backbone_decoded: atom count mismatch");
    std::vector<std::uint8_t> blob;
    {
        nb::gil_scoped_release release;
        blob = encode_sidechains(bbp, sc, chi_bits, nullptr, angle_bits,
                                 bond_bits, exact, grid, bbd, optimize);
    }
    return nb::bytes(reinterpret_cast<const char*>(blob.data()), blob.size());
}

nb::tuple decompress_sidechains(nb::bytes blob, In2D bb) {
    if (bb.shape(1) != 3) throw std::invalid_argument("backbone must be (n, 3)");
    const auto* p = reinterpret_cast<const std::uint8_t*>(blob.c_str());
    const std::size_t size = blob.size();
    const T* bbp = bb.data();
    SideChains sc;
    {
        nb::gil_scoped_release release;
        sc = decode_sidechains(p, size, bbp);
    }
    const std::size_t nres = sc.n_res();
    auto* ty = new std::int32_t[nres];
    for (std::size_t i = 0; i < nres; ++i) ty[i] = sc.type[i];
    auto* xs = new T[nres * kMaxSideAtoms * 3];
    std::memcpy(xs, sc.xyz.data(), nres * kMaxSideAtoms * 3 * sizeof(T));
    auto* pr = new std::uint8_t[nres * kMaxSideAtoms];
    std::memcpy(pr, sc.present.data(), nres * kMaxSideAtoms);

    nb::capsule c1(ty, [](void* q) noexcept { delete[] (std::int32_t*)q; });
    nb::capsule c2(xs, [](void* q) noexcept { delete[] (T*)q; });
    nb::capsule c3(pr, [](void* q) noexcept { delete[] (std::uint8_t*)q; });
    return nb::make_tuple(
        OutI32(ty, {nres}, c1),
        OutSC(xs, {nres, kMaxSideAtoms, 3}, c2),
        OutMask(pr, {nres, kMaxSideAtoms}, c3));
}

using InB = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

nb::bytes compress_bfactors(InB b, double quantum) {
    const T* p = b.data();
    const std::size_t n = b.shape(0);
    std::vector<std::uint8_t> blob;
    {
        nb::gil_scoped_release release;
        blob = encode_bfactors(p, n, quantum);
    }
    return nb::bytes(reinterpret_cast<const char*>(blob.data()), blob.size());
}

Out1D decompress_bfactors(nb::bytes blob) {
    std::vector<T> v;
    const auto* p = reinterpret_cast<const std::uint8_t*>(blob.c_str());
    const std::size_t size = blob.size();
    {
        nb::gil_scoped_release release;
        v = decode_bfactors(p, size);
    }
    T* out = new T[v.size() ? v.size() : 1];
    std::memcpy(out, v.data(), v.size() * sizeof(T));
    return own<Out1D>(out, v.size());
}

}  // namespace

NB_MODULE(_core, m) {
    m.doc() = "Spinor backbone kernel (Chys & Chacon, JCC 2012).";

    m.def("to_cartesian", &to_cartesian, nb::arg("bond"), nb::arg("val"),
          nb::arg("dih"), nb::arg("direction") = "n2c",
          nb::arg("renorm_stride") = 0,
          R"doc(Build Cartesian coordinates from internal coordinates.

Arrays are indexed so that slot 0 is unused: bond[i] joins atom i-1 to atom i,
val[i] is pi minus the valence angle at atom i-1, and dih[i] is the torsion
about bond i-1.

direction 'c2n' walks the chain from the C-terminus instead, via the index
remap in backbone.hpp; atoms are still returned in N->C sequence order. The
two directions are congruent, not identical: each build sets its own lab
frame, so superimpose before comparing coordinates.

renorm_stride renormalises the accumulated spinor every that many steps. 0
disables it, which is correct in double precision at any chain length tested.
)doc");

    m.def("to_cartesian_batch", &to_cartesian_batch, nb::arg("bond"),
          nb::arg("val"), nb::arg("dih"), nb::arg("renorm_stride") = 0,
          "Build a batch of conformations sharing one covalent geometry.\n\n"
          "dih is (B, n); returns (B, n, 3). Bond lengths and valence angles\n"
          "are prepared once for the whole batch.");

    m.def("to_internal", &to_internal_py, nb::arg("xyz"),
          "Recover (bond, val, dih) from (n, 3) coordinates.");

    m.def("reverse_ic", &reverse_ic_py, nb::arg("bond"), nb::arg("val"),
          nb::arg("dih"),
          "Remap internal coordinates for a C-terminus-first traversal.");

    m.def("compress", &compress, nb::arg("xyz"), nb::arg("t_bits") = 11,
          nb::arg("v_bits") = 10, nb::arg("delta_stride") = 10,
          nb::arg("abs_stride") = 200, nb::arg("delta_bits") = 10,
          nb::arg("bidirectional") = true, nb::arg("exact") = false,
          nb::arg("grid") = 0.001, nb::arg("entropy") = true,
          nb::arg("optimize_dihedrals") = false,
          nb::arg("return_decoded") = false,
          R"doc(Compress a backbone given as (n, 3) N/CA/C coordinates.

Anchoring is hybrid: absolute anchors every abs_stride residues act as
random-access reentry points, and cheaper delta anchors every delta_stride
carry the accuracy in between. Chain breaks always force an absolute anchor.

exact=True appends a residual that reproduces the input exactly on the grid
given by `grid`, rather than approximately. That grid must match the source
file's real precision: a PDB file stores 3 decimals (0.001 A, the default) but
mmCIF stores 4 (pass grid=0.0001). Compressing an mmCIF against the 0.001
grid is not wrong, but it is lossy at the 0.0005 A level and "exact" would
then be a misnomer -- every coordinate ending in .XXX5 sits exactly on a
rounding tie.

return_decoded=True returns (blob, xyz) instead, where xyz is exactly what
decompress(blob) gives, computed by the encoder at the cost of one block pass
instead of a full decode -- pass it as backbone_decoded to
compress_sidechains.
)doc");

    m.def("compress_ca", &compress_ca, nb::arg("xyz"),
          nb::arg("compact") = false, nb::arg("exact") = false,
          nb::arg("grid") = 0.001, nb::arg("optimize_dihedrals") = false,
          nb::arg("delta_stride") = nb::none(), nb::arg("t_bits") = nb::none(),
          nb::arg("v_bits") = nb::none(), nb::arg("b_bits") = nb::none(),
          nb::arg("abs_stride") = 200, nb::arg("delta_bits") = nb::none(),
          nb::arg("bidirectional") = true, nb::arg("entropy") = true,
          nb::arg("return_decoded") = false,
          R"doc(Compress a C-alpha trace given as (n_res, 3) CA coordinates.

The trace is a chain of virtual CA-CA bonds: per residue a virtual bond
(b_bits over 2.6-4.3 A, so cis peptides stay exact), a virtual bond angle and
the CA pseudo-dihedral CA(i-3)-CA(i-2)-CA(i-1)-CA(i), on the same hybrid
anchoring as compress(). A CA-CA distance outside 2.6-4.3 A is a chain break.

Defaults are tuned for stride 30 (t_bits 12, v_bits 10, b_bits 7, 7-bit
delta anchors): ~3.65 B/res at 0.016 A CA RMSD with optimize_dihedrals=True.
compact=True takes t_bits 11, v_bits 9, b_bits 6 (~3.3 B/res, 0.025 A);
any width or stride given explicitly overrides either preset. exact=True
appends a Rice-coded residual reproducing the input on `grid` (see compress).

decompress(blob) returns the (n_res, 3) trace; is_ca_blob(blob) tells a CA
blob from a backbone one.
)doc");

    m.def("is_ca_blob", &is_ca_blob_py, nb::arg("blob"),
          "True for a compress_ca() blob, False for a compress() backbone.");

    m.def("decompress", &decompress, nb::arg("blob"), nb::arg("n_threads") = 1,
          "Decompress to (n, 3) coordinates: N/CA/C atoms for a compress()\n"
          "blob, one CA per residue for a compress_ca() one.\n\n"
          "Blocks are independent once the anchors are decoded, so n_threads\n"
          "splits that pass; 0 uses hardware_concurrency(). The anchor pass is\n"
          "sequential by construction, since a delta anchor corrects what the\n"
          "previous block predicts.");

    m.def("compress_bfactors", &compress_bfactors, nb::arg("b"),
          nb::arg("quantum") = 0.1,
          R"doc(Compress B-factors or pLDDT.

Both live in the same column and compress the same way: they vary smoothly
along a chain, so the stream is one absolute value followed by deltas. At
matched resolution that is 0.71 B/residue against the 1.00 of a flat byte.

`quantum` is the resolution in B-factor units. A PDB writes two decimals, but
a B of 17.80 against 17.85 is noise and pLDDT is a percentage, so 0.1 is the
default; pass 0.01 to be exact against the file, which costs about 2 B/res
more.
)doc");

    m.def("decompress_bfactors", &decompress_bfactors, nb::arg("blob"),
          "Decompress B-factors or pLDDT.");

    m.def("sidechain_table", &sidechain_table,
          "Residue types and their side-chain atom names, in codec order.");

    m.def("compress_sidechains", &compress_sidechains, nb::arg("backbone"),
          nb::arg("types"), nb::arg("xyz"), nb::arg("present"),
          nb::arg("chi_bits") = 9, nb::arg("angle_bits") = 6,
          nb::arg("bond_bits") = 0, nb::arg("exact") = false,
          nb::arg("grid") = 0.001,
          nb::arg("backbone_decoded") = nb::none(),
          nb::arg("optimize") = false,
          R"doc(Compress side chains against a backbone.

Only free torsions cost bits. Bond lengths are constants measured from the
corpus; CB follows from the backbone and the carbonyl O from psi. Residues
absent from the table are skipped.

angle_bits stores each bond angle's deviation from its table mean, which is
worth it: with angles constant, side-chain RMSD floors at 0.134 A however many
torsion bits are spent, because a 1.1 degree angle error displaces the next
atom by ~0.03 A and that compounds along the chain. Six bits takes it to
0.041 A for about 2 B/res. bond_bits does the same for bond lengths and buys
much less (0.041 to 0.026 A for another 1.9 B/res), so it is off by default.

`types` indexes sidechain_table(); -1 means unknown. `xyz` is
(n_res, 10, 3) and `present` is (n_res, 10), both in table atom order.
)doc");

    m.def("decompress_sidechains", &decompress_sidechains, nb::arg("blob"),
          nb::arg("backbone"),
          "Rebuild side chains onto a backbone. Returns (types, xyz, present).");
}
