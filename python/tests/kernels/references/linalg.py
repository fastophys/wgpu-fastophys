"""
The references and the views of the kernels of the matrix products, the QR factorization and the eigendecomposition
(core/_gemm.py, core/_linalg.py, core/_spmv.py), of the kernels of the figures of the docs, and of the probes of the
tuner (tuning.py) and of the subgroup size.
"""

import numpy as np
import scipy.sparse

from references.common import KernelInputs, Reference, View

# the float32 epsilon of the threshold of the rotations of jacobi_eigh.wgsl
EPS = float(np.finfo(np.float32).eps)
# the rows of a block of jacobi_eigh.wgsl, and of the submatrix of a pair of blocks
BLOCK_ROWS = 32
PAIR_ROWS = 2 * BLOCK_ROWS
# the rows of a panel of qr.wgsl
PANEL_ROWS = 8
# the invocations of a workgroup of hardware_probes.wgsl
PROBE_WORKGROUP = 256


def get_gemm_params(inputs: KernelInputs) -> dict[str, int]:
    """the fields of the uniform Params of gemm_nt.wgsl"""
    names = ("M", "N", "K", "lda", "ldb", "ldc", "k_per_split", "n_splits", "m_fastest", "first_split")
    return dict(zip(names, (int(word) for word in inputs.before["params"])))


def compute_gram(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """X_s X_s^T of the columns X_s of each split of X [n_rows, n_cols], one split per workgroup"""
    n_rows, n_cols = inputs.constants["n_rows"], inputs.constants["n_cols"]
    cols_per_split = inputs.constants["cols_per_split"]
    x = inputs.before["x"][: n_rows * n_cols].reshape(n_rows, n_cols).astype(np.float64)
    out = inputs.before["out"].copy()
    for split in range(inputs.grid[0]):
        columns = x[:, split * cols_per_split : (split + 1) * cols_per_split]
        out[split * n_rows * n_rows : (split + 1) * n_rows * n_rows] = (columns @ columns.T).ravel()
    return {"out": out}


def compute_gemm_nt(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    the partial products A_s B_s^T over the columns of the splits of the dispatch, workgroup z for split first_split +
    z, into out[z]; with accumulate after the first split, added to out
    """
    params = get_gemm_params(inputs)
    m, n, k = params["M"], params["N"], params["K"]
    a = inputs.before["a"][: m * params["lda"]].reshape(m, params["lda"])[:, :k].astype(np.float64)
    b = inputs.before["b"][: n * params["ldb"]].reshape(n, params["ldb"])[:, :k].astype(np.float64)
    out = inputs.before["out"].copy()
    ldc = params["ldc"]
    for z in range(inputs.grid[2]):
        first = (params["first_split"] + z) * params["k_per_split"]
        columns = slice(first, min(k, first + params["k_per_split"]))
        product = a[:, columns] @ b[:, columns].T
        rows = out[z * m * ldc : (z + 1) * m * ldc].reshape(m, ldc)
        if inputs.constants["accumulate"] and params["first_split"] > 0:
            product += rows[:, :n]
        rows[:, :n] = product
    return {"out": out}


def compute_gemm_nt_reduce(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """the sum of the n_splits partial products of out [n_splits, M, ldc], which it leaves as they are"""
    params = get_gemm_params(inputs)
    m, n, ldc, n_splits = params["M"], params["N"], params["ldc"], params["n_splits"]
    partials = inputs.before["out"][: n_splits * m * ldc].reshape(n_splits, m, ldc).astype(np.float64)
    result = inputs.before["result"].copy()
    result[: m * ldc].reshape(m, ldc)[:, :n] = partials[:, :, :n].sum(axis=0)
    return {"out": inputs.before["out"], "result": result}


def compute_gemm_nn(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """A B, A [M, K] and B [K, N]"""
    m, n, k = (int(word) for word in inputs.before["params"][:3])
    a = inputs.before["a"][: m * k].reshape(m, k).astype(np.float64)
    b = inputs.before["b"][: k * n].reshape(k, n).astype(np.float64)
    out = inputs.before["out"].copy()
    out[: m * n] = (a @ b).ravel()
    return {"out": out}


def compute_gemm_nt_of_constants(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """A B^T, A [M, K] and B [N, K], the sizes override constants"""
    m, n, k = (inputs.constants[name] for name in ("M", "N", "K"))
    a = inputs.before["a"][: m * k].reshape(m, k).astype(np.float64)
    b = inputs.before["b"][: n * k].reshape(n, k).astype(np.float64)
    out = inputs.before["out"].copy()
    out[: m * n] = (a @ b.T).ravel()
    return {"out": out}


def compute_matvec(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """A v of A [m, n]"""
    m, n = inputs.constants["m"], inputs.constants["n"]
    a = inputs.before["A"][: m * n].reshape(m, n).astype(np.float64)
    c = inputs.before["c"].copy()
    c[:m] = a @ inputs.before["v"][:n]
    return {"c": c}


def compute_matvec_coalesced(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """A^T v of A [n, m]: the product of the m x n matrix that A holds column by column"""
    m, n = inputs.constants["m"], inputs.constants["n"]
    a = inputs.before["A"][: n * m].reshape(n, m).astype(np.float64)
    c = inputs.before["c"].copy()
    c[:m] = a.T @ inputs.before["v"][:n]
    return {"c": c}


def compute_spmv_csr(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    the image scale_factor (A C[:, t]) + scale_add of the CSR matrix A [p, k] and C [k, T], into the texels of the p
    pixels, n_cols per row
    """
    indptr = inputs.before["indptr"]
    p = indptr.size - 1
    c = inputs.before["C"].reshape(-1, inputs.constants["T"]).astype(np.float64)
    a = scipy.sparse.csr_matrix(
        (inputs.before["values"][: indptr[-1]], inputs.before["indices"][: indptr[-1]], indptr), shape=(p, c.shape[0])
    )
    t = int(inputs.before["t"][0])
    image = inputs.before["scale_factor"][:p] * (a @ c[:, t]) + inputs.before["scale_add"][:p]
    return {"out_tex": image}


def compute_qr(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    the rows first:first + 8 of x (those below n_used) minus their projections on the rows of Q before them, twice,
    orthonormalized in their order: Q^T of the reduced QR of the rows, transposed, with a positive diagonal of R
    """
    first, n_used = (int(word) for word in inputs.before["panel"][:2])
    n_cols = 4 * inputs.constants["n_cols4"]
    x = inputs.before["x"].reshape(-1, 4 * inputs.constants["stride4"])
    q = x[:first, :n_cols].astype(np.float64)
    rows = np.arange(first, min(first + PANEL_ROWS, n_used))
    panel = x[rows, :n_cols].astype(np.float64)
    for _ in range(2):
        panel -= (panel @ q.T) @ q
    factor_q, factor_r = np.linalg.qr(panel.T)
    expected = x.copy()
    expected[rows, :n_cols] = (factor_q * np.where(np.diag(factor_r) < 0, -1.0, 1.0)).T
    return {"x": expected}


def get_jacobi_step(inputs: KernelInputs) -> dict[str, int]:
    """the fields of the uniform Step of jacobi_eigh.wgsl"""
    names = ("sweep", "round", "n", "n_blocks", "input_stride", "vectors_stride")
    return dict(zip(names, (int(word) for word in inputs.before["step"])))


def get_round_robin(i: np.ndarray, t: int, n_players: int) -> np.ndarray:
    """the player of slot i in round t of the round-robin of n_players: player 0 stays, the others turn"""
    return np.where(i == 0, 0, 1 + (i - 1 + t) % (n_players - 1))


def get_pair_rows(pair: int, round_index: int, n_blocks: int) -> np.ndarray:
    """the rows of A of the submatrix of a pair of blocks in a round of the sweep: those of its two blocks"""
    blocks = get_round_robin(np.array([pair, n_blocks - 1 - pair]), round_index, n_blocks)
    return (BLOCK_ROWS * blocks[:, None] + np.arange(BLOCK_ROWS)).ravel()


def get_rotation_product(inputs: KernelInputs, n_pad: int, round_index: int) -> np.ndarray:
    """G [n_pad, n_pad]: the R of each pair of blocks of the round at the rows and the columns of its submatrix"""
    product = np.zeros((n_pad, n_pad))
    rotations = inputs.before["rotations"].astype(np.float64)
    n_blocks = n_pad // BLOCK_ROWS
    for pair in range(n_blocks // 2):
        rows = get_pair_rows(pair, round_index, n_blocks)
        block = rotations[pair * PAIR_ROWS * PAIR_ROWS : (pair + 1) * PAIR_ROWS * PAIR_ROWS]
        product[np.ix_(rows, rows)] = block.reshape(PAIR_ROWS, PAIR_ROWS)
    return product


def compute_jacobi_init(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """A = (A_in + A_in^T) / 2 padded with 0 to n_pad, rounded to float32; vt = I; state[0] the bits of d_max"""
    step = get_jacobi_step(inputs)
    n, n_pad = step["n"], step["n_blocks"] * BLOCK_ROWS
    a_in = inputs.before["input"][: n * step["input_stride"]].reshape(n, step["input_stride"])[:, :n]
    a = inputs.before["a"].copy()
    symmetric = np.zeros((n_pad, n_pad), dtype=np.float32)
    symmetric[:n, :n] = (a_in.astype(np.float64) + a_in.T) / 2
    a[: n_pad * n_pad] = symmetric.ravel()
    vt = inputs.before["vt"].copy()
    vt[: n_pad * n_pad] = np.eye(n_pad, dtype=np.float32).ravel()
    # the largest diagonal entry, at least 0, as an atomic maximum of the bits of nonnegative floats
    state = inputs.before["state"].copy()
    d_max = np.float32(max(float(np.diag(symmetric).max()), 0.0)).view(np.uint32)
    state[0] = max(state[0], d_max)
    return {"a": a, "vt": vt, "state": state}


def compute_jacobi_local(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    R of each pair of blocks of the round: the product of the rotations of local_sweeps cyclic Jacobi sweeps of its
    64 x 64 submatrix, 32 disjoint rotations per step in round-robin order, each of Golub and Van Loan's sym.schur2
    when |a_pq| > eps max(sqrt(|a_pp a_qq|), d_max); and state[1 + sweep] = 1 if one rotated. Nothing if the sweep
    before rotated nothing
    """
    step = get_jacobi_step(inputs)
    n_pad = step["n_blocks"] * BLOCK_ROWS
    state = inputs.before["state"].copy()
    rotations = inputs.before["rotations"].copy()
    if step["sweep"] > 0 and state[step["sweep"]] == 0:
        return {"rotations": rotations, "state": state, "a": inputs.before["a"]}
    a = inputs.before["a"][: n_pad * n_pad].reshape(n_pad, n_pad).astype(np.float64)
    smallest = EPS * float(state[:1].view(np.float32)[0])
    slots = np.arange(PAIR_ROWS // 2)
    any_rotation = False
    for pair in range(step["n_blocks"] // 2):
        rows = get_pair_rows(pair, step["round"], step["n_blocks"])
        s = a[np.ix_(rows, rows)]
        r = np.eye(PAIR_ROWS)
        for _ in range(inputs.constants["local_sweeps"]):
            for t in range(PAIR_ROWS - 1):
                p = get_round_robin(slots, t, PAIR_ROWS)
                q = get_round_robin(PAIR_ROWS - 1 - slots, t, PAIR_ROWS)
                app, aqq, apq = s[p, p], s[q, q], s[p, q]
                rotates = np.abs(apq) > np.maximum(EPS * np.sqrt(np.abs(app * aqq)), smallest)
                tau = (aqq - app) / (2 * np.where(rotates, apq, 1.0))
                tangent = np.where(tau >= 0, 1.0, -1.0) / (np.abs(tau) + np.sqrt(1 + tau * tau))
                c = np.where(rotates, 1 / np.sqrt(1 + tangent * tangent), 1.0)
                sn = np.where(rotates, tangent * c, 0.0)
                any_rotation |= bool(rotates.any())
                s[p], s[q] = c[:, None] * s[p] - sn[:, None] * s[q], sn[:, None] * s[p] + c[:, None] * s[q]
                s[:, p], s[:, q] = c * s[:, p] - sn * s[:, q], sn * s[:, p] + c * s[:, q]
                r[:, p], r[:, q] = c * r[:, p] - sn * r[:, q], sn * r[:, p] + c * r[:, q]
        rotations[pair * PAIR_ROWS * PAIR_ROWS : (pair + 1) * PAIR_ROWS * PAIR_ROWS] = r.ravel()
    if any_rotation:
        state[1 + step["sweep"]] = max(state[1 + step["sweep"]], 1)
    return {"rotations": rotations, "state": state, "a": inputs.before["a"]}


def compute_jacobi_update(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """A = G^T A G and vt = G^T vt (get_rotation_product); nothing if the sweep before rotated nothing"""
    step = get_jacobi_step(inputs)
    n_pad = step["n_blocks"] * BLOCK_ROWS
    a, vt = inputs.before["a"].copy(), inputs.before["vt"].copy()
    if step["sweep"] > 0 and inputs.before["state"][step["sweep"]] == 0:
        return {"a": a, "vt": vt, "rotations": inputs.before["rotations"]}
    product = get_rotation_product(inputs, n_pad, step["round"])
    a_pad = a[: n_pad * n_pad].reshape(n_pad, n_pad).astype(np.float64)
    vt_pad = vt[: n_pad * n_pad].reshape(n_pad, n_pad).astype(np.float64)
    a[: n_pad * n_pad] = (product.T @ a_pad @ product).ravel()
    vt[: n_pad * n_pad] = (product.T @ vt_pad).ravel()
    return {"a": a, "vt": vt, "rotations": inputs.before["rotations"]}


def compute_jacobi_sort(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """the n diagonal entries of A in descending order, and the rows of vt in their order"""
    step = get_jacobi_step(inputs)
    n, n_pad, stride = step["n"], step["n_blocks"] * BLOCK_ROWS, step["vectors_stride"]
    diagonal = inputs.before["a"][: n_pad * n_pad].reshape(n_pad, n_pad).diagonal()[:n]
    # the bitonic sort orders equal entries freely, and the captures have none: the order of a stable sort
    order = np.argsort(-diagonal, kind="stable")
    values = inputs.before["values"].copy()
    values[:n] = diagonal[order]
    vectors = inputs.before["vectors"].copy()
    vt = inputs.before["vt"][: n_pad * n_pad].reshape(n_pad, n_pad)
    vectors[: n * stride].reshape(n, stride)[:, :n] = vt[order, :n]
    return {"values": values, "vectors": vectors, "a": inputs.before["a"], "vt": inputs.before["vt"]}


def compute_count_differences(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """count plus the number of the first n words where a and b differ"""
    n = inputs.constants["n"]
    count = inputs.before["count"].copy()
    count[0] += np.count_nonzero(inputs.before["a"][:n] != inputs.before["b"][:n])
    return {"count": count}


def compute_read_sweep(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """for each invocation i, the sum of the 4 floats of the vec4s (i + r stride4) mod n4 of data, r < reads"""
    n4, reads, stride4 = (inputs.constants[name] for name in ("n4", "reads", "stride4"))
    data = inputs.before["data"][: 4 * n4].reshape(n4, 4).astype(np.float64)
    invocations = np.arange(inputs.grid[0] * inputs.grid[1] * PROBE_WORKGROUP)
    sums = np.zeros(invocations.size)
    for r in range(reads):
        sums += data[(invocations + r * stride4) & (n4 - 1)].sum(axis=1)
    out = inputs.before["out"].copy()
    out[: invocations.size] = sums
    return {"out": out}


def compute_occupy(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    for each invocation, x = 0.999 x + scratch[(lid + k) % n_floats] for k < iterations, scratch[i] = i: the same in
    each workgroup
    """
    n_floats, iterations = inputs.constants["n_floats"], inputs.constants["iterations"]
    lid = np.arange(PROBE_WORKGROUP)
    x = np.zeros(PROBE_WORKGROUP)
    for k in range(iterations):
        x = x * float(np.float32(0.999)) + (lid + k) % n_floats
    out = inputs.before["out"].copy()
    n_workgroups = inputs.grid[0] * inputs.grid[1]
    out[: n_workgroups * PROBE_WORKGROUP] = np.tile(x, n_workgroups)
    return {"out": out}


def compute_subgroup_size(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """
    out[0], the subgroup size of the device, which the inputs do not give: the captured value if it is a power of two
    from 4 to 128 (the subgroup sizes of WebGPU), else that rounded up to one, which fails; the rest of out as it was
    """
    out = inputs.before["out"].copy()
    size = int(inputs.after["out"][0])
    out[0] = min(max(1 << (max(size, 1) - 1).bit_length(), 4), 128)
    return {"out": out}


def get_gram_views(inputs: KernelInputs) -> dict[str, View]:
    """X [n_rows, n_cols] and the partial products of the splits"""
    n_rows, n_cols = inputs.constants["n_rows"], inputs.constants["n_cols"]
    return {"x": View("image", (n_rows, n_cols)), "out": View("images", (inputs.grid[0], n_rows, n_rows))}


def get_gemm_nt_views(inputs: KernelInputs) -> dict[str, View]:
    """A [M, lda], B [N, ldb], the partial products [splits, M, ldc] and the uniform"""
    params = get_gemm_params(inputs)
    return {
        "a": View("image", (params["M"], params["lda"])),
        "b": View("image", (params["N"], params["ldb"])),
        "out": View("images", (inputs.grid[2], params["M"], params["ldc"])),
        "params": View("values", (inputs.before["params"].size,)),
    }


def get_gemm_nt_reduce_views(inputs: KernelInputs) -> dict[str, View]:
    """the partial products [n_splits, M, ldc], their sum [M, ldc] and the uniform"""
    params = get_gemm_params(inputs)
    return {
        "out": View("images", (params["n_splits"], params["M"], params["ldc"])),
        "result": View("image", (params["M"], params["ldc"])),
        "params": View("values", (inputs.before["params"].size,)),
    }


def get_gemm_nn_views(inputs: KernelInputs) -> dict[str, View]:
    """A [M, K], B [K, N], A B [M, N] and the uniform"""
    m, n, k = (int(word) for word in inputs.before["params"][:3])
    return {
        "a": View("image", (m, k)),
        "b": View("image", (k, n)),
        "out": View("image", (m, n)),
        "params": View("values", (inputs.before["params"].size,)),
    }


def get_gemm_nt_of_constants_views(inputs: KernelInputs) -> dict[str, View]:
    """A [M, K], B [N, K] and A B^T [M, N]"""
    m, n, k = (inputs.constants[name] for name in ("M", "N", "K"))
    return {"a": View("image", (m, k)), "b": View("image", (n, k)), "out": View("image", (m, n))}


def get_matvec_views(inputs: KernelInputs) -> dict[str, View]:
    """A [m, n], v [n] and c [m]"""
    m, n = inputs.constants["m"], inputs.constants["n"]
    return {"A": View("image", (m, n)), "v": View("line", (n,)), "c": View("line", (m,))}


def get_matvec_coalesced_views(inputs: KernelInputs) -> dict[str, View]:
    """A [n, m], v [n] and c [m]"""
    m, n = inputs.constants["m"], inputs.constants["n"]
    return {"A": View("image", (n, m)), "v": View("line", (n,)), "c": View("line", (m,))}


def get_spmv_csr_views(inputs: KernelInputs) -> dict[str, View]:
    """C [k, T], the scale images, the image of the product and t"""
    width = inputs.constants["n_cols"]
    height = (inputs.before["indptr"].size - 1) // width
    n_frames = inputs.constants["T"]
    return {
        "indptr": View("line", (inputs.before["indptr"].size,)),
        "C": View("image", (inputs.before["C"].size // n_frames, n_frames)),
        "t": View("values", (1,)),
        "out_tex": View("image", (height, width)),
        "scale_factor": View("image", (height, width)),
        "scale_add": View("image", (height, width)),
    }


def get_qr_views(inputs: KernelInputs) -> dict[str, View]:
    """x [n_rows, 4 stride4], its rows orthonormalized, and the panel"""
    width = 4 * inputs.constants["stride4"]
    return {"x": View("image", (inputs.before["x"].size // width, width)), "panel": View("values", (2,))}


def get_jacobi_views(inputs: KernelInputs) -> dict[str, View]:
    """A_in, A and vt [n_pad, n_pad], R of each pair, the state, the eigenvalues, the eigenvectors and the step"""
    step = get_jacobi_step(inputs)
    n, n_pad = step["n"], step["n_blocks"] * BLOCK_ROWS
    views = {
        "input": View("image", (n, step["input_stride"])),
        "a": View("image", (n_pad, n_pad)),
        "vt": View("image", (n_pad, n_pad)),
        "rotations": View("images", (step["n_blocks"] // 2, PAIR_ROWS, PAIR_ROWS)),
        "values": View("line", (n,)),
        "vectors": View("image", (n, step["vectors_stride"])),
        "step": View("values", (6,)),
    }
    if "state" in inputs.before:
        views["state"] = View("values", (inputs.before["state"].size,))
    return {name: view for name, view in views.items() if name in inputs.before}


def get_count_differences_views(inputs: KernelInputs) -> dict[str, View]:
    """the count"""
    return {"count": View("values", (1,))}


def get_probe_views(inputs: KernelInputs) -> dict[str, View]:
    """the value of each invocation, a row per workgroup"""
    n_workgroups = inputs.grid[0] * inputs.grid[1]
    return {"out": View("image", (n_workgroups, PROBE_WORKGROUP))}


def get_subgroup_size_views(inputs: KernelInputs) -> dict[str, View]:
    """the subgroup size"""
    return {"out": View("values", (1,))}


REFERENCES = {
    "gram.gram": Reference(compute_gram, tolerance=1e-6),
    # sums of 2,976 products per split in the set "full" of the 1p crop: 1.66e-6
    "gemm_nt.gemm_nt": Reference(compute_gemm_nt, tolerance=1e-5),
    "gemm_nt.gemm_nt_reduce": Reference(compute_gemm_nt_reduce, tolerance=1e-6),
    "gemm_nn.gemm_nn": Reference(compute_gemm_nn, tolerance=1e-6),
    "gemm_nt_naive.gemm_nt_naive": Reference(compute_gemm_nt_of_constants),
    "gemm_nt_workgroup.gemm_nt_workgroup": Reference(compute_gemm_nt_of_constants),
    "gemm_nt_workgroup_register.gemm_nt_workgroup_register": Reference(compute_gemm_nt_of_constants),
    "matvec.main": Reference(compute_matvec),
    "matvec_coalesced.main": Reference(compute_matvec_coalesced),
    "spmv_csr_scalar.spmv_csr": Reference(compute_spmv_csr, tolerance=1e-6),
    "spmv_csr_vector.spmv_csr": Reference(compute_spmv_csr, tolerance=1e-6),
    # of the largest entry of x, whose rows after the panel are rows of V: the rows of the panel are within 1.5e-6 of
    # their own largest entry
    "qr.qr": Reference(compute_qr, tolerance=1e-6),
    "jacobi_eigh.jacobi_init": Reference(compute_jacobi_init, tolerance=0),
    # the angle of each rotation comes from entries that the rotations before it changed, so the float32 rounding of
    # the 63 steps moves the later angles: R of the GPUs is up to 2.7e-4 of its largest entry from the float64 R in the
    # first sweep (4.5e-5 in the captured sweep 6), and that of numpy in float32 up to 1.6e-3
    "jacobi_eigh.jacobi_local": Reference(compute_jacobi_local, tolerance=1e-3),
    "jacobi_eigh.jacobi_update": Reference(compute_jacobi_update, tolerance=1e-6),
    "jacobi_eigh.jacobi_sort": Reference(compute_jacobi_sort, tolerance=0),
    "count_differences.count_differences": Reference(compute_count_differences, tolerance=0),
    # the data are frames of the crop, integers, whose sums float32 holds exactly
    "hardware_probes.read_sweep": Reference(compute_read_sweep, tolerance=0),
    "hardware_probes.occupy": Reference(compute_occupy, tolerance=1e-6),
    "generated.subgroup_size": Reference(compute_subgroup_size, tolerance=0),
}
VIEWS = {
    "gram.gram": get_gram_views,
    "gemm_nt.gemm_nt": get_gemm_nt_views,
    "gemm_nt.gemm_nt_reduce": get_gemm_nt_reduce_views,
    "gemm_nn.gemm_nn": get_gemm_nn_views,
    "gemm_nt_naive.gemm_nt_naive": get_gemm_nt_of_constants_views,
    "gemm_nt_workgroup.gemm_nt_workgroup": get_gemm_nt_of_constants_views,
    "gemm_nt_workgroup_register.gemm_nt_workgroup_register": get_gemm_nt_of_constants_views,
    "matvec.main": get_matvec_views,
    "matvec_coalesced.main": get_matvec_coalesced_views,
    "spmv_csr_scalar.spmv_csr": get_spmv_csr_views,
    "spmv_csr_vector.spmv_csr": get_spmv_csr_views,
    "qr.qr": get_qr_views,
    "jacobi_eigh.jacobi_init": get_jacobi_views,
    "jacobi_eigh.jacobi_local": get_jacobi_views,
    "jacobi_eigh.jacobi_update": get_jacobi_views,
    "jacobi_eigh.jacobi_sort": get_jacobi_views,
    "count_differences.count_differences": get_count_differences_views,
    "hardware_probes.read_sweep": get_probe_views,
    "hardware_probes.occupy": get_probe_views,
    "generated.subgroup_size": get_subgroup_size_views,
}
