#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "halo_arrow_output.hpp"
#include "tekken_engine_api.hpp"

namespace {

constexpr const char* kEngineCapsuleName = "halo_tekken_engine";
constexpr const char* kArrowStreamCapsuleName = "arrow_array_stream";

void engine_capsule_destructor(PyObject* cap) {
    auto* eng = static_cast<halo_engine_api::TekkenEngine*>(PyCapsule_GetPointer(cap, kEngineCapsuleName));
    halo_engine_api::destroy_engine(eng);
}

void arrow_stream_capsule_destructor(PyObject* cap) {
    auto* stream = static_cast<ArrowArrayStream*>(PyCapsule_GetPointer(cap, kArrowStreamCapsuleName));
    halo_engine_api::release_arrow_stream(stream);
}

struct PyBufferOwner {
    Py_buffer view{};
    bool valid{false};
    ~PyBufferOwner() {
        if (valid) {
            PyGILState_STATE gstate = PyGILState_Ensure();
            PyBuffer_Release(&view);
            PyGILState_Release(gstate);
        }
    }
};

PyObject* py_create_engine_from_json(PyObject* /*self*/, PyObject* args) {
    const char* path = nullptr;
    int include_specials = 1;
    int require_v15 = 1;
    if (!PyArg_ParseTuple(args, "s|pp", &path, &include_specials, &require_v15)) return nullptr;
    size_t vsz = 0;
    halo_engine_api::TekkenEngine* eng = nullptr;
    Py_BEGIN_ALLOW_THREADS;
    eng = halo_engine_api::create_engine_from_json(path, include_specials != 0, require_v15 != 0, &vsz);
    Py_END_ALLOW_THREADS;
    if (!eng) Py_RETURN_NONE;
    PyObject* cap_obj = PyCapsule_New(eng, kEngineCapsuleName, engine_capsule_destructor);
    if (!cap_obj) return nullptr;
    return Py_BuildValue("(NK)", cap_obj, static_cast<unsigned long long>(vsz));
}

PyObject* py_encode_arrow_chunks_to_stream(PyObject* /*self*/, PyObject* args) {
    PyObject* eng_cap = nullptr;
    PyObject* chunks_seq = nullptr;
    unsigned long long sel_ptr_u64 = 0;
    long long num_selected = -1;
    long long cap = -1;
    int eos_id = 0;
    int add_eos = 0;
    int n_threads = 1;
    if (!PyArg_ParseTuple(
            args, "OOKLLiii", &eng_cap, &chunks_seq, &sel_ptr_u64, &num_selected, &cap, &eos_id, &add_eos, &n_threads)) {
        return nullptr;
    }
    auto* eng = static_cast<halo_engine_api::TekkenEngine*>(PyCapsule_GetPointer(eng_cap, kEngineCapsuleName));
    if (!eng) return nullptr;
    if (!PyList_Check(chunks_seq) && !PyTuple_Check(chunks_seq)) {
        PyErr_SetString(PyExc_TypeError, "chunks_meta must be a list or tuple");
        return nullptr;
    }
    const Py_ssize_t n_chunks = PySequence_Fast_GET_SIZE(chunks_seq);
    std::vector<halo_engine_api::RawArrowChunk> chunks;
    chunks.reserve(static_cast<size_t>(n_chunks));
    for (Py_ssize_t i = 0; i < n_chunks; ++i) {
        PyObject* item = PySequence_Fast_GET_ITEM(chunks_seq, i);
        unsigned long long data_u64 = 0, data_nbytes = 0, offs_u64 = 0, val_u64 = 0;
        long long length = 0, arr_off = 0;
        int is_large = 0;
        if (!PyArg_ParseTuple(
                item, "KKKKLLi", &data_u64, &data_nbytes, &offs_u64, &val_u64, &length, &arr_off, &is_large)) {
            return nullptr;
        }
        chunks.push_back({
            reinterpret_cast<const uint8_t*>(data_u64),
            static_cast<size_t>(data_nbytes),
            reinterpret_cast<const void*>(offs_u64),
            reinterpret_cast<const uint8_t*>(val_u64),
            static_cast<int64_t>(length),
            static_cast<int64_t>(arr_off),
            is_large,
        });
    }
    auto stream = std::make_unique<ArrowArrayStream>();
    std::memset(stream.get(), 0, sizeof(ArrowArrayStream));
    int64_t kept = 0;
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS;
    rc = halo_engine_api::encode_arrow_chunks_to_stream(
        eng,
        chunks.data(),
        chunks.size(),
        reinterpret_cast<const int64_t*>(sel_ptr_u64),
        static_cast<int64_t>(num_selected),
        static_cast<int64_t>(cap),
        static_cast<int32_t>(eos_id),
        add_eos != 0,
        n_threads,
        &kept,
        stream.get());
    Py_END_ALLOW_THREADS;
    if (rc != 0) {
        PyErr_SetString(PyExc_RuntimeError, "encode_arrow_chunks_to_stream failed");
        return nullptr;
    }
    PyObject* cap_obj = PyCapsule_New(stream.release(), kArrowStreamCapsuleName, arrow_stream_capsule_destructor);
    if (!cap_obj) return nullptr;
    return Py_BuildValue("(NL)", cap_obj, static_cast<long long>(kept));
}

PyObject* py_pack_flat_u32_to_stream(PyObject* /*self*/, PyObject* args) {
    PyObject* flat_obj = nullptr;
    PyObject* counts_obj = nullptr;
    long long cap = -1;
    int eos_id = 0, add_eos = 0, n_threads = 1, target_chunks = 64;
    if (!PyArg_ParseTuple(
            args, "OOLiiii", &flat_obj, &counts_obj, &cap, &eos_id, &add_eos, &n_threads, &target_chunks)) {
        return nullptr;
    }
    auto flat_owner = std::make_shared<PyBufferOwner>();
    auto counts_owner = std::make_shared<PyBufferOwner>();
    if (PyObject_GetBuffer(flat_obj, &flat_owner->view, PyBUF_SIMPLE) != 0) return nullptr;
    flat_owner->valid = true;
    if (PyObject_GetBuffer(counts_obj, &counts_owner->view, PyBUF_SIMPLE) != 0) return nullptr;
    counts_owner->valid = true;

    auto stream = std::make_unique<ArrowArrayStream>();
    std::memset(stream.get(), 0, sizeof(ArrowArrayStream));
    size_t kept = 0;
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS;
    rc = halo_engine_api::pack_flat_u32_to_stream(
        static_cast<const uint32_t*>(flat_owner->view.buf),
        static_cast<const int64_t*>(counts_owner->view.buf),
        static_cast<size_t>(counts_owner->view.len) / sizeof(int64_t),
        static_cast<int64_t>(cap),
        static_cast<int32_t>(eos_id),
        add_eos != 0,
        static_cast<size_t>(n_threads > 0 ? n_threads : 1),
        static_cast<size_t>(target_chunks > 0 ? target_chunks : 1),
        &kept,
        stream.get());
    Py_END_ALLOW_THREADS;
    if (rc != 0) {
        PyErr_SetString(PyExc_RuntimeError, "pack_flat_u32_to_stream failed");
        return nullptr;
    }
    PyObject* cap_obj = PyCapsule_New(stream.release(), kArrowStreamCapsuleName, arrow_stream_capsule_destructor);
    if (!cap_obj) return nullptr;
    return Py_BuildValue("(NL)", cap_obj, static_cast<long long>(kept));
}

PyObject* py_read_parquet_snappy_string_column(PyObject* /*self*/, PyObject* args) {
    const char* path = nullptr;
    const char* col_name = nullptr;
    long long start_off = 0, comp_sz = 0;
    int nullable = 1, n_threads = 1;
    if (!PyArg_ParseTuple(args, "ssLLpi", &path, &col_name, &start_off, &comp_sz, &nullable, &n_threads)) {
        return nullptr;
    }
    auto stream = std::make_unique<ArrowArrayStream>();
    std::memset(stream.get(), 0, sizeof(ArrowArrayStream));
    int rc = -1;
    Py_BEGIN_ALLOW_THREADS;
    rc = halo_engine_api::read_parquet_snappy_string_column(
        path, col_name, static_cast<int64_t>(start_off), static_cast<int64_t>(comp_sz), nullable != 0, n_threads, stream.get());
    Py_END_ALLOW_THREADS;
    if (rc != 0) Py_RETURN_NONE;
    return PyCapsule_New(stream.release(), kArrowStreamCapsuleName, arrow_stream_capsule_destructor);
}

PyMethodDef kMethods[] = {
    {"create_engine_from_json", py_create_engine_from_json, METH_VARARGS,
     "Validate and build a TekkenEngine capsule directly from HF tokenizer.json."},
    {"encode_arrow_chunks_to_stream", py_encode_arrow_chunks_to_stream, METH_VARARGS,
     "Zero-copy 16-thread Tekken v15 tokenization from Arrow string buffers to ArrowArrayStream."},
    {"pack_flat_u32_to_stream", py_pack_flat_u32_to_stream, METH_VARARGS,
     "Parallel chunked flat u32 packer to ArrowArrayStream for fallback encoders."},
    {"read_parquet_snappy_string_column", py_read_parquet_snappy_string_column, METH_VARARGS,
     "Parallel 16-thread Snappy Parquet string column reader to ArrowArrayStream."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    "_halo_tekken_cpp",
    "Unified C++17 SIMD zero-copy Tekken v15 tokenization engine for Halo.",
    -1,
    kMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__halo_tekken_cpp(void) { return PyModule_Create(&kModuleDef); }
