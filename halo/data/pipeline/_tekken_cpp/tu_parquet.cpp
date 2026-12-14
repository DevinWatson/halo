#include "tekken_engine_api.hpp"
#include "parquet_snappy_reader.hpp"

namespace halo_engine_api {

int read_parquet_snappy_string_column(
    const char* path,
    const char* col_name,
    int64_t start_off,
    int64_t comp_sz,
    bool nullable,
    int n_threads,
    ArrowArrayStream* out_stream) {
    return halo_parquet::read_parquet_snappy_string_column(
        path, col_name, start_off, comp_sz, nullable, n_threads, out_stream);
}

void release_arrow_stream(ArrowArrayStream* stream) {
    if (stream != nullptr) {
        if (stream->release != nullptr) {
            stream->release(stream);
        }
        delete stream;
    }
}

}  // namespace halo_engine_api
