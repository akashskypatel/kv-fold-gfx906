# Standalone MI50 Fold-KV v4.4 microbenchmarks

add_executable(bench_fold_kv bench_fold_kv.hip)
target_link_libraries(bench_fold_kv PRIVATE kvfold::kvfold)
target_compile_options(bench_fold_kv PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-result -Wno-unused-function>
)
