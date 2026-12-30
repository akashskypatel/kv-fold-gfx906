# Minimal examples for kvfold

add_executable(minimal_hip_example minimal_hip_example.hip)
target_link_libraries(minimal_hip_example PRIVATE kvfold::kvfold)
target_compile_options(minimal_hip_example PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O2 -Wno-unused-result -Wno-unused-function>
)
