# Unit and GPU parity test suite for kvfold

function(kvfold_add_hip_test name src)
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE kvfold::kvfold)
    target_compile_options(${name} PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:-O2 -Wno-unused-result -Wno-unused-function>
    )
    add_test(NAME ${name} COMMAND ${name})
endfunction()

kvfold_add_hip_test(test_primitives    test_primitives.hip)
kvfold_add_hip_test(test_decode_parity test_decode_parity.hip)
kvfold_add_hip_test(test_ring_prefill  test_ring_prefill.hip)
kvfold_add_hip_test(test_indexed_mqa   test_indexed_mqa.hip)

add_executable(test_c_abi test_c_abi.c)
target_link_libraries(test_c_abi PRIVATE kvfold::kvfold)
set_target_properties(test_c_abi PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
add_test(NAME test_c_abi COMMAND test_c_abi)
