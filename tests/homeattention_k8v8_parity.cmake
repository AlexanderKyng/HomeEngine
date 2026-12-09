foreach(test_var IN ITEMS PREPARE_TEST ATTENTION_TEST)
    if(NOT DEFINED ${test_var})
        message(FATAL_ERROR "${test_var} is required")
    endif()
    execute_process(
        COMMAND "${${test_var}}"
        RESULT_VARIABLE test_status
        OUTPUT_VARIABLE test_output
        ERROR_VARIABLE test_error
    )
    if(test_output)
        message("${test_output}")
    endif()
    if(test_error)
        message("${test_error}")
    endif()
    if(NOT test_status EQUAL 0)
        message(FATAL_ERROR "${test_var} failed with status ${test_status}")
    endif()
endforeach()
