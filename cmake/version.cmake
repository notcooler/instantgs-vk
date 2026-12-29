# Run at every build: writes OUT with the version, touching it only when that changes.
# VERSION if given, else from git: the release tag v1.2.3 gives 1.2.3, later commits 1.2.3-<commits>-g<hash>[-dirty].
if(NOT VERSION)
  execute_process(COMMAND git -C ${SOURCE} describe --tags --match "v[0-9]*" --dirty
                  OUTPUT_VARIABLE VERSION OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE result)
  if(NOT result EQUAL 0)  # no tag yet, or a shallow clone
    execute_process(COMMAND git -C ${SOURCE} describe --always --exclude "*" --dirty
                    OUTPUT_VARIABLE hash OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE result)
    if(result EQUAL 0)
      set(VERSION "0.0.0-dev-g${hash}")
    else()
      set(VERSION "0.0.0-unknown")
    endif()
  endif()
endif()
string(REGEX REPLACE "^v" "" VERSION "${VERSION}")
if(NOT VERSION MATCHES "^[0-9A-Za-z.+-]+$")
  message(FATAL_ERROR "bad version '${VERSION}'")
endif()
file(CONFIGURE OUTPUT ${OUT} CONTENT "#include \"core/version.h\"\nconst char* const igs::kVersion = \"@VERSION@\";\n" @ONLY)
