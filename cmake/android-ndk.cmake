# Locates an Android NDK and forwards to its toolchain file, so the
# `android-arm64` preset works without hard-coding a machine-specific path.
#
# Search order:
#   1. -DSLEDGE_ANDROID_NDK=/path or $SLEDGE_ANDROID_NDK
#   2. $ANDROID_NDK_HOME, $ANDROID_NDK_ROOT, $ANDROID_NDK
#   3. Newest r27+ NDK inside $ANDROID_HOME/ndk or $ANDROID_SDK_ROOT/ndk
#   4. Common install locations (Homebrew, Android Studio defaults)

set(_sledge_ndk_candidates "")
foreach(_var SLEDGE_ANDROID_NDK ANDROID_NDK_HOME ANDROID_NDK_ROOT ANDROID_NDK)
  if(DEFINED ${_var} AND NOT "${${_var}}" STREQUAL "")
    list(APPEND _sledge_ndk_candidates "${${_var}}")
  endif()
  if(DEFINED ENV{${_var}} AND NOT "$ENV{${_var}}" STREQUAL "")
    list(APPEND _sledge_ndk_candidates "$ENV{${_var}}")
  endif()
endforeach()

set(_sledge_sdk_roots "")
foreach(_var ANDROID_HOME ANDROID_SDK_ROOT)
  if(DEFINED ENV{${_var}} AND NOT "$ENV{${_var}}" STREQUAL "")
    list(APPEND _sledge_sdk_roots "$ENV{${_var}}")
  endif()
endforeach()
list(APPEND _sledge_sdk_roots
  "/opt/homebrew/share/android-commandlinetools"
  "/usr/local/share/android-commandlinetools"
  "$ENV{HOME}/Library/Android/sdk"
  "$ENV{HOME}/Android/Sdk")

foreach(_root IN LISTS _sledge_sdk_roots)
  file(GLOB _sledge_ndks LIST_DIRECTORIES true "${_root}/ndk/*")
  if(_sledge_ndks)
    list(SORT _sledge_ndks COMPARE NATURAL ORDER DESCENDING)
    list(APPEND _sledge_ndk_candidates ${_sledge_ndks})
  endif()
endforeach()
list(APPEND _sledge_ndk_candidates "/opt/homebrew/share/android-ndk")

set(_sledge_ndk "")
foreach(_candidate IN LISTS _sledge_ndk_candidates)
  if(EXISTS "${_candidate}/build/cmake/android.toolchain.cmake")
    set(_sledge_ndk "${_candidate}")
    break()
  endif()
endforeach()

if(_sledge_ndk STREQUAL "")
  message(FATAL_ERROR
    "Android NDK not found. Set ANDROID_NDK_HOME (NDK r27 or newer) or pass "
    "-DSLEDGE_ANDROID_NDK=/path/to/ndk.")
endif()

set(SLEDGE_ANDROID_NDK "${_sledge_ndk}" CACHE PATH "Android NDK used for the build")
# try_compile() projects re-run this file; make sure they see the same NDK.
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES SLEDGE_ANDROID_NDK)

if(NOT DEFINED ANDROID_ABI)
  set(ANDROID_ABI "arm64-v8a")
endif()
if(NOT DEFINED ANDROID_PLATFORM)
  set(ANDROID_PLATFORM "android-33")
endif()
if(NOT DEFINED ANDROID_STL)
  set(ANDROID_STL "c++_static")
endif()

include("${_sledge_ndk}/build/cmake/android.toolchain.cmake")
