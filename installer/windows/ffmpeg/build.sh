#!/bin/bash
# Builds the small ffmpeg.exe and ffprobe.exe of the Windows setup file, on Ubuntu 24.04 with its mingw-w64 compiler:
#   build.sh SOURCES OUT      SOURCES: the archives of ../sources.json (../sources.py fetches and checks them)
#
# What is in it follows from what the program asks for (tests/loopkit/test_ffmpeg_needs.py keeps the two in step):
#   write    Hap, H.264 (x264, NVENC, Windows' own encoder), AAC, JPEG, PAM, raw pictures and sound
#   into     mov, mp4, mpegts segments, single pictures, pipes
#   read     everything FFmpeg can read by itself, plus AV1 (dav1d) and WebM with transparency (libvpx): people import
#            whatever they have, and FFmpeg's own readers cost little
#   filters  the few that the commands name, and those ffmpeg.exe adds by itself (turning, resampling)
#   devices  DirectShow, only to list the webcams' names
# Left out: every other encoder, muxer and filter, the network, hardware decoding, ffplay, 60 outside libraries.
set -euo pipefail
src=$(realpath "$1") out=$2
mkdir -p "$out"; out=$(realpath "$out")
work=$(mktemp -d) host=x86_64-w64-mingw32
pre=$work/prefix
export CC=$host-gcc-posix CXX=$host-g++-posix AR=$host-ar STRIP=$host-strip RANLIB=$host-ranlib WINDRES=$host-windres
export PKG_CONFIG_LIBDIR=$pre/lib/pkgconfig PKG_CONFIG_PATH= SOURCE_DATE_EPOCH=1767225600
jobs=$(nproc)
unpack() { mkdir -p "$work/$1"; tar xf "$src"/$2 -C "$work/$1" --strip-components=1; cd "$work/$1"; }
step() { echo "=== $*"; }

cat > "$work/cross.cmake" <<X
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_C_COMPILER $CC)
set(CMAKE_CXX_COMPILER $CXX)
set(CMAKE_RC_COMPILER $WINDRES)
set(CMAKE_FIND_ROOT_PATH $pre)
X
cat > "$work/cross.meson" <<X
[binaries]
c = '$CC'
cpp = '$CXX'
ar = '$AR'
strip = '$STRIP'
windres = '$WINDRES'
[host_machine]
system = 'windows'
cpu_family = 'x86_64'
cpu = 'x86_64'
endian = 'little'
X

step zlib; unpack zlib "zlib-*"
CHOST=$host ./configure --static --prefix="$pre" >/dev/null; make -j"$jobs" libz.a >/dev/null
install -D -t "$pre/include" zlib.h zconf.h; install -D -t "$pre/lib" libz.a; install -D -t "$pre/lib/pkgconfig" zlib.pc

step snappy; unpack snappy "snappy-*"
cmake -G Ninja -B b -DCMAKE_TOOLCHAIN_FILE="$work/cross.cmake" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$pre" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DBUILD_SHARED_LIBS=OFF -DSNAPPY_BUILD_TESTS=OFF -DSNAPPY_BUILD_BENCHMARKS=OFF >/dev/null
ninja -C b install >/dev/null

step dav1d; unpack dav1d "dav1d-*"
meson setup b --cross-file "$work/cross.meson" --prefix "$pre" --libdir lib --buildtype release --default-library static \
  -Denable_tools=false -Denable_tests=false >/dev/null
ninja -C b install >/dev/null

step libvpx; unpack vpx "libvpx-*"
CROSS=$host- ./configure --target=x86_64-win64-gcc --prefix="$pre" --disable-shared --enable-static --disable-examples --disable-tools --disable-docs \
  --disable-unit-tests --disable-vp8-encoder --disable-vp9-encoder >/dev/null
make -j"$jobs" >/dev/null; make install >/dev/null

step x264; unpack x264 "x264-*"
./configure --host=$host --cross-prefix=$host- --prefix="$pre" --enable-static --disable-cli --disable-opencl --disable-avs --disable-swscale --disable-lavf \
  --disable-ffms --disable-gpac --disable-lsmash >/dev/null
make -j"$jobs" >/dev/null; make install >/dev/null

step nv-codec-headers; unpack nv "nv-codec-headers-*"
make install PREFIX="$pre" >/dev/null

step ffmpeg; unpack ffmpeg "ffmpeg-*"
options=(
  --enable-gpl --disable-autodetect --disable-doc --disable-ffplay --disable-debug --disable-network --disable-hwaccels
  --enable-shared --disable-static --enable-w32threads
  --enable-zlib --enable-libsnappy --enable-libdav1d --enable-libvpx --enable-libx264 --enable-ffnvcodec --enable-nvenc --enable-mediafoundation --enable-d3d11va
  --disable-encoders --enable-encoder=hap,libx264,h264_nvenc,h264_mf,aac,mjpeg,pam,rawvideo,wrapped_avframe,pcm_s16le,pcm_f32le
  --disable-muxers --enable-muxer=mov,mp4,mpegts,segment,image2,image2pipe,rawvideo,pcm_s16le,pcm_f32le,null
  --disable-filters --enable-filter=scale,format,select,trim,setpts,premultiply,unpremultiply,vflip,hflip,transpose,rotate,crop,setsar,null,color
  --enable-filter=aresample,aformat,anull,atrim,apad
  --disable-indevs --enable-indev=lavfi,dshow --disable-outdevs
  --disable-protocols --enable-protocol=file,pipe,fd
)
./configure --prefix="$work/done" --arch=x86_64 --target-os=mingw32 --cross-prefix=$host- --cc="$CC" --cxx="$CXX" --pkg-config=pkg-config --pkg-config-flags=--static \
  --extra-cflags="-I$pre/include" --extra-ldflags="-L$pre/lib -static -Wl,--no-insert-timestamp" --extra-libs="-lstdc++" --extra-version=entheoloom \
  "${options[@]}" || { tail -60 ffbuild/config.log; exit 1; }
make -j"$jobs" >/dev/null; make install >/dev/null

mkdir -p "$out/bin" "$out/licences"
cp "$work"/done/bin/{ffmpeg,ffprobe}.exe "$work"/done/bin/*.dll "$out/bin/"
$STRIP "$out"/bin/*
cp "$work/ffmpeg/COPYING.GPLv2" "$out/licences/LICENSE.txt"
cp "$work/ffmpeg/LICENSE.md" "$out/licences/ffmpeg-LICENSE.md"
cp "$work/x264/COPYING" "$out/licences/x264.txt"
cp "$work/snappy/COPYING" "$out/licences/snappy.txt"
cp "$work/zlib/LICENSE" "$out/licences/zlib.txt"
cp "$work/dav1d/COPYING" "$out/licences/dav1d.txt"
cat "$work/vpx/LICENSE" "$work/vpx/PATENTS" > "$out/licences/libvpx.txt"
sed -n '1,/\*\//p' "$pre/include/ffnvcodec/nvEncodeAPI.h" > "$out/licences/nv-codec-headers.txt"
cp /usr/share/doc/mingw-w64-common/copyright "$out/licences/mingw-w64-runtime.txt"
cp /usr/share/doc/gcc-mingw-w64-base/copyright "$out/licences/gcc-runtime.txt"
{
  echo "FFmpeg for the EntheoLoom Windows setup file, licence GPL-2.0-or-later. Built by installer/windows/ffmpeg/build.sh from:"
  (cd "$src" && sha256sum -- *)
  echo; echo "Compiler: $($CC --version | head -1); mingw-w64 $(dpkg-query -W -f='${Version}' mingw-w64-common); nasm $(nasm -v)"
  echo; echo "configure ${options[*]}"
} > "$out/licences/README.txt"
ls -l "$out/bin"
