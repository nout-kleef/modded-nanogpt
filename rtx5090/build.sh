#!/bin/sh
# Builds the image in the calling account's Podman storage, offline, from the mirror.
set -eu

here=$(dirname "$(realpath "$0")")
. "$here/image.sh"
rootfs=$mirror/rootfs/$name-$version
wheels=$mirror/python/pypi/$name-$version
uv=/usr/local/bin/uv
fa3_revision=64c1e6d1f2780e7931839f41426ddcdb564a7cb9

(cd "$rootfs" && sha256sum --check "$here/rootfs.sha256")
read -r digest tarball < "$here/rootfs.sha256"
system=localhost/$name-$version-system:$digest

podman image exists "$system" || podman import "$rootfs/$tarball" "$system"
# The mirror is noexec, so the attention binary can only be loaded from a copy in the image.
# Build arguments make a changed uv, wheel set or revision invalidate the cached layers.
podman build --network=none --pull=never \
    --build-arg=SYSTEM_IMAGE="$system" \
    --build-arg=UV_SHA256="$(sha256sum < "$uv")" \
    --build-arg=WHEELS_SHA256="$(find "$wheels" -type f -printf '%f\n' | sort | sha256sum)" \
    --build-arg=FA3_REVISION="$fa3_revision" \
    --volume="$wheels:/wheels:ro" \
    --volume="$uv:$uv:ro" \
    --volume="$mirror/hf/devenpzak/flash-attn3-12864/$fa3_revision:/flash-attn3:ro" \
    --tag="localhost/$name:$version" \
    "$here"
