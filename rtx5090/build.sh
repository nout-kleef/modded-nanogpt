#!/bin/sh
# Builds the image in the calling account's Podman storage, offline, from the mirror.
set -eu

here=$(dirname "$(realpath "$0")")
. "$here/image.sh"
rootfs=$mirror/rootfs/$name-$version
wheels=$mirror/python/pypi/$name-$version
uv=/usr/local/bin/uv

(cd "$rootfs" && sha256sum --check "$here/rootfs.sha256")
read -r digest tarball < "$here/rootfs.sha256"
system=localhost/$name-$version-system:$digest

podman image exists "$system" || podman import "$rootfs/$tarball" "$system"
# The digests are build arguments so that a changed uv or wheel set invalidates the cached layer.
podman build --network=none --pull=never \
    --build-arg=SYSTEM_IMAGE="$system" \
    --build-arg=UV_SHA256="$(sha256sum < "$uv")" \
    --build-arg=WHEELS_SHA256="$(find "$wheels" -type f -printf '%f\n' | sort | sha256sum)" \
    --volume="$wheels:/wheels:ro" \
    --volume="$uv:$uv:ro" \
    --tag="localhost/$name:$version" \
    "$here"
