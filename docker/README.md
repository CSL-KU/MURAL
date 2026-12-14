# MURAL Docker images

## Common CUDA 13.2 stack

The JetPack 7.2 and x86 images are built from the same base and pin the same
versions, so code and behaviour match across platforms:

| component | version |
|---|---|
| OS | Ubuntu 24.04 |
| CUDA | 13.2.1 (cuDNN 9) |
| TensorRT | 10.16.x |
| PyTorch | 2.12.1+cu132 |
| torchvision | 0.27.1+cu132 |
| Python | 3.12 (venv at `/opt/venv`) |
| cumm | 0.9.1 (`rathaROG/cumm-gpu`) |
| spconv | 2.4.1 (`rathaROG/spconv-gpu`) |
| pytorch_scatter | 2.1.2 |

Both images are multi-stage: a temporary build image compiles `pcdet` and the
TensorRT plugin, the `.so` files are extracted into the host repo, then a clean
runtime image is built with dependencies only. The MURAL repository is **not**
cloned or installed inside the runtime image. The host `anytime` folder is
mounted at `/root/anytime`, so the container uses the repository, dataset, and
checkpoints from the host.

TensorRT 10 cannot deserialize engines built by TensorRT 8.x. Keep the old
engines by selecting a new `PMODE` (engine directory) when testing the new
image, or rebuild them in place.

When moving a host repo from the old CUDA 12.2 image, `build_x86.sh` removes
stale native modules (for example `*.cpython-310-*.so`) before extracting the
newly compiled set. `pcdet/ops/utils.py` loads the first `*.so` it finds in each
op directory, so a leftover module built against `libcudart.so.12` would break
imports in the CUDA 13 image. The removal step handles owner-mismatched files
with `sudo`.

## Jetson AGX Orin / JetPack 7.2

`Dockerfile.jp72` targets JetPack 7.2 (L4T r39.2, Ubuntu 24.04, CUDA 13.2.1,
TensorRT 10.16.2, Python 3.12).

Build from the MURAL repository root:

```bash
./docker/build_jetson_jp72.sh
```

The script:

1. builds a temporary `mural:jp72-build` image that copies the local repo and
   compiles `pcdet` and the TensorRT plugin;
2. streams the compiled `.so` files into the host `MURAL/pcdet` tree;
3. builds the clean `mural:jp72-orin` runtime image with dependencies only;
4. removes the temporary build image.

Run:

```bash
./docker/run_jetson_jp72.sh
```

The script defaults to `/bin/bash` and drops into an interactive shell in
`/root/anytime`. If the image is ever patched with `docker commit`, pass
`--change 'CMD ["/bin/bash"]'` so the commit does not overwrite the image CMD
with whatever command the temporary container was running.

The run script mounts:

```text
/home/dho/ASOYYIGIT/anytime -> /root/anytime
/var/lib/nvpmodel/status    -> /var/lib/nvpmodel/status
```

`PMODE` is derived from the nvpmodel status file at shell startup.

## x86_64 / CUDA 13.2

`Dockerfile.x86` mirrors `Dockerfile.jp72` on x86_64. It defaults to
`CUDA_ARCH=8.6` (RTX 3050 / Ampere consumer); set `CUDA_ARCH` for other cards
(for example `CUDA_ARCH=8.9` for Ada or `CUDA_ARCH=9.0` for Hopper).

Build from the MURAL repository root:

```bash
./docker/build_x86.sh
```

The flow is identical to the Jetson script. The differences:

- TensorRT is downloaded from the CUDA apt repository. The newest TRT 10.16
  build published there for x86_64 is **10.16.1.11** (the Jetson repository
  currently carries 10.16.2.10).
- The `.debs` (~5 GB) are bind-mounted into the build instead of copied into
  an image layer.
- `PMODE` defaults to `pmode_0000`, because x86 hosts have no nvpmodel status
  file. Override with `-e PMODE=...` or `PMODE=... ./docker/run_x86.sh`.

The downloaded `.debs` and TensorRT sample helpers are cached in
`/tmp/mural-trt-debs-x86` and `/tmp/mural-trt-samples-10.16`. `/tmp` is often
wiped on reboot; set `TRT_DEB_DIR` and `TRT_SAMPLES_DIR` to a persistent path
to avoid re-downloading ~5 GB.

Run:

```bash
./docker/run_x86.sh
```

`ANYTIME_DIR` defaults to the directory containing the `MURAL` checkout, so the
script is host-agnostic:

```text
<anytime> -> /root/anytime
```

The x86 image is `mural:x86-cu132`. To time a new stack without overwriting
engines from the old TRT 8.x image, run with a fresh power mode:

```bash
PMODE=pmode_x86_132 ./docker/run_x86.sh
```

Then, inside the container:

```bash
cd /root/anytime/MURAL/tools
. env.sh
```

If you change `pcdet` sources after the image was built, recompile from inside
the container. The helper is shared by both platforms; pass the matching
architecture:

```bash
CUDA_ARCH=8.6 /root/anytime/MURAL/docker/setup_mural_jp72.sh
```

### Shell group names

`docker/mural_entrypoint.sh` wraps the NVIDIA entrypoint and names any
supplementary GIDs inherited from the host that are missing from the image
(for example Jetson's `debug` 982 and `render` 993). Without this, every
interactive shell prints `groups: cannot find name for group ID <gid>` from
`/etc/bash.bashrc`. The shim is host-agnostic: it reads `/proc/self/status` and
appends `host-gid-<gid>` entries to `/etc/group` at startup, and falls back to
a plain `exec` if the NVIDIA entrypoint is absent.

Note: MURAL's `.gitignore` ignores `*.sh` globally, with an explicit
`!docker/*.sh` exception added for the container scripts (older checkouts may
still need `git add -f docker/*.sh` once).

## Old JetPack 6 images

`Dockerfile` (Jetson) and the previous `Dockerfile.x86` are the original
JetPack 6 / CUDA 12.x build files. `Dockerfile.x86` has been replaced by the
CUDA 13.2 version above; `Dockerfile` is kept only for reproducing the old
JetPack 6 image and is not compatible with JetPack 7.2.
