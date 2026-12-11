# MURAL Docker images

## Jetson AGX Orin / JetPack 7.2

`Dockerfile.jp72` targets JetPack 7.2 (L4T r39.2, Ubuntu 24.04, CUDA 13.2.1,
TensorRT 10.16.x, Python 3.12). The MURAL repository is **not** cloned or
installed inside the runtime image. The host `anytime` folder is mounted at
`/root/anytime`, so the container uses the repository, dataset, and checkpoints
from the host.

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

The run script mounts:

```text
/home/dho/ASOYYIGIT/anytime -> /root/anytime
/var/lib/nvpmodel/status    -> /var/lib/nvpmodel/status
```

Then, inside the container:

```bash
cd /root/anytime/MURAL/tools
. env.sh
. do_calib.sh
. do_run_tests.sh
```

If you change `pcdet` sources after the image was built, recompile from inside
the container:

```bash
/root/anytime/MURAL/docker/setup_mural_jp72.sh
```

## Old JetPack 6 images

`Dockerfile` and `Dockerfile.x86` are the original JetPack 6 / x86 build files.
They are not compatible with JetPack 7.2.
