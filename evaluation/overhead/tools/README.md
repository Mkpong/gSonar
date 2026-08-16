# Comparison tools — how to obtain and stage them

The overhead kits compare gSonar against three external tools. The binaries are
not shipped in this repository; build or download them as follows, then stage
them on the GPU node under `/tmp` (staged copies are lost on reboot — re-stage
after every reboot).

| file | source | location on the node |
|---|---|---|
| `ingero` | build from hanshal101/ingero @ commit **2595149** (mirror of v0.8.2.13) | `/tmp/ingero` |
| `libvgpu.so` | build from Project-HAMi/HAMi-core | `/tmp/libvgpu.so` |
| nsys | Nsight Systems **2026.1.3**, downloaded from NVIDIA | `/tmp/nsys-bin/2026.1.3/` |

Note: the Ubuntu apt build of nsys (2022.4) **captures nothing on CUDA 13** —
do not use it. Install 2026.1.3 and place it under `/tmp/nsys-bin/2026.1.3/`.

Staging onto the node (via the runner pod):

```bash
R=gsonar-runner
kubectl cp ingero     $R:/host/tmp/ingero
kubectl cp libvgpu.so $R:/host/tmp/libvgpu.so
kubectl exec $R -- chroot /host chmod +x /tmp/ingero
```

Note: gpuprobe (defective capture) and NVBit (no MPS support) were excluded
from the paper's table and are not part of this kit.
