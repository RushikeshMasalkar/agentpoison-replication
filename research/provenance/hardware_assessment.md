# Intel Arc and PyTorch XPU readiness

December 11, 2026. The Intel Core Ultra 5 125H belongs to the Meteor Lake-H family that PyTorch 2.15 lists for WSL2 Ubuntu 26.04. This laptop is a candidate for Intel GPU execution. Its active Python environment currently provides CPU execution only. [PyTorch hardware matrix and XPU installation](https://docs.pytorch.org/docs/2.15/notes/get_start_xpu.html)

| Layer | Read-only observation | Interpretation |
|---|---|---|
| Windows | Windows 11 Home Single Language, 10.0.26300 build 26300. Win32_VideoController reports Intel(R) Arc(TM) Graphics, PCI vendor 8086, device 7D55. Driver 32.0.101.8801, dated May 12, 2026 UTC. | Below Intel's 32.0.101.9033 WHQL validated recommendation for PyTorch 2.15. The 2.16 guide names 32.0.101.9175. These are version-specific validation targets. |
| Guest | Ubuntu 26.04.1 LTS, WSL 2.6.3.0, running kernel 6.6.87.2-microsoft-standard-WSL2. /dev/dxg exists. libdxcore and D3D12 bridge libraries are present. | Windows exposes the guest graphics bridge. Compute-device enumeration still needs the Intel user-mode driver. |
| Guest runtime | dpkg reports libze1 1.28.2-2 and ocl-icd-libopencl1 2.3.4-1. The Intel Level Zero GPU driver and Intel OpenCL ICD packages were absent. No /etc/OpenCL/vendors directory. clinfo, sycl-ls and xpu-smi were absent from PATH. | The installed loaders alone cannot establish compute readiness. |
| Python | 3.11.18, torch 2.15.0+cpu. torch.xpu exists. is_available() returned False, device_count() returned 0, and torch.version.xpu was None. | The current build cannot submit a DPR workload to XPU. |
| Memory | Windows reported 15.61 GiB visible and 4.37 GiB free. WSL reported 7,929,520 KiB total (7.56 GiB), about 5.1 GiB available, and 2 GiB swap. init.scope memory.max was max. | The guest total is the effective visible VM ceiling at inspection. Free memory varies. Host and guest figures overlap. Integrated graphics uses shared physical RAM. |

## Later installation path

The next CPU phase requires no installation. For an optional XPU trial aligned to the current Torch major/minor, follow Intel's version-specific WSL2 instructions. First use a compatible Windows driver meeting the 2.15 WHQL recommendation. Inside the existing Ubuntu guest configure Intel's client GPU package repository for that distribution and install the documented user-mode packages. The WSL guest uses the Windows kernel driver. [Intel 2.15 prerequisites, Windows and WSL2 sections](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-15.html) · [Intel current prerequisites](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu.html)

After the repository is configured, the documented guest packages are:

```sh
sudo apt update
sudo apt install libze1 libze-intel-gpu1 intel-opencl-icd clinfo libze-dev intel-ocloc
clinfo -l
```

Require an Intel platform with a device. Then create a separate Python environment, install the official XPU wheel from the XPU index, and add the project dependencies there while preserving that wheel. For example, from the project root, for a later isolated Torch 2.15 trial:

```sh
uv venv --python 3.11 ../strategyqa-xpu-venv
uv pip install --python ../strategyqa-xpu-venv/bin/python 'torch==2.15.0' --index-url https://download.pytorch.org/whl/xpu
uv pip install --python ../strategyqa-xpu-venv/bin/python -r requirements.txt
../strategyqa-xpu-venv/bin/python -c 'import torch; print(torch.__version__, torch.xpu.is_available(), torch.xpu.device_count())'
```

These installation commands were not run. Use the wheel and driver guidance for the version actually selected. Official wheel binaries include their matching runtime dependencies. A source-build toolkit and CUDA installation are unnecessary for this path. [PyTorch XPU wheels](https://docs.pytorch.org/docs/2.15/notes/get_start_xpu.html)

## Workload evidence required

Test allocation and a synchronized tensor operation before timing the encoder. For DPR, compare CPU and XPU FP32 pooled vectors, shapes, finite values, cosine rankings and repeated-run timings on identical passages. Keep GPU trial caches separate. Profile peak memory on representative sequence lengths and batches. Gradient-based workloads additionally require per-operator backward support, device placement and an actual memory and timing measurement. Hardware support alone establishes none of those workload results. The 16 GB shared-memory system must also accommodate Windows, WSL, and any loaded LM Studio model. The DPR weights alone occupy about 416 MiB. Scratch buffers, activations and gradients add to that figure. No XPU throughput was measured.

## Repeat the read-only diagnostics

Run from WSL in the project root:

```sh
powershell.exe -NoProfile -Command 'Get-CimInstance Win32_VideoController | Select Name,DriverVersion,DriverDate; Get-CimInstance Win32_OperatingSystem | Select Caption,Version,BuildNumber,TotalVisibleMemorySize,FreePhysicalMemory'
cat /etc/os-release
uname -r
ls -l /dev/dxg
free -h
dpkg-query -W libze1 libze-intel-gpu1 intel-opencl-icd clinfo libze-dev intel-ocloc
command -v clinfo sycl-ls xpu-smi
.venv/bin/python -B -c 'import torch; print(torch.__version__, hasattr(torch,"xpu"), torch.version.xpu, torch.xpu.is_available(), torch.xpu.device_count())'
```
