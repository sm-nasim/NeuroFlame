"""NeuroFlame: conservation-constrained neural chemistry for CH4/O2 combustion."""
import os

# The A100 vGPU slice used in development has no CUDA VMM support; XLA needs this.
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_experimental_vmm_disabled=true")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
