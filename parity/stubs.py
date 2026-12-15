"""Import SGLang's pure-Python parsers without torch: heavy packages are
replaced by modules whose attributes are inert placeholders."""
import importlib.abc, importlib.machinery, os, sys, types

# xgrammar's tvm_ffi would otherwise try to patch the placeholder torch.
os.environ.setdefault("TVM_FFI_DISABLE_TORCH_C_DLPACK", "1")

STUB = {"torch", "triton", "transformers", "sgl_kernel", "vllm",
        "zmq", "uvloop", "psutil", "setproctitle", "tiktoken",
        "outlines", "llguidance", "numba", "safetensors", "huggingface_hub",
        "PIL", "cv2", "einops", "flashinfer", "decord", "soundfile", "pybase64",
        "uvicorn", "fastapi", "starlette", "prometheus_client", "requests", "aiohttp",
        "openai_harmony", "blobfile", "modelscope", "compressed_tensors", "torchao"}

class _Any(types.ModuleType):
    __path__ = []
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        sub = self.__name__ + "." + name
        if sub in sys.modules:
            return sys.modules[sub]
        v = type(name, (object,), {"__init__": lambda s, *a, **k: None,
                                    "__call__": lambda s, *a, **k: None,
                                    "__class_getitem__": classmethod(lambda c, i: c)})
        setattr(self, name, v)
        return v

class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in STUB:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None
    def create_module(self, spec):
        m = _Any(spec.name)
        if spec.name == "torch":
            m.cuda = types.SimpleNamespace(
                is_available=lambda: False, Stream=type("Stream", (), {})
            )
        return m
    def exec_module(self, module):
        pass

sys.meta_path.insert(0, _Finder())
SGLANG = os.environ.get("SGLANG_PYTHON", "/home/user/ext/sglang/python")
sys.path.insert(0, SGLANG)

# Skip sglang/__init__.py (it imports the whole runtime): bare packages
# whose __path__ points at the real directories.
for _name, _dir in [("sglang", "sglang"), ("sglang.srt", "sglang/srt")]:
    _m = types.ModuleType(_name)
    _m.__path__ = [SGLANG + "/" + _dir]
    sys.modules[_name] = _m
