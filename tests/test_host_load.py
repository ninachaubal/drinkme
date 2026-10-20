"""probe's host-load sampler and the bench summary's warning threshold
(probe.HOST_LOAD_WARN_PER_CPU: the comment above it has the Strix Halo
runs it comes from). CPU only."""

from __future__ import annotations

import os

import pytest

from drinkme import probe


def test_load1_is_the_one_minute_average_or_none(monkeypatch):
    monkeypatch.setattr(os, "getloadavg", lambda: (3.14159, 2.0, 1.0))
    assert probe.load1() == 3.14

    def no_loadavg():
        raise OSError("no load average here")
    monkeypatch.setattr(os, "getloadavg", no_loadavg)
    assert probe.load1() is None


def test_record_host_load_keeps_each_arm_before_and_after(monkeypatch):
    loads = iter([4.0, 2.5])
    monkeypatch.setattr(probe, "load1", lambda: next(loads))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    report = {}
    probe.record_host_load(report, "stock", 1.25)
    probe.record_host_load(report, "compressed", 3.0)
    assert report["host_load"] == {"cpu_count": 32, "load1": {"stock": [1.25, 4.0], "compressed": [3.0, 2.5]}}


@pytest.mark.parametrize("load1, warned", [
    ({"stock": [1.4, 1.6], "compressed": [6.4, 6.4]}, None),          # at the line: quiet
    ({"stock": [1.4, 1.6], "compressed": [5.6, 8.2]}, ["compressed"]),  # the first biased run
    ({"stock": [14.5, 25.0], "twin": [27.5, 21.0]}, ["stock", "twin"]),
    ({"stock": [None, None]}, None),                                  # an OS without a load average
])
def test_the_warning_fires_above_a_fifth_of_the_cpus(load1, warned):
    host = {"cpu_count": 32, "load1": load1}
    w = probe.host_load_warning(host)
    if warned is None:
        assert w is None
    else:
        assert w is not None and f"{', '.join(warned)} {'was' if len(warned) == 1 else 'were'} timed" in w
        assert "over 6.4 = 0.2 x 32 CPUs" in w


def test_the_line_scales_with_the_cpu_count():
    host = {"cpu_count": 8, "load1": {"stock": [1.0, 2.0]}}
    assert probe.host_load_warning(host) is not None  # 2.0 > 0.2 x 8
    assert probe.host_load_warning({"cpu_count": 8, "load1": {"stock": [1.0, 1.6]}}) is None
    assert probe.host_load_warning(None) is None and probe.host_load_warning({"cpu_count": None}) is None


# ------------------------------------------- the host CPU and the GPU's clocks --

# a Modal container's /proc/cpuinfo under gVisor: the model name is hidden,
# the vendor, family, model and stepping are not (two processors shown)
GVISOR_CPUINFO = """processor\t: 0
vendor_id\t: GenuineIntel
cpu family\t: 6
model\t\t: 143
model name\t: unknown
stepping\t: 8
cpu MHz\t\t: 2000.000
flags\t\t: fpu vme hypervisor

processor\t: 1
vendor_id\t: GenuineIntel
cpu family\t: 6
model\t\t: 143
model name\t: unknown
stepping\t: 8
"""

ARM_CPUINFO = """processor\t: 0
BogoMIPS\t: 2000.00
CPU implementer\t: 0x41
CPU architecture: 8
CPU variant\t: 0x0
CPU part\t: 0xd4f
"""


def test_host_cpu_keeps_what_gvisor_leaves(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 21)
    cpu = probe.host_cpu(GVISOR_CPUINFO)
    assert {k: cpu[k] for k in ("vendor", "family", "model", "stepping", "model_name", "mhz", "processors",
                                "cpu_count")} == {"vendor": "GenuineIntel", "family": 6, "model": 143, "stepping": 8,
                                                  "model_name": "unknown", "mhz": 2000.0, "processors": 2,
                                                  "cpu_count": 21}
    assert probe.host_cpu_line(cpu) == "GenuineIntel family 6 model 143 stepping 8 ('unknown'), 21 CPUs"


def test_host_cpu_on_arm_and_without_a_cpuinfo(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 20)
    cpu = probe.host_cpu(ARM_CPUINFO)
    assert cpu["implementer"] == "0x41" and cpu["part"] == "0xd4f" and "family" not in cpu
    assert probe.host_cpu_line(cpu) == "implementer 0x41 part 0xd4f, 20 CPUs"
    assert probe.host_cpu_line(None) is None

    def no_cpuinfo(*a, **k):
        raise OSError("macOS")
    monkeypatch.setattr("builtins.open", no_cpuinfo)
    assert probe.host_cpu() is None


class _Smi:
    """subprocess.run for nvidia-smi: `outputs` maps the query string to
    (returncode, stdout); records each argv."""

    def __init__(self, outputs):
        self.outputs, self.calls = outputs, []

    def __call__(self, argv, **kw):
        import types

        self.calls.append(argv)
        query = argv[1].split("=", 1)[1]
        code, out = self.outputs.get(query, (6, ""))
        return types.SimpleNamespace(returncode=code, stdout=out)


QUERY = ",".join(probe.GPU_STATE_QUERY)


def test_gpu_state_parses_one_card_by_uuid():
    run = _Smi({QUERY: (0, "1980, 1980, 2619, 400.12, 700.00, 45, P0, 0x0000000000000004, Enabled\n")})
    s = probe.gpu_state("GPU-abc", run=run)
    assert s == {"clocks.sm": 1980, "clocks.max.sm": 1980, "clocks.mem": 2619, "power.draw": 400.12,
                 "power.limit": 700.0, "temperature.gpu": 45, "pstate": "P0", "clocks_event_reasons.active": 4,
                 "ecc.mode.current": "Enabled"}
    assert run.calls[0][-2:] == ["-i", "GPU-abc"]
    assert probe.gpu_state_line({"stock": [None, s]}) == "GPU after each arm's timed passes: stock 1980 MHz 400.12 W reasons 0x4"


def test_gpu_state_falls_back_to_the_old_field_name_and_reads_na():
    old = QUERY.replace("clocks_event_reasons.active", "clocks_throttle_reasons.active")
    run = _Smi({old: (0, "1410, 1410, 6251, 71.9, 72.00, 60, P0, 0x0000000000000000, [N/A]\n")})
    s = probe.gpu_state(run=run)
    assert s["clocks_event_reasons.active"] == 0 and s["ecc.mode.current"] is None
    assert len(run.calls) == 2 and run.calls[0][-1] == "0"  # index 0 without a uuid


def test_gpu_state_is_none_without_nvidia_smi_and_record_skips_it(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    assert probe.gpu_state(run=missing) is None
    report = {}
    monkeypatch.setattr(probe, "gpu_state", lambda uuid=None: None)
    probe.record_gpu_state(report, "stock", None)
    assert report == {}
    monkeypatch.setattr(probe, "gpu_state", lambda uuid=None: {"clocks.sm": 1755})
    probe.record_gpu_state(report, "stock", {"clocks.sm": 1980})
    assert report == {"gpu_state": {"stock": [{"clocks.sm": 1980}, {"clocks.sm": 1755}]}}
