import math

import pipeline_manager as pm


class _Scheduler:
    def __init__(self, dynamic):
        self.config = {"use_dynamic_shifting": dynamic, "shift": 1.0}


class _Pipe:
    def __init__(self):
        self.calls = []

    def enable_lora(self):
        self.calls.append("enable")

    def set_adapters(self, names, adapter_weights):
        self.calls.append((names, adapter_weights))

    def disable_lora(self):
        self.calls.append("disable")


def test_dynamic_scheduler_shift_is_fixed_via_base_and_max():
    scheduler = _Scheduler(dynamic=True)
    pm.set_scheduler_shift(scheduler, 3.0)
    assert scheduler.config["base_shift"] == math.log(3.0)
    assert scheduler.config["max_shift"] == math.log(3.0)


def test_static_scheduler_uses_shift_key():
    scheduler = _Scheduler(dynamic=False)
    pm.set_scheduler_shift(scheduler, 3.0)
    assert scheduler.config["shift"] == 3.0


def test_enabling_lightning_clears_peft_disable_flag_first(monkeypatch):
    monkeypatch.setitem(pm._edit_group, "lightning_merged", False)
    monkeypatch.setitem(pm._edit_group, "lora_available", True)
    pipe = _Pipe()
    assert pm.set_edit_lightning(pipe, True) is True
    assert pipe.calls == ["enable", (["lightning"], [1.0])]
