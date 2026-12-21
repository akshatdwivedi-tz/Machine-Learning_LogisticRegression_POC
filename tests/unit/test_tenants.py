"""Tenant id and path safety tests."""

from pathlib import Path

import pytest

from aitc.tenants import tenant_dir, validate_tenant_id


@pytest.mark.parametrize("bad", ["", "a", "../x", "..", "a/b", "a\\b", "Acme", "x" * 60, "-lead", "has space", "/abs"])
def test_bad_tenant_ids_are_rejected(bad: str) -> None:
    with pytest.raises(ValueError):
        validate_tenant_id(bad)


@pytest.mark.parametrize("good", ["acme", "synth-clean-large", "synth-clean-large__noise10", "t1"])
def test_good_tenant_ids_are_accepted(good: str) -> None:
    assert validate_tenant_id(good) == good


def test_tenant_dir_stays_inside_base_and_tenants_differ(tmp_path: Path) -> None:
    a, b = tenant_dir(tmp_path, "tenant-a"), tenant_dir(tmp_path, "tenant-b")
    assert a.parent == tmp_path.resolve() and b.parent == tmp_path.resolve() and a != b


def test_tenant_dir_rejects_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        tenant_dir(tmp_path, "../other")
