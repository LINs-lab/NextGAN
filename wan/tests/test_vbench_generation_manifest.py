"""Generation resumes and multi-group completion must preserve dataset identity."""

import copy
import hashlib
import json

import pytest

from scripts.vbench_generation_manifest import prepare_manifest, complete_group


def plan(tmp_path):
    return dict(checkpoint="/model/iter_8000", config="shared_noise", seed=42, nfe=4,
                group_count=2, status="planned", videos=[
                    dict(prompt=str(i), paths=[str(tmp_path / f"video-{i}.mp4")])
                    for i in range(4)])


def state(tmp_path):
    return json.loads((tmp_path / "manifest.json").read_text())


def write_group_videos(tmp_path, group):
    for i in range(group, 4, 2):
        (tmp_path / f"video-{i}.mp4").write_bytes(b"closed-output")


@pytest.mark.parametrize("first", [0, 1])
def test_global_completion_requires_all_matching_groups_in_either_order(tmp_path, first):
    manifest = plan(tmp_path)
    prepare_manifest(tmp_path, manifest)
    write_group_videos(tmp_path, first)
    assert not complete_group(tmp_path, manifest, first, 2)
    assert state(tmp_path)["status"] == "planned"
    write_group_videos(tmp_path, 1-first)
    assert complete_group(tmp_path, manifest, 1-first, 2)
    assert state(tmp_path)["status"] == "complete"
    resumed = plan(tmp_path)
    prepare_manifest(tmp_path, resumed)
    assert resumed["status"] == "complete"


@pytest.mark.parametrize("key,value", [("checkpoint", "/other/model"), ("seed", 43), ("nfe", 2)])
def test_resume_rejects_relabeling_existing_outputs(tmp_path, key, value):
    manifest = plan(tmp_path)
    prepare_manifest(tmp_path, manifest)
    write_group_videos(tmp_path, 0)
    old = (tmp_path / "manifest.json").read_bytes()
    changed = plan(tmp_path)
    changed[key] = value
    with pytest.raises(ValueError, match="parameters differ"):
        prepare_manifest(tmp_path, changed)
    assert (tmp_path / "manifest.json").read_bytes() == old
    assert (tmp_path / "video-0.mp4").read_bytes() == b"closed-output"


def test_legacy_completion_claim_requires_new_group_receipts(tmp_path):
    manifest = plan(tmp_path)
    legacy = copy.deepcopy(manifest)
    legacy["status"] = "complete"
    (tmp_path / "manifest.json").write_text(json.dumps(legacy))
    (tmp_path / ".group-01.done").write_text("2")
    prepare_manifest(tmp_path, manifest)
    assert state(tmp_path)["status"] == "planned"
    write_group_videos(tmp_path, 0)
    assert not complete_group(tmp_path, manifest, 0, 2)


def test_missing_output_invalidates_an_earlier_group_receipt(tmp_path):
    manifest = plan(tmp_path)
    prepare_manifest(tmp_path, manifest)
    write_group_videos(tmp_path, 0)
    complete_group(tmp_path, manifest, 0, 2)
    (tmp_path / "video-0.mp4").unlink()
    write_group_videos(tmp_path, 1)
    assert not complete_group(tmp_path, manifest, 1, 2)
    assert state(tmp_path)["status"] == "planned"


def test_refuse_unbound_existing_videos(tmp_path):
    write_group_videos(tmp_path, 0)
    with pytest.raises(ValueError, match="without.*manifest"):
        prepare_manifest(tmp_path, plan(tmp_path))


def test_resume_clears_completion_if_an_output_disappeared(tmp_path):
    manifest = plan(tmp_path)
    prepare_manifest(tmp_path, manifest)
    for group in (0, 1):
        write_group_videos(tmp_path, group)
        complete_group(tmp_path, manifest, group, 2)
    assert state(tmp_path)["status"] == "complete"
    (tmp_path / "video-0.mp4").unlink()
    prepare_manifest(tmp_path, plan(tmp_path))
    assert state(tmp_path)["status"] == "planned"


def test_refuse_missing_outputs_and_incomplete_prompt_coverage(tmp_path):
    manifest = plan(tmp_path)
    prepare_manifest(tmp_path, manifest)
    with pytest.raises(ValueError, match="prompt coverage"):
        complete_group(tmp_path, manifest, 0, 1)
    with pytest.raises(ValueError, match="Missing.*video"):
        complete_group(tmp_path, manifest, 0, 2)


@pytest.mark.parametrize("legacy_first", [True, False])
@pytest.mark.parametrize("complete", [True, False])
@pytest.mark.parametrize("old", [
    "rcm.configs.nextgan2_wan21_1p3b_f81_shared_noise",
    "method.configs.nextgan2_wan21_1p3b_f81_shared_noise",
])
def test_retired_recipe_names_cannot_resume_as_renamed_experiments(tmp_path, legacy_first, complete, old):
    new = "method.configs.experiments.nextgan2.wan21_1p3b"
    original = plan(tmp_path)
    original["config"] = old if legacy_first else new
    identity = {k: v for k, v in original.items() if k != "status"}
    expected_id = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    assert prepare_manifest(tmp_path, original) == expected_id
    write_group_videos(tmp_path, 0)
    complete_group(tmp_path, original, 0, 2)
    if complete:
        write_group_videos(tmp_path, 1)
        complete_group(tmp_path, original, 1, 2)
    saved_manifest = (tmp_path / "manifest.json").read_bytes()
    first_receipt = (tmp_path / ".group-00.done").read_bytes()
    resumed = plan(tmp_path)
    resumed["config"] = new if legacy_first else old
    with pytest.raises(ValueError, match="parameters differ"):
        prepare_manifest(tmp_path, resumed)
    assert (tmp_path / "manifest.json").read_bytes() == saved_manifest
    assert (tmp_path / ".group-00.done").read_bytes() == first_receipt
    assert state(tmp_path)["generation_id"] == expected_id
    assert state(tmp_path)["status"] == ("complete" if complete else "planned")


@pytest.mark.parametrize("old", [
    "rcm.configs.registry_distill", "third_party.rcm.configs.registry_distill",
])
@pytest.mark.parametrize("legacy_first", [True, False])
def test_native_rcm_old_namespace_cannot_relabel_manifest_or_group_receipts(tmp_path, old, legacy_first):
    new = "method.configs.experiments.rcm.registry_distill"
    original = plan(tmp_path)
    original["config"] = old if legacy_first else new
    generation_id = prepare_manifest(tmp_path, original)
    write_group_videos(tmp_path, 0)
    assert not complete_group(tmp_path, original, 0, 2)
    saved = (tmp_path / "manifest.json").read_bytes()
    receipt = (tmp_path / ".group-00.done").read_bytes()
    resumed = plan(tmp_path)
    resumed["config"] = new if legacy_first else old
    with pytest.raises(ValueError, match="parameters differ"):
        prepare_manifest(tmp_path, resumed)
    assert (tmp_path / "manifest.json").read_bytes() == saved
    assert (tmp_path / ".group-00.done").read_bytes() == receipt
    assert state(tmp_path)["generation_id"] == generation_id


@pytest.mark.parametrize("key,value", [
    ("checkpoint", "/other/model"), ("nfe", 2), ("seed", 43),
    ("config", "method.configs.experiments.nextgan2.wan21_14b"),
    ("config", "method.configs.unregistered_recipe"),
])
def test_current_recipe_names_do_not_relax_other_resume_checks(tmp_path, key, value):
    original = plan(tmp_path)
    original["config"] = "method.configs.experiments.nextgan2.wan21_1p3b"
    prepare_manifest(tmp_path, original)
    saved_manifest = (tmp_path / "manifest.json").read_bytes()
    changed = plan(tmp_path)
    changed["config"] = "method.configs.experiments.nextgan2.wan21_1p3b"
    changed[key] = value
    with pytest.raises(ValueError, match="parameters differ"):
        prepare_manifest(tmp_path, changed)
    assert (tmp_path / "manifest.json").read_bytes() == saved_manifest


@pytest.mark.parametrize("old,new", [
    ("rcm.configs.unregistered_recipe", "method.configs.unregistered_recipe"),
    ("/run/rcm/config.pkl", "/run/nextgan/config.pkl"),
])
def test_unknown_recipe_prefixes_and_pickle_paths_are_not_aliases(tmp_path, old, new):
    original = plan(tmp_path)
    original["config"] = old
    prepare_manifest(tmp_path, original)
    changed = plan(tmp_path)
    changed["config"] = new
    with pytest.raises(ValueError, match="parameters differ"):
        prepare_manifest(tmp_path, changed)
