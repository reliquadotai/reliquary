"""This build's bash harness is the reliquary-harness spec it pins, and that spec is the
verifiers it reproduces. Never skipped: the package is a dependency, and the upstream
files are checked whenever verifiers is installed (a miner, the sandbox bridge).

reliquary-harness's own tests hold the spec equal to the vendored verifiers b2e4e81
files; the digest pinned here covers that spec and the code that interprets it."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

from reliquary_harness.spec import BASH_SURFACE_V1, BASH_VF_B2E4E81, SPECS

from reliquary.environment import agentic_swe


def test_the_installed_harnesses_are_the_ones_this_build_pins():
    assert agentic_swe.HARNESS is BASH_VF_B2E4E81
    assert BASH_VF_B2E4E81.digest == agentic_swe.HARNESS_DIGEST
    assert agentic_swe.HARNESS_DIGESTS == {spec.key: spec.digest for spec in SPECS.values()}
    assert agentic_swe.harness_refusal() is None


def test_another_harness_digest_refuses_every_episode_job(monkeypatch):
    monkeypatch.setitem(agentic_swe.HARNESS_DIGESTS, BASH_VF_B2E4E81.key, "0" * 64)
    refusal = agentic_swe.harness_refusal()
    assert refusal and "this build needs" in refusal
    assert agentic_swe.episode_support_refusal(object(), need_verifiers=False) == refusal


def test_the_names_this_module_exports_are_the_specs():
    spec = BASH_VF_B2E4E81
    assert agentic_swe.BASH_HARNESS_TOOLS == spec.tools
    assert agentic_swe.BASH_SYSTEM_PROMPT == spec.system_prompt_for(("bash", "edit"))
    assert agentic_swe.PINNED_NETWORK_NOTICE == spec.network_notice["text"]
    assert agentic_swe.SUPPORTED_RENDERER == spec.renderer == "renderers:qwen38@0.1.11"
    assert agentic_swe.SUPPORTED_VERIFIERS == spec.upstream["verifiers"]


def test_an_installed_verifiers_is_the_one_the_spec_reproduces():
    found = importlib.util.find_spec("verifiers")
    if found is None:
        return                      # this process runs no verifiers code to drift from
    root = Path(found.origin).resolve().parent
    for relative, sha in BASH_VF_B2E4E81.upstream["files"].items():
        assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == sha, relative


def _pin(spec, digest=None):
    return {"id": spec.id, "version": spec.version, "digest": digest or spec.digest}


def test_a_pinned_harness_is_served_only_at_its_digest_and_variants_only_per_lease():
    refusal = agentic_swe.harness_pin_refusal
    assert refusal(None, variants=False) is None
    assert refusal(_pin(BASH_VF_B2E4E81), variants=False) is None
    assert refusal(_pin(BASH_SURFACE_V1), variants=True) is None
    assert "an RL lease's, not a corpus job's" in refusal(_pin(BASH_SURFACE_V1), variants=False)
    assert "this build serves" in refusal(_pin(BASH_SURFACE_V1, "f" * 64), variants=True)
    assert "not one this build serves" in refusal({"id": "openhands", "version": "1", "digest": "0" * 64},
                                                  variants=True)
    assert agentic_swe.harness_of(None) is BASH_VF_B2E4E81
    assert agentic_swe.harness_of(_pin(BASH_SURFACE_V1)) is BASH_SURFACE_V1


def test_a_lease_variant_is_its_nonces_lease_and_prompt_alone():
    from types import SimpleNamespace

    lease = lambda **kw: SimpleNamespace(**{"nonce": "ab" * 32, "lease_id": "L1", "prompt_idx": 7, **kw})
    v = agentic_swe.lease_variant
    assert v(BASH_VF_B2E4E81, SimpleNamespace()) == 0          # no axes: no draw, nothing read
    assert v(BASH_SURFACE_V1, lease()) == v(BASH_SURFACE_V1, lease(checkpoint=3, hotkey="x"))
    draws = {v(BASH_SURFACE_V1, lease(nonce=f"{i:064x}")) for i in range(64)}
    assert draws == {0, 1, 2, 3}


def test_a_contract_at_the_previous_harness_release_is_still_served():
    """reliquary-harness d680d5e added terminus-2@1 and moved every digest without changing
    what the earlier specs render: a job pinning one of them at 7d559fd keeps running."""
    for key, previous in agentic_swe.PREVIOUS_HARNESS_DIGESTS.items():
        harness_id, version = key.split("@")
        for digest in previous:
            assert digest != agentic_swe.HARNESS_DIGESTS[key]
            assert agentic_swe.harness_pin_refusal(
                {"id": harness_id, "version": version, "digest": digest}, variants=True) is None
    assert agentic_swe.harness_pin_refusal(
        {"id": "terminus-2", "version": "1", "digest": "0" * 64}, variants=False) is not None


def test_openenv_mcp_vl_v2_is_served_and_jobs_pinned_before_it_still_are():
    from reliquary_harness.spec import OPENENV_MCP_VL_V1, OPENENV_MCP_VL_V2

    pin = {"id": OPENENV_MCP_VL_V2.id, "version": OPENENV_MCP_VL_V2.version, "digest": OPENENV_MCP_VL_V2.digest}
    assert agentic_swe.harness_pin_refusal(pin, variants=False) is None
    # An openenv-mcp-vl@1 job created under client 6b0c7d2 keeps being served, with the same tokens.
    before = {"id": OPENENV_MCP_VL_V1.id, "version": "1",
              "digest": "8f5673bc6e471c49f4b6779bb045c2a31f817a131ae6bee70e307cdb6ac7e71d"}
    assert agentic_swe.harness_pin_refusal(before, variants=False) is None


# Every digest this build served at client ff8d1af (current and earlier releases), copied
# as literals: a client release moves the current digests, never what this build serves.
SERVED_BEFORE_NATIVE = {
    "bash-vf-b2e4e81@1": (
        "e7a3e4a2585633810e4dd34955043809c6ee0f16edfc723ebe66be0ac572e65d",
        "8d06c5b67d66f485ffd9b5f91f0ae9ba50bac44e356ecf496c35699f08077047",
        "bd525fc46c4e60fbd84f81bd838d30a0b0c7aaebf06ced6009e1ff98e01b44db",
        "7c1b83934f8aaaf40a0153a2a2d6491d70a47fcb0557e6ed3ec179ebcbc8a671",
        "d5ac836122c87977e54e3c526be1d147e12984a196acabc69b8ac2be7769347a",
    ),
    "bash-surface@1": (
        "8f257364f158d6b7b639ba43441e5c46c2e5c26d0f3ad0201a9f78244e0e0c09",
        "462072d9f9c687143fa34efc7360bafc06f973eeac9bfd5b4635bd97d1e6411a",
        "314c6aa110e14693601428e1453f9a8c2000d81e55797d33019716f5533588fc",
        "2d85f6f558aee5562ecd8ab87a30ffeb25f3964e1f8efc3074b8b58d5f0d4d6a",
        "8ac9c9d3706d0c35f964db4ac9d2513f2f552adb4777c15fc5b28eaf1d886d54",
    ),
    "mini-swe@2": (
        "b4702b2c2705cece3ae1b66e849a27bf1b293baf5d42801c33f706d6a28b51ef",
        "fe4532f2ee3dd84b51ed95bb584dddda81d9642bbf9746b0291963ac8ca06840",
        "a5781e46a65c0946268e807f60f00cb5f8ad0294bcfc594c1fd00b2f61be5131",
        "07a3307889c7bdf3515188a639c4d8b0595e404c9f0b33e1fb9d10515c033b6c",
        "5c42a7a5c8307d40517011673142b00eab05673f050a06b9d62e5b863123f084",
    ),
    "openhands-xml@1": (
        "05e7f0e2b3b86fbedb940f306f431e0f361b9fe4fd2b45de0565b024813b559a",
        "082b9eda680c93c9968e1e4bf937ce971d4bb51552a348bb8de9bfbc3d06b573",
        "7a1f3e53de177a6052c5e3db3cb95ebcbae82a247a3e9ba52ca0891075e353da",
        "0cc510fdb4d7e5cb39e98f2eda76fdae17a231dff129df0ff498aa9e0927a955",
        "2ceb7a5c2ffa60bd0f056564b11305225a3bbabab470bee26f7938ff99165c8c",
    ),
    "claude-code@1": (
        "41af08a6e01e941036fe08528250ba94191af1b2c469165ac56e27a2fc758c83",
        "03c9cb858f9e237a9e6517c9a3595689ce7a18e689a2ded68d711f6ee984a3ab",
        "080e2ac61d11e874027f90909ed63026163ffba30373249e4a979a264c4750c1",
        "dc3d44fef42ef71d59796e4580fe0ad3c6be84b5afc90230e301f299503ca2d2",
        "133ad6d2ad5bb1a14d1aac00964d567fd81629b2c31272f30d708892a0146cff",
    ),
    "codex@1": (
        "feb0775067269c404cfac5bdbcf3ed78de25e4999859cc4a0e37b72147e105cb",
        "c42e66d3d6f5868190f966f89abc52f462e4eb0fa9f6f85b2bd7a96abed85062",
        "7cb438670d58f8541e20836f6d1a5e6d6283fc775b4aeacf06519535db755d30",
        "f7db03395895adc9f0ce989acc351327741e0ccbfe1aea6efd485596c3f587d5",
        "d61eb71c02916ecbbdc6e182c9a35f9c86db1711081c42129b21522362e7d315",
    ),
    "terminus-2@1": (
        "e4213a43a6b337e299db3b70f5be2e8e05e89ee31929e6e674b52b7d2674fdac",
        "b23b532d5af904d941b73a2ef315c44cd0dc9a8d12305d8b13df6f5a392656b3",
        "8fd495c868dbd36d5cea92e57da963cfb006f2e390ce71fa90489b22af0f53e5",
        "c431b5888a579fc5dc1de45d1d85178be22d0b40ca7d8d6b1d95f58b913e8a18",
        "b2d034bfaaaf69ce2501cc2aa93c62b52677ed1eeae5a12755d2849394145632",
    ),
    "openenv-step@1": (
        "cd6916859d8757361f1ee818ffd33765b511ab3659c2f09564ccb279e81d4855",
        "40868aec511a491ab25a3cc059d75a7a232955cd17372fdf2271623f3c037b7d",
        "76236db5a4c12a9425ef244c5405efd17686a8bddf3f323cd24e54da03f9a9ea",
        "51198ec20b9e5243dfad1a1bae174b2accb2a530318991eef152e7e1af2cac27",
    ),
    "openenv-step-vl@1": (
        "0d574ed562a4677dc10a08182ffed1ebfa25561253d39a1f2b30070af6750f2b",
        "841dcb2a4b34d57bd3e821f5b22c8b2ec3ba38da620ce07876ac0c72996484e5",
        "7ea1c3f454aa35b1b75f87dc187404d7347f0ebb97bf4fd7134b3c6e53fa6e76",
    ),
    "openenv-step@2": (
        "72c42d75047a496f6b1a8d24ca0262addc5c58e216729bfa5a551c064d9f1442",
        "37650d98dfca5391680b01da59bf08f0c262654bb252d754cf9dc399bc509d73",
    ),
    "openenv-step-vl@2": (
        "dfad83a7ba1c154eea0885607d330d982be8a1a6e13661e435d0afbbd97e93ce",
        "82dac251071c79cf25ca1a9268ac2200a17e85d1510e8c435e1a99eeaf1352f1",
    ),
    "openenv-mcp@1": (
        "c941212535809253dc5b2aeaf408677e049d4de66e1d7a496d3b260c0308b389",
        "3da5c97ebbf85794fa215855c3b439197dc9ecf39b35f23f7e316e4d080b61e6",
    ),
    "openenv-mcp-vl@1": (
        "b85ea2df27959fa493c4120c635f3777953330f9cde790e1b7635a5af0ac4a96",
        "8f5673bc6e471c49f4b6779bb045c2a31f817a131ae6bee70e307cdb6ac7e71d",
    ),
    "openenv-mcp-vl@2": (
        "44bfd0b6a61e2abd84e39a7cb6a66b0976e274d78cfbbf00509d3ed3a60a6444",
    ),
}


def test_every_digest_served_today_is_still_served():
    assert sum(map(len, SERVED_BEFORE_NATIVE.values())) == 51
    for key, digests in SERVED_BEFORE_NATIVE.items():
        harness_id, version = key.split("@")
        for digest in digests:
            pin = {"id": harness_id, "version": version, "digest": digest}
            assert agentic_swe.harness_pin_refusal(pin, variants=True) is None, (key, digest)
            assert digest in agentic_swe.PREVIOUS_HARNESS_DIGESTS[key]
    assert set(SERVED_BEFORE_NATIVE) == set(agentic_swe.HARNESS_DIGESTS)


def test_native_is_served_at_each_family_digest(monkeypatch):
    from reliquary_harness.families import FAMILIES
    from reliquary_harness.native import NATIVE_V1

    # The harness knows qwen4 (60488cf); this build does not serve its native@1 yet
    assert set(agentic_swe.NATIVE_DIGESTS) == {"qwen38", "qwen35"} and set(FAMILIES) == {"qwen38", "qwen35", "qwen4"}
    for family, digest in agentic_swe.NATIVE_DIGESTS.items():
        assert digest == NATIVE_V1.digest_for(family)
        pin = {"id": NATIVE_V1.id, "version": NATIVE_V1.version, "digest": digest}
        assert agentic_swe.harness_pin_refusal(pin, variants=False) is None
        assert agentic_swe.harness_pin_refusal(pin, variants=True) is None
        assert agentic_swe.harness_of(pin) is NATIVE_V1
    stale = {"id": NATIVE_V1.id, "version": NATIVE_V1.version, "digest": "f" * 64}
    assert "this build serves" in agentic_swe.harness_pin_refusal(stale, variants=True)
    # A native digest of a legacy spec, or the reverse, is not served.
    assert agentic_swe.harness_pin_refusal(
        {**stale, "digest": agentic_swe.HARNESS_DIGEST}, variants=True) is not None
    assert agentic_swe.harness_pin_refusal(
        {"id": "bash-vf-b2e4e81", "version": "1", "digest": agentic_swe.NATIVE_DIGESTS["qwen38"]},
        variants=True) is not None
    # An install whose native@1 moved is not this build's harness.
    monkeypatch.setitem(agentic_swe.NATIVE_DIGESTS, "qwen35", "0" * 64)
    refusal = agentic_swe.harness_refusal()
    assert refusal and "native@1" in refusal and "qwen35" in refusal
