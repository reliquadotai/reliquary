"""What an agentic SWE corpus job pins, and the prompt source behind it.

The bash harness itself (system prompt, tool specs, call filter, network notice, the
Qwen3.8 turn renderer) is `reliquary_harness`'s `BASH_VF_B2E4E81` spec, the one
definition miners and validators import; the names below are that spec's, re-exported
for this module's callers. `renderers`, `verifiers` and `reliquary_swe` are optional:
imported inside functions only.
"""

from __future__ import annotations

import functools
import importlib
import importlib.metadata
import json
import logging
import subprocess
import threading
from collections.abc import Sequence
from types import SimpleNamespace

from reliquary_harness import qwen as _harness_qwen
from reliquary_harness.spec import (
    BASH_SURFACE_V1, CLAUDE_CODE_V1, CODEX_V1, MINI_SWE_V2, OPENENV_STEP_V1, OPENENV_STEP_V2, OPENENV_STEP_VL_V1,
    OPENENV_STEP_VL_V2, OPENENV_MCP_V1, OPENENV_MCP_VL_V1, OPENENV_MCP_VL_V2, OPENHANDS_XML_V1,
    TERMINUS_2_V1,
    VERIFIERS_COMMIT,
    get_spec,
)
from reliquary_harness.native import NATIVE_V1
from reliquary_harness.spec import BASH_VF_B2E4E81 as HARNESS
from reliquary_harness.variant import variant_count, variant_index

from reliquary.environment.agentic.types import EpisodeTask
from reliquary.shared.dist_commit import dist_commit as _dist_commit

logger = logging.getLogger(__name__)

HARNESS_DIGEST = "3e93822a055fc52b34a5dc588eadb10d3acbceb90f57c40317e93b68a9bc224e"
"""The bash harness this build renders, checks and mines with (`HARNESS.digest`): an
installed reliquary-harness with another digest is not this build's harness."""
HARNESS_DIGESTS = {
    HARNESS.key: HARNESS_DIGEST,
    BASH_SURFACE_V1.key: "1a9e3ba965d981b799f7d3347e188470acd62d1c12a394c6befceb7787e586ba",
    MINI_SWE_V2.key: "9b93e01162701b1ad20d8a5dcf5b43c77b2c36e0ea989b9faff54d5cf8c26676",
    OPENHANDS_XML_V1.key: "90e871610e75964957e90a71470ca7bc5c64631e3d1b3c2e000b34d2557a944d",
    CLAUDE_CODE_V1.key: "6175eff4233c089f5085681853991b39a539f15813f896ee9f163b54a73bcdaa",
    CODEX_V1.key: "1c3e7b6cb741440ded4ff3e9e13471bbeb2a35d4e59ebc95e6eb293726e52d95",
    TERMINUS_2_V1.key: "aa30f3838ac81e0dbee886df76c42ea6d941935c53d3c3ae3259e71675303aba",
    OPENENV_STEP_V1.key: "62cb4aff36b2719d82d8dc792ff3fd4133592d0dfb33895629a34019e3eedfef",
    OPENENV_STEP_VL_V1.key: "386286aa1ebcfafa725a11d4d8e10325b84766cd001f07482bd829505859690e",
    OPENENV_STEP_V2.key: "d2662b8c92076743ed1389f37344ce63c71ed2fa029561264062961fadfbae04",
    OPENENV_STEP_VL_V2.key: "5dcc73d83b124e0a95f5c473a09a0b965e771ee4b1ec5b03d9fb4ed0d44c03cf",
    OPENENV_MCP_V1.key: "df0a4dc26d55c5beb3af138c015a9b5ec3ce4a55dcfcf7ff0b3f8ae59d2158e4",
    OPENENV_MCP_VL_V1.key: "5c4f142571ad7c2328b31516cf7c06258f02424615c135cc1cc4f8f29147570e",
    OPENENV_MCP_VL_V2.key: "878f0bcb5d81157586dd98105176d3478637154b4e5953fbe66215a5b524bb85",
}
"""Every legacy harness spec this build serves, by `id@version`, at the digest it was built against
(reliquary-sandbox-client ad84192). A job or an RL episode env names one with `{id, version, digest}`; one naming
none is `bash-vf-b2e4e81@1`."""
PREVIOUS_HARNESS_DIGESTS = {
    HARNESS.key: (
        "e7a3e4a2585633810e4dd34955043809c6ee0f16edfc723ebe66be0ac572e65d",
        "8d06c5b67d66f485ffd9b5f91f0ae9ba50bac44e356ecf496c35699f08077047",
        "bd525fc46c4e60fbd84f81bd838d30a0b0c7aaebf06ced6009e1ff98e01b44db",
        "7c1b83934f8aaaf40a0153a2a2d6491d70a47fcb0557e6ed3ec179ebcbc8a671",
        "d5ac836122c87977e54e3c526be1d147e12984a196acabc69b8ac2be7769347a",
    ),
    BASH_SURFACE_V1.key: (
        "8f257364f158d6b7b639ba43441e5c46c2e5c26d0f3ad0201a9f78244e0e0c09",
        "462072d9f9c687143fa34efc7360bafc06f973eeac9bfd5b4635bd97d1e6411a",
        "314c6aa110e14693601428e1453f9a8c2000d81e55797d33019716f5533588fc",
        "2d85f6f558aee5562ecd8ab87a30ffeb25f3964e1f8efc3074b8b58d5f0d4d6a",
        "8ac9c9d3706d0c35f964db4ac9d2513f2f552adb4777c15fc5b28eaf1d886d54",
    ),
    MINI_SWE_V2.key: (
        "b4702b2c2705cece3ae1b66e849a27bf1b293baf5d42801c33f706d6a28b51ef",
        "fe4532f2ee3dd84b51ed95bb584dddda81d9642bbf9746b0291963ac8ca06840",
        "a5781e46a65c0946268e807f60f00cb5f8ad0294bcfc594c1fd00b2f61be5131",
        "07a3307889c7bdf3515188a639c4d8b0595e404c9f0b33e1fb9d10515c033b6c",
        "5c42a7a5c8307d40517011673142b00eab05673f050a06b9d62e5b863123f084",
    ),
    OPENHANDS_XML_V1.key: (
        "05e7f0e2b3b86fbedb940f306f431e0f361b9fe4fd2b45de0565b024813b559a",
        "082b9eda680c93c9968e1e4bf937ce971d4bb51552a348bb8de9bfbc3d06b573",
        "7a1f3e53de177a6052c5e3db3cb95ebcbae82a247a3e9ba52ca0891075e353da",
        "0cc510fdb4d7e5cb39e98f2eda76fdae17a231dff129df0ff498aa9e0927a955",
        "2ceb7a5c2ffa60bd0f056564b11305225a3bbabab470bee26f7938ff99165c8c",
    ),
    CLAUDE_CODE_V1.key: (
        "41af08a6e01e941036fe08528250ba94191af1b2c469165ac56e27a2fc758c83",
        "03c9cb858f9e237a9e6517c9a3595689ce7a18e689a2ded68d711f6ee984a3ab",
        "080e2ac61d11e874027f90909ed63026163ffba30373249e4a979a264c4750c1",
        "dc3d44fef42ef71d59796e4580fe0ad3c6be84b5afc90230e301f299503ca2d2",
        "133ad6d2ad5bb1a14d1aac00964d567fd81629b2c31272f30d708892a0146cff",
    ),
    CODEX_V1.key: (
        "feb0775067269c404cfac5bdbcf3ed78de25e4999859cc4a0e37b72147e105cb",
        "c42e66d3d6f5868190f966f89abc52f462e4eb0fa9f6f85b2bd7a96abed85062",
        "7cb438670d58f8541e20836f6d1a5e6d6283fc775b4aeacf06519535db755d30",
        "f7db03395895adc9f0ce989acc351327741e0ccbfe1aea6efd485596c3f587d5",
        "d61eb71c02916ecbbdc6e182c9a35f9c86db1711081c42129b21522362e7d315",
    ),
    TERMINUS_2_V1.key: (
        "e4213a43a6b337e299db3b70f5be2e8e05e89ee31929e6e674b52b7d2674fdac",
        "b23b532d5af904d941b73a2ef315c44cd0dc9a8d12305d8b13df6f5a392656b3",
        "8fd495c868dbd36d5cea92e57da963cfb006f2e390ce71fa90489b22af0f53e5",
        "c431b5888a579fc5dc1de45d1d85178be22d0b40ca7d8d6b1d95f58b913e8a18",
        "b2d034bfaaaf69ce2501cc2aa93c62b52677ed1eeae5a12755d2849394145632",
    ),
    OPENENV_STEP_V1.key: (
        "cd6916859d8757361f1ee818ffd33765b511ab3659c2f09564ccb279e81d4855",
        "40868aec511a491ab25a3cc059d75a7a232955cd17372fdf2271623f3c037b7d",
        "76236db5a4c12a9425ef244c5405efd17686a8bddf3f323cd24e54da03f9a9ea",
        "51198ec20b9e5243dfad1a1bae174b2accb2a530318991eef152e7e1af2cac27",
    ),
    OPENENV_STEP_VL_V1.key: (
        "0d574ed562a4677dc10a08182ffed1ebfa25561253d39a1f2b30070af6750f2b",
        "841dcb2a4b34d57bd3e821f5b22c8b2ec3ba38da620ce07876ac0c72996484e5",
        "7ea1c3f454aa35b1b75f87dc187404d7347f0ebb97bf4fd7134b3c6e53fa6e76",
    ),
    OPENENV_STEP_V2.key: (
        "72c42d75047a496f6b1a8d24ca0262addc5c58e216729bfa5a551c064d9f1442",
        "37650d98dfca5391680b01da59bf08f0c262654bb252d754cf9dc399bc509d73",
    ),
    OPENENV_STEP_VL_V2.key: (
        "dfad83a7ba1c154eea0885607d330d982be8a1a6e13661e435d0afbbd97e93ce",
        "82dac251071c79cf25ca1a9268ac2200a17e85d1510e8c435e1a99eeaf1352f1",
    ),
    OPENENV_MCP_V1.key: (
        "c941212535809253dc5b2aeaf408677e049d4de66e1d7a496d3b260c0308b389",
        "3da5c97ebbf85794fa215855c3b439197dc9ecf39b35f23f7e316e4d080b61e6",
    ),
    OPENENV_MCP_VL_V1.key: (
        "b85ea2df27959fa493c4120c635f3777953330f9cde790e1b7635a5af0ac4a96",
        "8f5673bc6e471c49f4b6779bb045c2a31f817a131ae6bee70e307cdb6ac7e71d",
    ),
    OPENENV_MCP_VL_V2.key: (
        "44bfd0b6a61e2abd84e39a7cb6a66b0976e274d78cfbbf00509d3ed3a60a6444",
    ),
}
"""The same specs at the earlier releases this build still serves, newest first: reliquary-sandbox-client ff8d1af
(before ad84192 scoped each digest to the modules its spec loads, which moved every digest once), 6b0c7d2 (before
openenv-mcp-vl@2), 1fa9e9a (before openenv-step@2 and openenv-mcp@1), 4ed09e9 (before openenv-step-vl@1) and
370802b (before openenv-step@1). A release that moves a digest without changing what a spec renders or parses keeps
the earlier digest served: a contract pinning it (jobs created before the release) is still served, with the same
tokens."""
NATIVE_DIGESTS = {
    "qwen38": "f4931446753766c52d8f71f038e7f9027bb740143902fc531bea85f4fc233925",
    "qwen35": "c4d910396b842e87b16d2972525777ad8321de7f4cccdfc347f4625c0fe2bdb1",
}
"""`native@1` by model family (`NATIVE_V1.digest_for(family)`): a contract pins its order model's family's.
The digest covers the harness modules and the family entry, not `reliquary_sandbox.observation.render_content`,
which shapes a reliquary-tools/3 tool message: that is pinned by `reliquary-tools/3` and the client commit
(`reliquary.sandbox.SANDBOX_COMMIT`)."""
TRANSLATED_TOOL_SETS = (("bash",), ("bash", "edit"))
"""The tools an episode offers for a translated code scaffold (codex, claude-code, openhands, terminus, mini) to play
on: it calls bash (and edit) through its own tools."""

SUPPORTED_RENDERER = HARNESS.renderer
RENDERERS_VERSION = SUPPORTED_RENDERER.rsplit("@", 1)[1]
SUPPORTED_VERIFIERS = VERIFIERS_COMMIT

BASH_SENTENCE = HARNESS.system_prompt["fragments"]["bash"]
EDIT_SENTENCE = HARNESS.system_prompt["fragments"]["edit"]
BASH_SYSTEM_PROMPT = HARNESS.system_prompt_for(("bash", "edit"))
BASH_HARNESS_TOOLS: tuple[dict, ...] = HARNESS.tools
# The restricted-network notice (verifiers' dialects/base.py CAPABILITY_NOTICE): its
# interception appends it to the first user message of every request whose runtime
# restricts egress, which the replay episode config always does (`block: ["*"]`). The
# validator's render ALWAYS uses the spec's text (ruling P13); the miner refuses to mine
# when its verifiers differs (`agentic_episode.network_notice_refusal`).
PINNED_NETWORK_NOTICE = HARNESS.network_notice["text"]
pinned_tool_calls = _harness_qwen.pinned_tool_calls


def harness_tools(tools) -> tuple[dict, ...]:
    """The tool specs the bash harness sends for `tools` (bash always, edit optionally):
    the renderer must parse with exactly these, since parameter coercion follows their
    schemas. Order and repeats do not matter; an unknown name, or edit without bash, is
    refused."""
    return HARNESS.tool_specs(tools)


def harness_system_prompt(tools) -> str:
    return HARNESS.system_prompt_for(tools)


def with_network_notice(content: str) -> str:
    """`append_user_notice` on a string user message."""
    return HARNESS.with_network_notice(content)


def harness_refusal() -> str | None:
    """Why the installed reliquary-harness is not this build's harness, or None."""
    for key, pinned in HARNESS_DIGESTS.items():
        installed = get_spec(*key.split("@", 1)).digest
        if installed != pinned:
            return (f"reliquary-harness {key} is installed with digest {installed}, "
                    f"this build needs {pinned}")
    for family, pinned in NATIVE_DIGESTS.items():
        try:
            installed = NATIVE_V1.digest_for(family)
        except ValueError as exc:
            return f"reliquary-harness {NATIVE_V1.key} has no {family} digest ({exc})"
        if installed != pinned:
            return (f"reliquary-harness {NATIVE_V1.key} is installed with {family} digest {installed}, "
                    f"this build needs {pinned}")
    return None


def _served_digests(key: str) -> tuple[str, ...] | None:
    """The digests this build serves harness `key` at (None: not a harness it serves)."""
    if key == NATIVE_V1.key:
        return tuple(NATIVE_DIGESTS.values())
    if key in HARNESS_DIGESTS:
        return (HARNESS_DIGESTS[key], *PREVIOUS_HARNESS_DIGESTS.get(key, ()))
    return None


def harness_pin_refusal(pin, *, variants: bool) -> str | None:
    """Why this build cannot serve a contract naming harness `pin` (`{id, version, digest}`,
    or None for the compatibility harness), or None. Any harness this build serves plays on
    any task (corpus, eval, RL window or lease). `variants`: whether the caller draws a
    surface variant per episode from a validator seed (an RL lease does; a corpus job or an
    RL window has none, so a harness with variants is refused there). A refusal to serve,
    never a judgment."""
    refusal = harness_refusal()
    if refusal or pin is None:
        return refusal
    key = f"{pin['id']}@{pin['version']}"
    served = _served_digests(key)
    if served is None:
        return f"harness {key} is not one this build serves ({sorted([*HARNESS_DIGESTS, NATIVE_V1.key])})"
    if pin["digest"] not in served:
        shown = ", ".join(served if key == NATIVE_V1.key else served[:1])
        return f"the contract pins harness {key} at {pin['digest']}, this build serves {shown}"
    if not variants and variant_count(get_spec(pin["id"], pin["version"])) != 1:
        return f"harness {key} draws surface variants per episode: an RL lease's, not a corpus job's"
    return None


def harness_of(pin):
    """The spec a contract names (`{id, version, digest}`; None: the compatibility harness).
    Callers checked it first (`harness_pin_refusal`)."""
    return HARNESS if pin is None else get_spec(pin["id"], pin["version"])


def job_harness(job):
    """The spec a corpus or eval job's episodes play (`episode.harness_spec`; none: the
    compatibility harness)."""
    return harness_of(getattr(getattr(job, "episode", None), "harness_spec", None))


def job_turn_renderer(job, checkpoint_dir: str) -> QwenTurnRenderer:
    """The turn renderer of a signed job: its tools, in its harness. The miner, the intake
    and the export all build this one. A native job's is `NativeRenderers`: each episode renders its record 0."""
    pin = getattr(job.episode, "harness_spec", None)
    if is_native_pin(pin):
        return NativeRenderers(pin, checkpoint_dir)
    return load_turn_renderer(checkpoint_dir, tools=job.episode.sandbox.tools, spec=job_harness(job),
                              tool_parameters=episode_tool_parameters(job.episode))


def episode_tool_parameters(episode):
    """What a job's harness shows beside its tools: openenv-step@2's action schema, openenv-mcp@1's env tools."""
    tools = getattr(episode, "mcp_tools", None)
    return list(tools) if tools is not None else getattr(episode, "action_schema", None)


def policy_harness_pin(policy):
    """An episode env policy's harness pin (`EpisodeEnvPolicy.harness_pin`), None when it names none."""
    pin = getattr(policy, "harness_pin", None)
    return pin() if callable(pin) else None


def lease_variant(spec, lease, digest: str | None = None) -> int:
    """The surface variant every episode of an RL lease plays: drawn from the lease's draw
    nonce (the validator's secret-derived, the miner cannot choose it), the lease and its
    prompt, so the 16 rollouts of a group share it and both sides compute it alone. A spec
    without axes has variant 0 only. `digest`: the one the job pins (default: the installed
    spec's), hashed in place of the installed one, so a miner still at an earlier client draws
    as the validator does."""
    if variant_count(spec) == 1:
        return 0
    drawn = spec if digest is None else SimpleNamespace(variants=spec.variants, digest=digest)
    return variant_index(drawn, seed=str(lease.nonce), engagement=f"rl-lease:{lease.lease_id}",
                         task_index=int(lease.prompt_idx))


def policy_harness_choices(policy) -> tuple:
    """((pin, weight), ...) an episode env policy plays: a weighted mix in its block's order, else its one
    harness (None: the compatibility harness) at weight 1."""
    choices = getattr(policy, "harness_choices", None)
    return tuple(choices()) if callable(choices) else ((policy_harness_pin(policy), 1),)


def policy_reads_images(policy) -> bool:
    """Whether any harness `policy` may draw shows the model images (a vision native family, or a VL harness):
    its miner's engine must then take image turns."""
    for pin, _ in policy_harness_choices(policy):
        spec = harness_of(pin)
        if _native_family(pin).vision if spec.native else spec.observation.get("images"):
            return True
    return False


def policy_default_harness(policy):
    """The spec of a policy's first harness: its only one, or its mix's first (the renderer a check builds
    before any lease; every harness of one tokenizer stops on the same ids)."""
    return harness_of(policy_harness_choices(policy)[0][0])


def _draw_digest(pin) -> str:
    """The digest a lease's draws hash for `pin`: today's when it pins today's (native@1 has one per family); for
    an earlier digest, the last release's (`PREVIOUS_HARNESS_DIGESTS[key][0]`, newest first), which its miners
    have installed while they lag behind the validators."""
    earlier = PREVIOUS_HARNESS_DIGESTS.get(harness_of(pin).key, ())
    return earlier[0] if pin["digest"] in earlier else pin["digest"]


def _mix_digest(pin) -> str:
    """A mix entry's digest in the draw (`_draw_digest`)."""
    return _draw_digest(pin)


def harness_mix_index(choices, lease) -> int:
    """Which harness of a weighted mix an RL lease plays: `H(nonce ‖ engagement ‖ prompt ‖ mix) mod Σ
    weights`, each part length-prefixed, the mix being its (key, digest, weight) list. Drawn from the lease's
    draw nonce (the validator's secret-derived), so the miner cannot choose it, both sides compute it alone,
    and the 16 rollouts of a group share it. One harness: 0."""
    import hashlib

    if len(choices) == 1:
        return 0
    mix = json.dumps([[harness_of(pin).key, _mix_digest(pin), int(weight)] for pin, weight in choices],
                     separators=(",", ":")).encode()
    digest = hashlib.sha256()
    for part in (str(lease.nonce).encode(), f"rl-lease:{lease.lease_id}".encode(),
                 str(int(lease.prompt_idx)).encode(), b"harness-mix", mix):
        digest.update(len(part).to_bytes(8, "big") + part)
    point = int.from_bytes(digest.digest(), "big") % sum(int(weight) for _, weight in choices)
    for index, (_, weight) in enumerate(choices):
        if point < int(weight):
            return index
        point -= int(weight)
    raise AssertionError("unreachable: the point is below the weights' sum")


def lease_surface(policy, lease):
    """(spec, variant) every episode of an RL lease plays: the mix's harness drawn for the lease (its only
    one without a mix), then that harness's surface variant (`lease_variant`)."""
    choices = policy_harness_choices(policy)
    pin = choices[harness_mix_index(choices, lease)][0]
    spec = harness_of(pin)
    return spec, lease_variant(spec, lease, None if pin is None else _draw_digest(pin))


def harness_value_refusal(value, tools=None) -> str | None:
    """Why this build cannot serve an RL episode block's `harness`: one pin (None: the compatibility
    harness), or a weighted mix whose every harness it must serve; or None. `tools`: the block's; a translated
    code scaffold plays only on bash (+ edit)."""
    pins = [{k: v for k, v in entry.items() if k != "weight"} for entry in value] \
        if isinstance(value, list) else [value]
    for pin in pins:
        refusal = harness_pin_refusal(pin, variants=True) or (None if tools is None else _scaffold_refusal(pin, tools))
        if refusal:
            return refusal
    return None


def _scaffold_refusal(pin, tools) -> str | None:
    spec = harness_of(pin)
    if spec.translated and tuple(sorted(set(tools))) not in TRANSLATED_TOOL_SETS:
        return f"{spec.key} plays bash (+ edit), not an episode offering {sorted(set(tools))}"
    return None


def policy_harness_refusal(policy) -> str | None:
    """`harness_value_refusal` of a typed policy (every harness it may draw)."""
    for pin, _ in policy_harness_choices(policy):
        refusal = harness_pin_refusal(pin, variants=True)
        if refusal:
            return refusal
    return None


def installed_env_commit() -> str | None:
    return _dist_commit("reliquary-swe")


def installed_verifiers_commit() -> str | None:
    return _dist_commit("verifiers")


def _renderers_version() -> str | None:
    try:
        return importlib.metadata.version("renderers")
    except importlib.metadata.PackageNotFoundError:
        return None


def episode_support_refusal(episode, *, need_verifiers: bool, served_prompts: bool = False) -> str | None:
    """Why this binary cannot serve `episode`, or None. ``need_verifiers`` for
    the processes that run episodes (miner, grade executor)."""
    pin = getattr(episode, "harness_spec", None)
    refusal = harness_pin_refusal(pin, variants=False)
    if refusal:
        return refusal
    if getattr(episode, "sandbox", None) is None and harness_of(pin) is not HARNESS:
        # The legacy Docker replay runs verifiers' own bash harness (step 7 retires it).
        return f"a replay (non signed_sandbox) job plays {HARNESS.key} only, not {harness_of(pin).key}"
    # A native pin renders with its digest's model family's renderer; any other with the bash harness's.
    renderer = _native_family(pin).renderer if is_native_pin(pin) else SUPPORTED_RENDERER
    if episode.renderer != renderer:
        return f"episode.renderer {episode.renderer!r} is not {renderer!r}"
    if episode.verifiers != SUPPORTED_VERIFIERS:
        return f"episode.verifiers {episode.verifiers} is not the supported {SUPPORTED_VERIFIERS}"
    if _renderers_version() != RENDERERS_VERSION:
        return f"renderers {RENDERERS_VERSION} is not installed (found {_renderers_version()})"
    if getattr(episode, "is_customer", False) or (served_prompts and getattr(episode, "is_bridged", False)):
        # no package of the env here: its frozen tasks, or the prompts its order control renders, are read instead
        installed = episode.env.version
    else:
        installed = (installed_env_commit() if episode.env.package == "reliquary-swe"
                     else _dist_commit(episode.env.package))
    if installed != episode.env.version:
        return (f"{episode.env.package} is installed at {installed}, the job pins "
                f"{episode.env.version}")
    if need_verifiers and installed_verifiers_commit() != SUPPORTED_VERIFIERS:
        return (f"verifiers is installed at {installed_verifiers_commit()}, "
                f"the job pins {SUPPORTED_VERIFIERS}")
    return None


class SweSource:
    """SWE-smith tasks by source index: the instance id and the user prompt,
    nothing else (a full task set costs over 5 GB of memory as tasks)."""

    __slots__ = ("_rows",)

    def __init__(self, rows: Sequence[tuple[str, str]]) -> None:
        self._rows = tuple(rows)

    def __len__(self) -> int:
        return len(self._rows)

    def instance_id(self, index: int) -> str:
        return self._rows[index][0]

    def prompt(self, index: int) -> str:
        """The first user message as the model sees it: the task prompt plus
        verifiers' restricted-network notice (ruling P13)."""
        return with_network_notice(self._rows[index][1])

    def task_for(self, index: int) -> EpisodeTask:
        instance_id, prompt = self._rows[index]
        return EpisodeTask(id=instance_id, prompt=prompt, tools=())


@functools.lru_cache(maxsize=4)
def load_swe_source(num_images: int) -> SweSource:
    """The task set `reliquary-swe` builds for `num_images` (split train), in
    its own deterministic order: index i here is task i on every machine."""
    from reliquary_swe import corpus
    from reliquary_swe.taskset import PROMPT

    rows = corpus.load_swesmith_rows(num_images)
    return SweSource([(row.instance_id,
                       PROMPT.format(workdir=row.workdir, problem_statement=row.problem_statement))
                      for row in rows])


class SignedSweSource:
    """The prompts of a signed-sandbox job: the bridged task's prompt
    (`bridged_swe.prompt_of(split, index)`) exactly, with no restricted-network notice
    (the sandbox bridge runs the harness in a subprocess runtime, which adds none).

    `rows` is the job's `RowMap` (`reliquary.eval.rows.job_row_map`). An eval job's
    references map row `i` to `(rows.split, rows.index(i))`, and are checked to rebuild
    into the instances they name on first use. The identity reads row `i` of its split
    as itself, any row of it (a training job's SWE-smith rows, by index, as always: the
    job's own bounds are its ownership checks', not the source's)."""

    def __init__(self, rows, *, prompt_of=None, row_of=None) -> None:
        self.split, self.rows = rows.split, rows
        self._prompt_of = prompt_of
        self._row_of = row_of
        self._checked = rows.is_identity
        self._check_lock = threading.Lock()
        self._prompts = functools.lru_cache(maxsize=4096)(self._prompt)
        self._instance_ids = functools.lru_cache(maxsize=4096)(self._instance_id)

    def __len__(self) -> int:
        """The job's rows with references; the split's rows the bridge serves for the
        identity."""
        if not self.rows.is_identity:
            return len(self.rows)
        from reliquary.environment.bridged_swe import split_length

        return split_length(self.split)

    def __bool__(self) -> bool:
        return True                                   # `source or default`: never a length read

    def check(self) -> None:
        """That every row's reference rebuilds into the instance it names (ValueError
        naming the first that does not); once, and nothing to check for the identity."""
        if self._checked:
            return
        with self._check_lock:
            if not self._checked:
                self.rows.check_instances(self._source_instance_id)
                self._checked = True

    def task_ref(self, index: int):
        """The task row `index` runs (a `reliquary.eval.rows.TaskRef`): the session
        token's `(split, index)`."""
        from reliquary.eval.rows import TaskRef

        if self.rows.is_identity:
            return TaskRef(self.split, int(index), None)
        self.check()
        return self.rows.ref(int(index))

    def _index(self, index: int) -> int:
        return self.task_ref(index).index

    def _prompt(self, index: int) -> str:
        prompt_of = self._prompt_of
        if prompt_of is None:
            from reliquary.environment.bridged_swe import prompt_of
        return prompt_of(self.split, self._index(index))

    def prompt(self, index: int) -> str:
        return self._prompts(int(index))

    def instance_id(self, index: int) -> str:
        return self._instance_ids(int(index))

    def _instance_id(self, index: int) -> str:
        return self._source_instance_id(self.split, self._index(index))

    def _source_instance_id(self, split: str, index: int) -> str:
        row_of = self._row_of
        if row_of is None:
            from reliquary.environment.bridged_swe import row_of
        return row_of(split, int(index))[1].instance_id

    def task_for(self, index: int) -> EpisodeTask:
        return EpisodeTask(id=self.instance_id(index), prompt=self.prompt(index), tools=())


def _bridged_source(package: str, version: str, split: str, options_json: str, lock: str):
    from reliquary.environment.bridged_episode import BridgedEnvConfig, BridgedEpisodeSource

    return BridgedEpisodeSource(BridgedEnvConfig(
        environment=package, package=f"{package}=={version}", rl_split=split,
        options=json.loads(options_json), image_lock_sha256=lock))


_bridged_sources = functools.lru_cache(maxsize=8)(_bridged_source)


def bridged_source_for(package: str, split: str, bridge):
    """The installed bridged env `package` at `split`, built with the gateway's own options
    and checked against its image lock (`bridge`), as an RL run builds its bridged envs;
    one per (package, split, options, lock) and process."""
    return _bridged_sources(package, importlib.metadata.version(package), split,
                            json.dumps(bridge["options"], sort_keys=True, separators=(",", ":")),
                            bridge["image_lock_sha256"])


def episode_bridged_source(episode, *, read_tasks=None):
    """The task source an eval episode on a non-SWE package reads: the bridged env (`episode.bridge`), or a
    customer version's frozen tasks (`episode.customer`; `read_tasks`: `customer_episode_source`), checked
    against what the episode pins."""
    if getattr(episode, "is_customer", False):
        return customer_episode_source(episode, read_tasks=read_tasks)
    return bridged_source_for(episode.env.package, episode.env.split, episode.bridge)


def customer_episode_source(episode, *, read_tasks=None):
    """A customer version's frozen tasks at the identity the job pins; refused (ValueError) when its tasks or image
    are not the episode's. Where the env hub is installed (our hosts), its ``open_source``: the qualified record's
    tasks and image. Elsewhere (a miner), the tasks the order control serving the job sends
    (``read_tasks(env_id) -> bytes``, ``customer_env.frozen.job_tasks_reader``), as an RL miner builds a version's
    source (``bridged_episode.customer_source``)."""
    from reliquary.customer_env.hub import hub

    pinned = episode.customer
    found = hub()
    if found is not None:
        source = found.open_source(pinned["env_id"], env_package=episode.sandbox.env_package)
    elif read_tasks is not None:
        source = _controller_customer_source(episode, read_tasks)
    else:
        raise ValueError(f"{pinned['env_id']}: without the env hub, a version's tasks come from the order control "
                         f"serving its job (`corpus mine-agentic` reads them there)")
    if source.split != episode.env.split or source.tasks_sha256 != pinned["tasks_sha256"] \
            or source.image != pinned["image"]:
        raise ValueError(f"{pinned['env_id']}: its frozen tasks or image are not the ones the job pins")
    return source


def _controller_customer_source(episode, read_tasks):
    """A version's source without the hub: its tasks checked against the version's id (their sha256, which the job
    pins), and the job's image against its tasks: a version whose tasks name their own image (Harbor, an env
    server) pins none, any other pins one (the hub's source reads it from the version's record)."""
    from reliquary.customer_env.frozen import FrozenTasksUnavailable, FrozenTaskSource

    pinned = episode.customer
    env_id = pinned["env_id"]
    try:
        source = FrozenTaskSource(env_id, read_tasks(env_id), identity=episode.sandbox.env_package,
                                  image=pinned["image"])
        own_images = source.format in ("harbor", "openenv")
        named = all(source._declared(i).get("image") for i in range(len(source)))
    except FrozenTasksUnavailable as exc:
        raise ValueError(str(exc)) from exc
    if own_images != (pinned["image"] is None) or (own_images and not named):
        raise ValueError(f"{env_id}: the job's image does not fit its {source.format} tasks "
                         f"({'each names its own' if own_images else 'the version names one'})")
    return source


def job_customer_tasks(job):
    """A miner's reader of `job`'s customer version tasks (``job_tasks_reader``), or None (not a customer
    version, or no order control named). Ignored where the env hub is installed."""
    if not getattr(getattr(job, "episode", None), "is_customer", False):
        return None
    from reliquary.customer_env.frozen import job_tasks_reader

    return job_tasks_reader(job.job_id)


def job_served_prompts(job):
    """A miner's reader of a bridged (not customer) eval job's task prompts from its order control
    (``customer_env.frozen.job_prompts_reader``), or None: not such a job, or no control named (the order control
    itself, which renders them from the installed env)."""
    episode = getattr(job, "episode", None)
    if not getattr(episode, "is_bridged", False) or getattr(episode, "is_customer", False):
        return None
    from reliquary.customer_env.frozen import job_prompts_reader

    return job_prompts_reader(job.job_id)


def served_prompt_source(read):
    """``(prompt_of, row_of)`` over a control's served prompts (read once)."""
    served = read()
    if not served:
        from reliquary.customer_env.frozen import FrozenTasksUnavailable

        raise FrozenTasksUnavailable("the order control serves no task prompt")

    def prompt_of(split, index):
        found = served.get((str(split), int(index)))
        if found is None:
            raise ValueError(f"the order control serves no prompt for {split}:{index}")
        return found[0]

    def row_of(split, index):
        found = served.get((str(split), int(index)))
        if found is None:
            raise ValueError(f"the order control serves no task for {split}:{index}")
        return None, SimpleNamespace(instance_id=found[1])

    return prompt_of, row_of


_SERVED: dict[str, tuple] = {}


def job_prompt_service(job):
    """``(prompt_of, row_of)`` over the prompts `job`'s order control renders for it, or None: not a bridged eval
    job, no control named, or a control that does not serve them (an older one: the miner then needs the env
    package, as before). Read once per job and process."""
    read = job_served_prompts(job)
    if read is None:
        return None
    if job.job_id not in _SERVED:
        try:
            _SERVED[job.job_id] = served_prompt_source(read)
        except Exception as exc:  # noqa: BLE001 - unreachable, older or broken control: the install renders them
            logger.info("%s: the order control serves no task prompts (%s): the env package renders them",
                        job.job_id, exc)
            _SERVED[job.job_id] = None
    return _SERVED[job.job_id]


def job_signed_source(job, *, prompt_of=None, row_of=None, use_served: bool = True) -> SignedSweSource:
    """The one source of a signed-sandbox job, for its intake, grader, export and miner.

    An eval job (its prompt source names a frozen set of row references) maps row `i`
    to the set's `i`-th reference at the set's split, and is checked here against the
    bridged env (ValueError on a stale set). Any other job keeps its split's rows by
    index, as before. Build it once per job and process: the check reads every row."""
    from reliquary.eval.rows import job_row_map

    served = job_prompt_service(job) if use_served and prompt_of is None and row_of is None else None
    if served is not None:
        # A miner: the control renders the prompts; the set's instance ids still check them (``source.check``).
        prompt_of, row_of = served
    if getattr(job.episode, "is_bridged", False) and prompt_of is None and row_of is None:
        bridged = episode_bridged_source(job.episode, read_tasks=job_customer_tasks(job))

        def prompt_of(split, index):
            return bridged.prompt(index)

        def row_of(split, index):
            return None, SimpleNamespace(instance_id=bridged.instance_id(index))
    source = SignedSweSource(job_row_map(job), prompt_of=prompt_of, row_of=row_of)
    source.check()
    return source


def installed_env_package(package: str) -> str:
    """The `env_package` a gateway serving this install writes into record 0:
    `<distribution>==<version>+g<16 hex>.vfb<bridge version>`, the bridged identity
    (`bridged_env_package_of`), computed by reliquary-sandbox's own task registry over
    the taskset's installed files (one source of truth)."""
    from reliquary.environment.bridged_swe import installed_env_package as bridged

    return bridged(package)


def sandbox_support_refusal(episode, *, need_bridge: bool = False, read_tasks=None,
                            served_prompts: bool = False) -> str | None:
    """Why this process cannot serve a signed-sandbox `episode`, or None:
    SWE-smith at the 20 images the bridge serves (a `train` job; an eval job's split is
    served at its own count), reliquary-sandbox at the job's commit,
    the env package at the exact version and code digest record 0 will carry, and the
    verifiers bridge (always: every process reads the task through it; `need_bridge` is
    kept for callers), which must load the installed package (an editable install is
    refused here, as the gateway refuses it). `read_tasks`: a customer version's tasks on a miner
    (`job_customer_tasks`)."""
    from reliquary import sandbox as sandbox_support

    if getattr(episode, "sandbox", None) is None:
        return "the episode is not a signed_sandbox one"
    refusal = harness_pin_refusal(getattr(episode, "harness_spec", None), variants=False)
    if refusal:
        return refusal
    try:
        sandbox_support.require_sandbox()
    except sandbox_support.SandboxUnavailable as exc:
        return str(exc)
    from reliquary.corpus.job import BRIDGED_SWESMITH_IMAGES

    if (getattr(episode.env, "split", "train") == "train"
            and getattr(episode.env, "num_images", BRIDGED_SWESMITH_IMAGES)
            != BRIDGED_SWESMITH_IMAGES):
        return (f"a signed reliquary-swe job serves SWE-smith at its default "
                f"{BRIDGED_SWESMITH_IMAGES} images (the split the bridge serves)")
    refusal = sandbox_support.sandbox_commit_refusal(episode.sandbox.sandbox_commit)
    if refusal:
        return refusal
    if getattr(episode, "is_customer", False):
        return _customer_support_refusal(episode, read_tasks)
    if served_prompts and getattr(episode, "is_bridged", False):
        # The order control renders the task prompts (``job_served_prompts``) and the gateway runs the task: this
        # process needs no copy of the env package. Record 0 carries the gateway's identity, checked at intake.
        return None
    package = episode.env.package
    pinned = episode.sandbox.env_package
    try:
        installed = f"{package}=={importlib.metadata.version(package)}"
    except importlib.metadata.PackageNotFoundError:
        return f"{package} is not installed"
    if installed != pinned.rsplit("+g", 1)[0]:
        return f"{installed} is installed, the job pins {pinned}"
    try:
        importlib.import_module(package.replace('-', '_'))
    except Exception as exc:  # an import-time pin check raises RuntimeError, not ImportError
        return (f"{package.replace('-', '_')} cannot be imported ({type(exc).__name__}: {exc}): "
                f"install {package} at the job's commit")
    try:
        identity = installed_env_package(package)
    except Exception as exc:  # an unreadable install cannot be the pinned code
        return f"cannot compute the installed {package} identity ({exc})"
    if identity != pinned:
        return f"{identity} is installed, the job pins {pinned}"
    try:
        importlib.import_module("reliquary_sandbox_verifiers")
    except Exception as exc:  # the bridge refuses an unpinned verifiers with RuntimeError
        return f"the verifiers bridge cannot load: {exc}"
    try:
        if getattr(episode, "is_bridged", False):
            if tuple(episode.bridge["options"].get("tools") or ()) != tuple(episode.sandbox.tools):
                return "episode.bridge.options.tools is not episode.sandbox.tools"
            episode_bridged_source(episode)
        else:
            from reliquary.environment import bridged_swe

            bridged_swe.bridged_env()
    except Exception as exc:  # e.g. an editable install: the bridge serves packaged tasksets only
        return f"the bridge cannot serve the installed {package} ({type(exc).__name__}: {exc})"
    return None


def _customer_support_refusal(episode, read_tasks=None) -> str | None:
    """A customer version needs no package of the customer's: the gateway entry at the identity record 0 will
    carry (reliquary-sandbox's own; checked where the env hub is installed), and the version's frozen tasks as
    the job pins them."""
    from reliquary.customer_env.hub import hub

    try:
        found = hub()
        identity = found.gateway_env_package() if found is not None else None
    except Exception as exc:
        return f"the customer gateway entry cannot be loaded ({type(exc).__name__}: {exc})"
    # Without the hub (a miner) there is no local copy of the gateway entry to compare: the gateway writes its
    # identity into record 0, and the validator's intake refuses a record 0 that is not at the job's pin.
    if found is not None and identity != episode.sandbox.env_package:
        return f"{identity} is installed, the job pins {episode.sandbox.env_package}"
    try:
        customer_episode_source(episode, read_tasks=read_tasks)
    except Exception as exc:
        return f"the customer version cannot be served ({type(exc).__name__}: {exc})"
    return None


def _refused_span(exc: BaseException) -> BaseException:
    """A span the pinned parser raised on is refused as `bad_turns`."""
    from reliquary.corpus.checks import REASON_BAD_TURNS
    from reliquary.corpus.trajectory_parse import TrajectoryRefused

    if isinstance(exc, TrajectoryRefused):
        return exc
    return TrajectoryRefused(REASON_BAD_TURNS, {
        "why": "the pinned parser failed on a span", "error": type(exc).__name__})


class QwenTurnRenderer(_harness_qwen.QwenTurnRenderer):
    """`trajectory_parse.TurnRenderer` over the pinned `renderers` Qwen3.8
    renderer and a bash harness spec (default the compatibility one) in one of its surface
    variants: reliquary-harness's renderer, refusing a span the parser raises on with
    `TrajectoryRefused` (`bad_turns`)."""

    def __init__(self, renderer, tools=("bash", "edit"), *, spec=HARNESS, variant: int = 0,
                 tool_parameters=None) -> None:
        super().__init__(renderer, tools, spec=spec, variant=variant, refuse=_refused_span,
                         tool_parameters=tool_parameters)


def load_turn_renderer(checkpoint_dir: str, tools=("bash", "edit"), *, spec=None,
                       variant: int = 0, tool_parameters=None) -> QwenTurnRenderer:
    """The renderer the train client builds for this checkpoint
    (`create_renderer(load_tokenizer(model), Qwen38RendererConfig())`), over the
    job's tools, in `spec`'s surface `variant` (default: the compatibility harness)."""
    spec = spec or HARNESS
    return QwenTurnRenderer(_harness_qwen.build_renderer(checkpoint_dir, spec), tools=tools, spec=spec,
                            variant=variant, tool_parameters=tool_parameters)


def is_native_pin(pin) -> bool:
    return pin is not None and harness_of(pin).native


def _native_family(pin):
    """The model family a native pin's digest names (never the checkpoint's); ValueError for a pin this build
    does not serve."""
    return _pinned_family(pin["id"], pin["version"], pin["digest"])


@functools.lru_cache(maxsize=64)
def _pinned_family(harness_id: str, version: str, digest: str):
    # Cached: the check hashes the installed harness modules (~20 ms), and an install does not change.
    from reliquary_harness.families import get_family
    from reliquary_harness.spec import pinned_family

    refusal = harness_pin_refusal({"id": harness_id, "version": version, "digest": digest}, variants=True)
    if refusal:
        raise ValueError(refusal)
    return get_family(pinned_family(harness_id, version, digest))


@functools.lru_cache(maxsize=8)
def _native_base(checkpoint_dir: str, family: str):
    """The family's `renderers` renderer for a checkpoint, and the lock every episode renderer over it shares
    (HF tokenizers are not thread-safe): loaded once, not per episode."""
    from reliquary_harness.families import get_family

    return (_harness_qwen.build_renderer(checkpoint_dir, NATIVE_V1, family=get_family(family)),
            threading.RLock())


def _env_spec_of(record0):
    env_spec = record0.get("env_spec") if isinstance(record0, dict) else getattr(record0, "env_spec", None)
    if env_spec is None:
        raise ValueError("a native episode's record 0 carries no env spec (not a reliquary-tools/3 session)")
    return env_spec


def turn_renderer_for(pin, tools, checkpoint_dir: str, record0_body, *, tool_parameters=None, variant: int = 0):
    """The turn renderer of one episode played under harness `pin` (None: the compatibility harness). A native
    pin renders record 0's signed env spec (`record0_body`: its body, a mapping or `OpenBody`, or anything with
    its `env_spec`) in the pinned digest's model family: a `NativeTurnRenderer`. Any other pin is
    `load_turn_renderer(...)` exactly as before (record 0 unused). ValueError: a native pin this build does not
    serve, no record 0, or an invalid env spec."""
    if not is_native_pin(pin):
        return load_turn_renderer(checkpoint_dir, tools=tools, spec=harness_of(pin), variant=variant,
                                  tool_parameters=tool_parameters)
    from reliquary_harness.native import NativeTurnRenderer
    from reliquary_sandbox.env_spec import check_env_spec

    if record0_body is None:
        raise ValueError("a native episode is rendered from its record 0")
    if int(variant) != 0:
        raise ValueError(f"{NATIVE_V1.key} has no surface variant {variant}")
    family = _native_family(pin)
    env_spec = check_env_spec(_env_spec_of(record0_body))
    base, lock = _native_base(str(checkpoint_dir), family.name)
    renderer = NativeTurnRenderer(base, env_spec, family=family, refuse=_refused_span)
    renderer._lock = lock
    return renderer


class NativeRenderers:
    """What a job or policy under a native pin hands out where a legacy pin hands out its one turn renderer:
    each episode's renderer is built from its own signed record 0 (`for_record0`, `episode_renderer`). Before
    any record 0, only what the model family fixes is known: the stop ids, the turn terminator, whether
    images are read. Anything else (a prompt, a parse) needs the episode's renderer."""

    native = True

    def __init__(self, pin, checkpoint_dir: str) -> None:
        self.pin, self.checkpoint_dir = dict(pin), str(checkpoint_dir)
        self.spec = NATIVE_V1
        self.family = _native_family(self.pin)
        base, _ = _native_base(self.checkpoint_dir, self.family.name)
        stops = [int(t) for t in base.get_stop_token_ids()]
        self.terminator_id, self.stop_ids = stops[0], frozenset(stops)
        self._images = self.family.vision
        self.image_pad_id = int(base._token_id("<|image_pad|>")) if self.family.vision else None

    def for_record0(self, record0):
        return turn_renderer_for(self.pin, FUNCTIONS_TOOLS, self.checkpoint_dir, record0)


FUNCTIONS_TOOLS = ("functions",)


def episode_renderer(renderer, record0):
    """The renderer of one episode: a native job's or policy's (`NativeRenderers`) built from the episode's
    record 0, any other unchanged."""
    return renderer.for_record0(record0) if isinstance(renderer, NativeRenderers) else renderer


def is_native_renderer(renderer) -> bool:
    from reliquary_harness.native import NativeTurnRenderer

    return isinstance(renderer, (NativeTurnRenderer, NativeRenderers))


def episode_prompt_ids(renderer, prompt) -> list[int]:
    """The validator's own render of an episode's first prompt: the task prompt's, or a native episode's
    record 0 first message (its renderer takes no prompt)."""
    return list(renderer.initial_ids(None if is_native_renderer(renderer) else prompt))


def policy_pin(policy, spec=None):
    """The pin of `policy` that plays harness `spec` (None: its default, the first of its choices); for a mix
    with one harness under two pins, the first (every side reads it the same way). None: the compatibility
    harness, or a spec the policy does not name."""
    choices = policy_harness_choices(policy)
    if spec is None:
        return choices[0][0]
    return next((pin for pin, _ in choices if harness_of(pin).key == getattr(spec, "key", None)), None)
