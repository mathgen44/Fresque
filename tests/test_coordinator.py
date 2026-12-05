"""Coordinateur : répartition, enchaînement des étapes, repli — sans GPU ni réseau."""

import asyncio

import pytest

from fresque.coordinator import Coordinator, CoordinatorError
from fresque.protocol import GenerateRequest, Heartbeat, State, StepKind, TaskFailure
from fresque.protocol import WorkerRegistration as Reg

ALL = [StepKind.ENCODE, StepKind.DENOISE, StepKind.DECODE]
MODEL = GenerateRequest(prompt="x").model


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make(**kw):
    clock = Clock()
    return Coordinator(clock=clock, **kw), clock


def reg(name, roles=ALL, **est):
    return Reg(name=name, roles=roles, model=MODEL,
               estimates={StepKind(k): v for k, v in est.items()})


async def lease_now(c, name):
    return await c.lease(name, 0.05)


def run(coro):
    return asyncio.run(coro)


def test_un_job_traverse_les_trois_etapes():
    async def scenario():
        c, _ = make()
        c.register(reg("pc"))
        job = c.submit(GenerateRequest(prompt="un phare"))
        for kind, payload in [("encode", b"E"), ("denoise", b"L"), ("decode", b"PNG")]:
            task = await lease_now(c, "pc")
            assert task.kind == kind
            if kind != "encode":
                assert c.assignment(task).input_url.endswith(task.input_blob)
            c.complete("pc", task.id, payload, 0.1)
        assert job.state == State.DONE
        assert c.image(job.id) == b"PNG"
        assert len(c.blobs) == 1  # intermédiaires libérés
    run(scenario())


def test_roles_respectes():
    async def scenario():
        c, _ = make()
        c.register(reg("ali", roles=[StepKind.ENCODE]))
        c.register(reg("pc", roles=[StepKind.DENOISE, StepKind.DECODE]))
        c.submit(GenerateRequest(prompt="p"))
        assert await lease_now(c, "pc") is None
        task = await lease_now(c, "ali")
        assert task.kind == StepKind.ENCODE
        c.complete("ali", task.id, b"E", 6.0)
        assert await lease_now(c, "ali") is None
        assert (await lease_now(c, "pc")).kind == StepKind.DENOISE
    run(scenario())


def _denoise_ready(c, prompt):
    """Soumet un job dont l'encodage est considéré comme déjà fait."""
    job = c.submit(GenerateRequest(prompt=prompt))
    enc, den = job.tasks[0], job.tasks[1]
    c.ready.remove(enc)
    enc.state, enc.output_blob = State.DONE, f"{enc.id}.out"
    den.input_blob = enc.output_blob
    c.ready.append(den)
    return job


def test_egalite_au_profit_du_worker_libre():
    async def scenario():
        c, _ = make()
        c.register(reg("pc", roles=[StepKind.DENOISE], denoise=2.5))
        c.register(reg("ali", roles=[StepKind.DENOISE], denoise=5.0))
        j1, j2 = _denoise_ready(c, "p1"), _denoise_ready(c, "p2")
        assert (await lease_now(c, "pc")).job_id == j1.id
        # pc occupé 2,5 s puis 2,5 s = 5 s ; ali libre : 5 s → égalité, ali le prend.
        assert (await lease_now(c, "ali")).job_id == j2.id
    run(scenario())


def test_tache_gardee_pour_un_worker_rapide_bientot_libre():
    async def scenario():
        c, clock = make()
        c.register(reg("pc", roles=[StepKind.DENOISE], denoise=2.5))
        c.register(reg("ali", roles=[StepKind.DENOISE], denoise=8.0))
        _denoise_ready(c, "p1")
        first = await lease_now(c, "pc")
        j2 = _denoise_ready(c, "p2")
        # pc fini dans 2,5 s puis 2,5 s = 5 s < 8 s sur ali : la tâche attend pc.
        assert await lease_now(c, "ali") is None
        clock.t += 2.5
        c.complete("pc", first.id, b"L", 2.5)
        assert (await lease_now(c, "pc")).job_id == j2.id
    run(scenario())


def test_worker_lent_libre_prend_la_tache_si_le_rapide_est_tres_occupe():
    async def scenario():
        c, clock = make()
        c.register(reg("pc", roles=[StepKind.ENCODE], encode=0.8))
        c.register(reg("ali", roles=[StepKind.ENCODE], encode=6.0))
        c.submit(GenerateRequest(prompt="a"))
        busy = await lease_now(c, "pc")
        assert busy is not None
        c.workers["pc"].reg.estimates[StepKind.ENCODE] = 30.0  # pc devenu très lent
        c.submit(GenerateRequest(prompt="b"))
        assert (await lease_now(c, "ali")) is not None
    run(scenario())


def test_repli_quand_un_worker_disparait():
    async def scenario():
        c, clock = make(heartbeat_timeout_s=20)
        c.register(reg("pc"))
        c.register(reg("ali"))
        job = c.submit(GenerateRequest(prompt="p"))
        task = await lease_now(c, "pc")
        assert task.worker == "pc"
        clock.t += 21  # pc ne donne plus signe de vie
        c.heartbeat("ali", Heartbeat())
        c.reap()
        retry = await lease_now(c, "ali")
        assert retry.id == task.id and retry.attempts == 2
        assert job.state == State.RUNNING
    run(scenario())


def test_worker_en_pause_ne_recoit_rien():
    async def scenario():
        c, _ = make()
        c.register(reg("pc"))
        c.heartbeat("pc", Heartbeat(paused=True, pause_reason="jeu"))
        c.submit(GenerateRequest(prompt="p"))
        assert await lease_now(c, "pc") is None
        c.heartbeat("pc", Heartbeat(paused=False))
        assert await lease_now(c, "pc") is not None
    run(scenario())


def test_tache_ratee_confiee_a_un_autre_worker():
    async def scenario():
        c, _ = make()
        c.register(reg("ali", encode=0.1))
        c.register(reg("pc", encode=5.0))
        c.submit(GenerateRequest(prompt="p"))
        task = await lease_now(c, "ali")
        c.fail("ali", task.id, TaskFailure(error="panne"))
        # ali est plus rapide, mais vient d'échouer : la tâche va à pc.
        assert await lease_now(c, "ali") is None
        assert (await lease_now(c, "pc")).id == task.id
    run(scenario())


def test_echecs_repetes_font_echouer_le_job():
    async def scenario():
        c, _ = make(max_attempts=2)
        c.register(reg("pc"))
        job = c.submit(GenerateRequest(prompt="p"))
        for _ in range(2):
            task = await lease_now(c, "pc")
            c.fail("pc", task.id, TaskFailure(error="CUDA out of memory"))
        assert job.state == State.FAILED
        assert "CUDA out of memory" in job.error
    run(scenario())


def test_resultat_d_un_autre_worker_refuse():
    async def scenario():
        c, _ = make()
        c.register(reg("pc"))
        c.register(reg("ali"))
        c.submit(GenerateRequest(prompt="p"))
        task = await lease_now(c, "pc")
        with pytest.raises(CoordinatorError):
            c.complete("ali", task.id, b"x", 1.0)
    run(scenario())


def test_modele_different_ignore():
    async def scenario():
        c, _ = make()
        c.register(Reg(name="pc", roles=ALL, model="autre/modele"))
        c.submit(GenerateRequest(prompt="p"))
        assert await lease_now(c, "pc") is None
    run(scenario())
