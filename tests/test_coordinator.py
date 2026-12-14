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


PC = {"encode": 0.1, "denoise": 2.6, "decode": 0.4}     # 5070 Ti, tout résident
ALI = {"encode": 6.0, "denoise": 4.2, "decode": 0.7}    # 3070, encodeur sur CPU


async def simulate(estimates: dict[str, dict[str, float]], n_jobs: int) -> tuple[float, dict]:
    """Simulation à événements discrets : chaque worker demande du travail en continu
    et chaque tâche dure exactement l'estimation déclarée. Renvoie la durée du lot
    et le nombre de tâches faites par worker."""
    c, clock = make(heartbeat_timeout_s=1e9)
    for name, est in estimates.items():
        c.register(reg(name, **est))
    jobs = [c.submit(GenerateRequest(prompt=f"p{i}")) for i in range(n_jobs)]
    start = clock.t
    leases = {n: asyncio.create_task(c.lease(n, 1e6)) for n in estimates}
    running, done_by = {}, dict.fromkeys(estimates, 0)
    while True:
        for _ in range(5):
            await asyncio.sleep(0)
        for name, lease in list(leases.items()):
            if lease.done():
                task = leases.pop(name).result()
                running[name] = (task, clock.t + estimates[name][task.kind.value])
        if not running:
            break
        name, (task, end) = min(running.items(), key=lambda kv: kv[1][1])
        clock.t = end
        del running[name]
        c.complete(name, task.id, b"x", None)
        done_by[name] += 1
        leases[name] = asyncio.create_task(c.lease(name, 1e6))
    for lease in leases.values():
        lease.cancel()
    assert all(j.state == State.DONE for j in jobs)
    return clock.t - start, done_by


def test_anticipation_le_worker_lent_participe_et_le_lot_finit_plus_tot():
    async def scenario():
        # Régime établi : 32 jobs. Optimum théorique ≈ 1 / (1/3,1 + 1/10,9) = 2,41 s/image.
        alone, _ = await simulate({"pc": PC}, 32)
        both, done_by = await simulate({"pc": PC, "ali": ALI}, 32)
        assert done_by["ali"] > 0
        assert both < alone * 0.85, (alone, both, done_by)
        assert both / 32 < 2.6, both / 32
    run(scenario())


def test_anticipation_ali_encode_un_job_ulterieur():
    async def scenario():
        c, _ = make()
        c.register(reg("pc", **PC))
        c.register(reg("ali", **ALI))
        jobs = [c.submit(GenerateRequest(prompt=f"p{i}")) for i in range(8)]
        assert (await lease_now(c, "pc")).job_id == jobs[0].id
        # pc enchaîne ses jobs en ~3,1 s : dès le 3e, ali (6 s d'encodage) finirait
        # l'encodage avant que pc n'y arrive → il le prend tout de suite.
        task = await lease_now(c, "ali")
        assert task is not None and task.kind == StepKind.ENCODE
        assert task.job_id not in (jobs[0].id, jobs[1].id)
    run(scenario())


def test_pas_d_anticipation_si_la_file_est_courte():
    async def scenario():
        c, _ = make()
        c.register(reg("pc", **PC))
        c.register(reg("ali", **ALI))
        for i in range(2):
            c.submit(GenerateRequest(prompt=f"p{i}"))
        await lease_now(c, "pc")
        assert await lease_now(c, "ali") is None  # pc finit les deux avant ali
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


def test_job_confie_a_un_worker_qui_possede_le_modele():
    async def scenario():
        c, _ = make()
        c.register(Reg(name="pc", roles=ALL, model=MODEL, models=[MODEL]))
        c.register(Reg(name="ali", roles=ALL, model=MODEL, models=[MODEL, "klein-9b"]))
        c.submit(GenerateRequest(prompt="p", model="klein-9b"))
        assert await lease_now(c, "pc") is None  # pc n'a pas le fichier
        assert (await lease_now(c, "ali")) is not None  # ali le chargera
    run(scenario())


def test_changement_de_modele_evite_quand_c_est_possible():
    async def scenario():
        c, _ = make()
        est = {StepKind(k): v for k, v in {"encode": 1, "denoise": 3, "decode": 1}.items()}
        c.register(Reg(name="a", roles=ALL, model="m1", models=["m1", "m2"], switch_s=60,
                       estimates=est))
        c.register(Reg(name="b", roles=ALL, model="m2", models=["m1", "m2"], switch_s=60,
                       estimates={k: v * 2 for k, v in est.items()}))
        c.submit(GenerateRequest(prompt="p", model="m2"))
        # a est deux fois plus rapide, mais devrait charger m2 (60 s) : b, qui l'a déjà.
        assert await lease_now(c, "a") is None
        assert (await lease_now(c, "b")) is not None
    run(scenario())


def test_modele_different_ignore():
    async def scenario():
        c, _ = make()
        c.register(Reg(name="pc", roles=ALL, model="autre/modele"))
        c.submit(GenerateRequest(prompt="p"))
        assert await lease_now(c, "pc") is None
    run(scenario())


def test_voie_d_encodage_prepare_le_job_suivant_pendant_le_debruitage():
    async def scenario():
        c, clock = make()
        c.register(Reg(name="pc", roles=[StepKind.DENOISE, StepKind.DECODE], model=MODEL,
                       host="pc", estimates={StepKind.DENOISE: 5.0, StepKind.DECODE: 0.5}))
        c.register(Reg(name="pc.encodage", roles=[StepKind.ENCODE], model=MODEL, host="pc",
                       estimates={StepKind.ENCODE: 3.0}))
        jobs = [c.submit(GenerateRequest(prompt=f"p{i}")) for i in range(2)]
        enc1 = await lease_now(c, "pc.encodage")
        assert enc1.job_id == jobs[0].id
        clock.t += 3
        c.complete("pc.encodage", enc1.id, b"E", 3.0)
        den1 = await lease_now(c, "pc")
        assert (den1.job_id, den1.kind) == (jobs[0].id, StepKind.DENOISE)
        # Le GPU débruite le premier job : la voie CPU encode déjà le second.
        enc2 = await lease_now(c, "pc.encodage")
        assert (enc2.job_id, enc2.kind) == (jobs[1].id, StepKind.ENCODE)
    run(scenario())


def test_transfert_gratuit_entre_voies_d_une_meme_machine():
    c, _ = make()
    c.register(Reg(name="pc", roles=ALL, model=MODEL, host="pc"))
    c.register(Reg(name="pc.encodage", roles=[StepKind.ENCODE], model=MODEL, host="pc"))
    c.register(Reg(name="ali", roles=ALL, model=MODEL, host="ali"))
    c.register(Reg(name="vieux", roles=ALL, model=MODEL))  # sans machine déclarée
    assert not c._remote("pc.encodage", "pc")
    assert not c._remote(None, "pc")
    assert c._remote("pc.encodage", "ali")
    assert c._remote("vieux", "pc")
    assert c._remote("parti", "pc")


# --- Longs calculs : coordinateur figé, délai, résultat tardif -----------------------


def test_coordinateur_fige_ne_condamne_pas_ses_workers():
    async def scenario():
        c, clock = make(heartbeat_timeout_s=20)
        c.register(reg("pc"))
        c.submit(GenerateRequest(prompt="p"))
        task = await lease_now(c, "pc")
        c.reap(every_s=1.0)
        clock.t += 90  # tout le processus figé (calcul 3D du worker local…)
        c.reap(every_s=1.0)
        assert task.state == State.RUNNING and c.alive(c.workers["pc"])
        for _ in range(22):  # puis vraiment plus de nouvelles, faucheur à l'heure
            clock.t += 1
            c.reap(every_s=1.0)
        assert task.state == State.QUEUED
    run(scenario())


def test_delai_des_taches_depuis_la_derniere_progression():
    async def scenario():
        c, clock = make(lease_timeout_s=600, heartbeat_timeout_s=10_000)
        c.register(reg("pc"))
        c.submit(GenerateRequest(prompt="p"))
        task = await lease_now(c, "pc")
        clock.t += 500
        c.progress("pc", task.id, 0.5)
        clock.t += 500  # 1000 s au total, 500 s depuis la progression
        c.reap()
        assert task.state == State.RUNNING
        clock.t += 101
        c.reap()
        assert task.state == State.QUEUED and "délai dépassé" in c.jobs[task.job_id].error
    run(scenario())


def test_resultat_tardif_accepte_si_la_tache_n_a_pas_ete_reprise():
    async def scenario():
        c, clock = make(heartbeat_timeout_s=20)
        c.register(reg("pc"))
        job = c.submit(GenerateRequest(prompt="p"))
        task = await lease_now(c, "pc")
        clock.t += 21
        c.reap()
        assert task.state == State.QUEUED
        c.progress("pc", task.id, 0.9)  # le worker calculait toujours : il la reprend
        assert task.state == State.RUNNING and task.worker == "pc"
        c.complete("pc", task.id, b"E", 600.0)
        c.complete("pc", task.id, b"E", 600.0)  # envoi répété : sans effet
        assert task.state == State.DONE and task.attempts == 1
        assert job.tasks[1] in c.ready
    run(scenario())


def test_resultat_tardif_refuse_si_un_autre_l_a_reprise():
    async def scenario():
        c, clock = make(heartbeat_timeout_s=20)
        c.register(reg("pc"))
        c.register(reg("ali"))
        c.submit(GenerateRequest(prompt="p"))
        task = await lease_now(c, "pc")
        clock.t += 21
        c.heartbeat("ali", Heartbeat())
        c.reap()
        assert (await lease_now(c, "ali")).id == task.id
        with pytest.raises(CoordinatorError) as err:
            c.complete("pc", task.id, b"E", 1.0)
        assert err.value.status == 409 and task.worker == "ali"
    run(scenario())
