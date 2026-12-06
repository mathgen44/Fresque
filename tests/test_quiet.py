import logging

from fresque import quiet


def test_masque_seulement_les_messages_connus(caplog):
    quiet.install()
    quiet.install()  # sans effet la deuxième fois
    logger = logging.getLogger("torch.utils.flop_counter")
    assert sum(isinstance(f, quiet._Hide) for f in logger.filters) == 1
    with caplog.at_level(logging.WARNING):
        logger.warning("triton not found; flop counting will not work for triton kernels")
        logger.warning("un vrai problème")
        logging.getLogger("diffusers.configuration_utils").warning(
            "The config attributes {'force_upcast': True} were passed to AutoencoderKLFlux2")
    assert [r.getMessage() for r in caplog.records] == ["un vrai problème"]
