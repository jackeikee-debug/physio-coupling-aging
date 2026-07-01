from physio_coupling import __version__
from physio_coupling import cleaning, networks, rewiring, survival, system_scores


def test_package_exposes_version():
    assert __version__ == "0.1.0"


def test_placeholder_modules_expose_expected_functions():
    assert callable(cleaning.filter_adults)
    assert callable(system_scores.zscore_aggregate_score)
    assert callable(networks.build_partial_correlation_network)
    assert callable(rewiring.covariance_likelihood_ari)
    assert callable(survival.fit_cox_model)
