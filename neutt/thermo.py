# import jax, neutt; from neutt.thermo import Thermo, ETA0_DEFAULT
# th = Thermo(); f = jax.jit(lambda t: th.qed_plasma_deltas(t, th.solve_phie(t, 1.02, ETA0_DEFAULT), nlo=True))
# with jax.log_compiles(True): print(f(1.0)); print(f(0.9))

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp

from .constants import (ALPHA_FS, E_CHARGE3, ETA0_DEFAULT, HBAR, M_ELECTRON, MPL,
                        N_GAMMA, RATIO_TODAY_SM, T0CMB, ZETA3)
from .grid import gauss_laguerre_plain, legendre_canonical


class Thermo(eqx.Module):
    """
    The photon and e+e- plasma: its thermodynamics on fixed quadrature rules, and the
    background it gives the transport (the Hubble rate and dT_pl/dln a).

    The Gauss rules used by the energy-density, degeneracy and QED integrals are built
    once at construction and shared by every method. 

    Attributes
    ----------
    phie : float or "auto", optional
        Electron degeneracy mu_e/T_pl: a fixed value, or "auto" for charge neutrality
        with the baryons (``solve_phie``) at the live state. Default is 0.
    use_renorm : bool, optional
        Include the finite-temperature QED corrections to the equation of state. Default
        is True; False gives the decoupling-only N_eff.
    renorm_pdep : bool, optional
        Include the momentum-dependent O(alpha) QED terms. Default is True.
    qed_nlo : bool, optional
        Include the O(e^3) QED term. Default is True.
    N_qed : int, optional
        Number of Gauss-Laguerre nodes for the electron degeneracy and the QED
        corrections. Default is 80.
    N_free : int, optional
        Number of Gauss-Laguerre nodes for the free-gas equation of state. Default
        is 100.
    N_lg : int, optional
        Number of Gauss-Legendre nodes of the inner integral of the momentum-
        dependent self-energy. Default is 50.
    N_lag : int, optional
        Number of Gauss-Laguerre nodes of the inner integral of the momentum-dependent
        self-energy. Default is 100.
    ratio_today : float, optional
        T_gamma/T_cm after e+e- annihilation, which converts eta0 to the comoving
        baryon density. Default is the Standard-Model value. Traced, not static: a solve
        can replace it per call (``eqx.tree_at``) without recompiling.
    fd_cutoff : float, optional
        Occupation cutoff in E/T: occupations above it are set to zero. Default is 300.
    exp_max : float, optional
        Largest exponent kept in the free-gas occupations (exp(709.8) overflows float64).
        Default is 709.
    x_qed, w_qed : array
        Gauss-Laguerre nodes and weights, shape (N_qed,), with exp(x) folded into the
        weights so that sum(w f(x)) approximates the integral of f over [0, infinity).
        Built at construction; used by ``solve_phie`` and the QED integrals.
    x_free, w_free : array
        The same rule with N_free nodes, for the free-gas equation of state.
    t_lg, w_lg : array
        Gauss-Legendre nodes and weights on [-1, 1], shape (N_lg,), for the inner integral
        of the momentum-dependent self-energy below its singularity.
    t_lag, w_lag : array
        Gauss-Laguerre nodes and weights (exp(x) folded in), shape (N_lag,), for the tail
        of that inner integral.

    Methods
    -------
    rho_gamma(T)
        Photon energy density. Static.
    pressure_gamma(T)
        Photon pressure. Static.
    hubble(rho_tot)
        Hubble rate of a total energy density. Static.
    nb_over_Tcm3(eta0, ratio_today)
        Comoving baryon number density n_b/T_cm^3. Static.
    eta0_from_nb_tcm3(nb_tcm3, ratio_today)
        Present baryon-to-photon ratio of a comoving baryon density. Static.
    rho_nu_from_spectrum(grid, occ, T_cm)
        Neutrino energy density of a spectrum on the comoving grid. Static.
    neff_from_spectrum(grid, occ, T_cm, T_pl)
        N_eff of a spectrum. Static.
    rho_dr(delta_neff_init, T_cm)
        Energy density of inert dark radiation (LINX's Delt_Neff_init). Static.
    nb_tcm3(eta0)
        Comoving baryon number density at this model's ``ratio_today``.
    rho_electron(T, phi, m)
        Energy density of electrons and positrons.
    pressure_electron(T, phi, m)
        Pressure of electrons and positrons.
    plasma_eos(T, phi, m)
        Energy density, pressure and heat capacity at fixed phi of the photon and e+e-
        gas, without QED corrections.
    rho_plasma(T, phi, m)
        Energy density of the photon and e+e- gas, without QED corrections.
    pressure_plasma(T, phi, m)
        Pressure of the photon and e+e- gas, without QED corrections.
    drho_plasma_dT(T, m)
        Heat capacity of the photon and e+e- gas at zero degeneracy, without QED
        corrections.
    net_electron_number_over_T3(phi, mt)
        Net electron number density (n_e- - n_e+)/T^3.
    solve_phie(tplmev, tcmpl, eta0, q_baryon, m_e, n_newton)
        Electron degeneracy from charge neutrality with the baryons.
    get_eg_mass_renorm(tplmev, phie, m_e)
        Momentum-independent thermal self-energies of the electron and the photon.
    delta_me2(tplmev, phie, m_e)
        Electron thermal mass squared.
    delta_mg2(tplmev, phie, m_e)
        Photon thermal mass squared.
    get_e_mass_pdep(tplmev, phie, peps, m_e)
        Momentum-dependent thermal correction to the electron mass and its derivatives.
    qed_eos_corrections(tplmev, phie, m_e)
        Momentum-independent O(alpha) QED corrections to the equation of state.
    qed_eos_pdep_corrections(tplmev, phie, m_e)
        Momentum-dependent O(alpha) QED corrections to the e+e- equation of state.
    qed_eos_e3_pressure(tplmev, m_e)
        O(e^3) QED correction to the plasma pressure.
    qed_eos_e3_deltas(tplmev, m_e)
        O(e^3) QED corrections to the equation of state.
    qed_plasma_deltas(tplmev, phie, pdep, m_e, nlo)
        Total QED corrections to the energy density, pressure and heat capacity.
    phie_at(T_pl, T_cm, eta0, q_baryon, m_e)
        Electron degeneracy at a state, per the ``phie`` setting.
    eos(T_pl, T_cm, eta0, q_baryon, m_e)
        Energy density, pressure, drho/dT_pl at fixed T_cm and drho/dln a at fixed T_pl,
        with the QED corrections per the settings.
    background(T_pl, T_cm, rho_nu, drho_nu_dt, rho_dr, eta0, q_baryon, m_e)
        Hubble rate and dT_pl/dln a.

    Notes
    -----
    The free gas uses the bare electron mass. Finite-temperature QED enters as
    additive corrections to rho, P and drho/dT (``qed_plasma_deltas``) built from the
    thermal self-energies; folding the thermal mass into the free gas as well would
    double count.
    """

    N_qed: int = eqx.field(static=True)
    N_free: int = eqx.field(static=True)
    N_lg: int = eqx.field(static=True)
    N_lag: int = eqx.field(static=True)
    fd_cutoff: float = eqx.field(static=True)
    exp_max: float = eqx.field(static=True)
    x_qed: jnp.ndarray
    w_qed: jnp.ndarray
    x_free: jnp.ndarray
    w_free: jnp.ndarray
    t_lg: jnp.ndarray
    w_lg: jnp.ndarray
    t_lag: jnp.ndarray
    w_lag: jnp.ndarray
    ratio_today: float
    phie: float | str = eqx.field(static=True)
    use_renorm: bool = eqx.field(static=True)
    renorm_pdep: bool = eqx.field(static=True)
    qed_nlo: bool = eqx.field(static=True)

    def __init__(self, phie=0.0, use_renorm=True, renorm_pdep=True, qed_nlo=True,
                 N_qed=80, N_free=100, N_lg=50, N_lag=100, ratio_today=RATIO_TODAY_SM,
                 fd_cutoff=300.0, exp_max=709.0):
        if not (phie == "auto" or isinstance(phie, (int, float))):
            raise ValueError(f'phie must be a float or "auto", got {phie!r}')
        self.phie = phie if phie == "auto" else float(phie)
        self.use_renorm, self.renorm_pdep = bool(use_renorm), bool(renorm_pdep)
        self.qed_nlo = bool(qed_nlo)
        self.N_qed, self.N_free, self.N_lg, self.N_lag = int(N_qed), int(N_free), int(N_lg), int(N_lag)
        self.x_qed, self.w_qed = gauss_laguerre_plain(self.N_qed)
        self.x_free, self.w_free = gauss_laguerre_plain(self.N_free)
        self.t_lg, self.w_lg = legendre_canonical(self.N_lg)
        self.t_lag, self.w_lag = gauss_laguerre_plain(self.N_lag)
        self.ratio_today = ratio_today
        self.fd_cutoff, self.exp_max = float(fd_cutoff), float(exp_max)

    # ---- closed forms -------------------------------------------------------------------------

    @staticmethod # static methods can be called without needing to build the whole object
    def rho_gamma(T):
        """
        Photon energy density.

        Parameters
        ----------
        T : float or array
            Photon temperature in MeV.

        Returns
        -------
        float or array
            Units of MeV^4.
        """
        return jnp.pi**2 / 15.0 * T**4

    @staticmethod
    def pressure_gamma(T):
        """
        Photon pressure, rho_gamma/3.

        Parameters
        ----------
        T : float or array
            Photon temperature in MeV.

        Returns
        -------
        float or array
            Units of MeV^4.
        """
        return Thermo.rho_gamma(T) / 3.0

    @staticmethod
    def hubble(rho_tot):
        """
        Hubble rate.

        Parameters
        ----------
        rho_tot : float or array
            Total energy density in MeV^4.

        Returns
        -------
        float or array
            Units of s^-1.
        """
        return jnp.sqrt(8.0 * jnp.pi * rho_tot / (3.0 * MPL**2)) / HBAR

    @staticmethod
    def nb_over_Tcm3(eta0, ratio_today):
        """
        Comoving baryon number density n_b/T_cm^3.

        Set by today's baryon-to-photon ratio and the ratio of photon to comoving
        temperature after e+e- annihilation; constant throughout the evolution.

        Parameters
        ----------
        eta0 : float
            Present baryon-to-photon ratio.
        ratio_today : float
            T_gamma/T_cm after e+e- annihilation.

        Returns
        -------
        float
            Dimensionless.
        """
        n_b0 = eta0 * N_GAMMA * T0CMB**3
        T_cm0 = T0CMB / ratio_today
        return n_b0 / T_cm0**3

    @staticmethod
    def eta0_from_nb_tcm3(nb_tcm3, ratio_today):
        """
        Present baryon-to-photon ratio implied by a comoving baryon density; inverse of
        ``nb_over_Tcm3``.

        Parameters
        ----------
        nb_tcm3 : float
            Comoving baryon number density n_b/T_cm^3.
        ratio_today : float
            T_gamma/T_cm after e+e- annihilation.

        Returns
        -------
        float
            Dimensionless.
        """
        return nb_tcm3 / (N_GAMMA * ratio_today**3)

    @staticmethod
    def rho_nu_from_spectrum(grid, occ, T_cm):
        """
        Neutrino energy density of a spectrum on the comoving grid.

        rho_nu = T_cm^4/(2 pi^2) sum over flavours and nu/nubar of the quadrature of eps^3 f, with
        negative tail excursions clipped.

        Parameters
        ----------
        grid : EpsGrid
            The comoving-momentum grid eps = p/T_cm.
        occ : array
            Occupations f, shape (3, 2, N).
        T_cm : float
            Comoving temperature in MeV.

        Returns
        -------
        float
            Units of MeV^4.
        """
        eps = grid.abscissas
        w = grid.weights
        occ = jnp.maximum(occ, 0.0) # shape (flavor, cp, N energy bins); need to sum all species' occupations first
        return T_cm**4 / (2.0 * jnp.pi**2) * jnp.sum(w * eps**3 * jnp.sum(occ, axis=(0, 1)))

    @staticmethod
    def neff_from_spectrum(grid, occ, T_cm, T_pl):
        """
        Effective number of neutrino species of a spectrum, (8/7)(11/4)^(4/3) rho_nu/rho_gamma.

        Valid once e+e- annihilation is complete.

        Parameters
        ----------
        grid : EpsGrid
            The comoving-momentum grid eps = p/T_cm.
        occ : array
            Occupations f, shape (3, 2, N).
        T_cm : float
            Comoving temperature in MeV.
        T_pl : float
            Plasma (photon) temperature in MeV.

        Returns
        -------
        float
        """
        rho_nu = Thermo.rho_nu_from_spectrum(grid, occ, T_cm)
        norm = (8.0 / 7.0) * (11.0 / 4.0) ** (4.0 / 3.0)
        return norm * rho_nu / Thermo.rho_gamma(T_pl)

    @staticmethod
    def rho_dr(delta_neff_init, T_cm):
        """
        Energy density of inert dark radiation.

        One unit of delta_neff_init is one fermionic degree of freedom at the start of the
        transport, carried with the (4/11)^(4/3) of the neutrinos relative to the photons.

        Parameters
        ----------
        delta_neff_init : float
            Delta N_eff at the start of the transport.
        T_cm : float
            Comoving temperature in MeV.

        Returns
        -------
        float
            Units of MeV^4.
        """
        norm = (4.0 / 11.0) ** (4.0 / 3.0)
        return delta_neff_init * norm * (7.0 / 8.0) * (jnp.pi**2 / 15.0) * T_cm**4

    # ---- occupations --------------------------------------------------------------------------

    def _fd(self, arg, phi):
        """
        Fermi-Dirac occupation 1/(exp(arg - phi) + 1).

        Zero where the exponential would overflow, with the exponent masked there so that
        autodiff tangents stay finite.

        Parameters
        ----------
        arg : float or array
            Energy over temperature E/T.
        phi : float
            Degeneracy mu/T.

        Returns
        -------
        float or array
            Dimensionless.
        """
        x = arg - phi
        ok = ~(x > self.exp_max)
        return jnp.where(ok, 1.0 / (jnp.exp(jnp.where(ok, x, 0.0)) + 1.0), 0.0)

    def _fd_equil(self, E, phie):
        """
        Fermi-Dirac occupation 1/(exp(E - phie) + 1) with the occupation cutoff.

        Zero for E above the cutoff, with the exponent masked there so that autodiff tangents
        stay finite.

        Parameters
        ----------
        E : float or array
            Energy over temperature E/T.
        phie : float
            Degeneracy mu/T.

        Returns
        -------
        float or array
            Dimensionless.
        """
        keep = E <= self.fd_cutoff
        f = 1.0 / (jnp.exp(jnp.where(keep, E, 0.0) - phie) + 1.0)   # masked: finite AD tangents
        return jnp.where(keep, f, 0.0)

    def _be(self, x):
        """
        Bose-Einstein occupation 1/(exp(x) - 1) with the occupation cutoff.

        Zero for x <= 0 and for x above the cutoff.

        Parameters
        ----------
        x : float or array
            Energy over temperature E/T.

        Returns
        -------
        float or array
            Dimensionless.
        """
        f = 1.0 / (jnp.exp(x) - 1.0)
        return jnp.where((x > 0.0) & (x <= self.fd_cutoff), f, 0.0)

    def _e3_integrand(self, x, mt):
        """
        Integrand (2x^2 + mt^2)/E * 2/(exp(E) + 1) of the O(e^3) QED integral J, with
        E = sqrt(x^2 + mt^2).

        Zero above the occupation cutoff, with the exponent masked there so that autodiff
        tangents stay finite.

        Parameters
        ----------
        x : array
            Momentum over temperature p/T_pl.
        mt : float
            Electron mass over temperature m_e/T_pl.

        Returns
        -------
        array
            Dimensionless.
        """
        E = jnp.sqrt(x**2 + mt**2)
        in_range = E <= self.fd_cutoff
        fd = jnp.where(in_range, 2.0 / (jnp.exp(jnp.where(in_range, E, 0.0)) + 1.0), 0.0)
        return (2.0 * x**2 + mt**2) / E * fd

    def nb_tcm3(self, eta0):
        """
        Comoving baryon number density n_b/T_cm^3 at this model's ``ratio_today``.

        Parameters
        ----------
        eta0 : float
            Present baryon-to-photon ratio.

        Returns
        -------
        float
            Dimensionless.
        """
        return self.nb_over_Tcm3(eta0, self.ratio_today)

    # ---- free-gas e± and γ ----------------------------------------------------------------------

    def _electron_gas(self, T, phi, m):
        """
        Energy density, pressure and heat capacity at fixed phi of the e+e- gas, in one
        reduction over the free-gas rule.

        Parameters
        ----------
        T : float
            Plasma temperature in MeV.
        phi : float
            Electron degeneracy mu_e/T.
        m : float
            Electron mass in MeV.

        Returns
        -------
        tuple of float
            (rho, P, drho/dT at fixed phi) in MeV^4, MeV^4 and MeV^3.
        """
        x, w = self.x_free, self.w_free
        z = m / T
        e2 = x**2 + z**2
        e = jnp.sqrt(e2)                        # E/T
        f, fbar = self._fd(e, phi), self._fd(e, -phi)     # electrons, positrons
        rows = jnp.stack([x**2 * e * (f + fbar),
                          x**4 / e * (f + fbar),
                          x**2 * e2 * (f * (1.0 - f) + fbar * (1.0 - fbar))])
        s = jnp.sum(w * rows, axis=-1) / jnp.pi**2
        return T**4 * s[0], T**4 / 3.0 * s[1], T**3 * s[2]

    def rho_electron(self, T, phi=0.0, m=M_ELECTRON):
        """
        Energy density of electrons and positrons.

        Parameters
        ----------
        T : float
            Plasma temperature in MeV.
        phi : float, optional
            Electron degeneracy mu_e/T. Default is 0.
        m : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        float
            Units of MeV^4.
        """
        return self._electron_gas(T, phi, m)[0]

    def pressure_electron(self, T, phi=0.0, m=M_ELECTRON):
        """
        Pressure of electrons and positrons.

        Parameters
        ----------
        T : float
            Plasma temperature in MeV.
        phi : float, optional
            Electron degeneracy mu_e/T. Default is 0.
        m : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        float
            Units of MeV^4.
        """
        return self._electron_gas(T, phi, m)[1]

    def plasma_eos(self, T, phi=0.0, m=M_ELECTRON):
        """
        Energy density, pressure and heat capacity at fixed phi of the photon and e+e- gas,
        without QED corrections.

        Parameters
        ----------
        T : float
            Plasma temperature in MeV.
        phi : float, optional
            Electron degeneracy mu_e/T. Default is 0.
        m : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        tuple of float
            (rho, P, drho/dT at fixed phi) in MeV^4, MeV^4 and MeV^3. At phi = 0 these are
            ``rho_plasma``, ``pressure_plasma`` and ``drho_plasma_dT``.
        """
        rho_e, P_e, C_e = self._electron_gas(T, phi, m)
        return (self.rho_gamma(T) + rho_e, self.pressure_gamma(T) + P_e,
                4.0 * jnp.pi**2 * T**3 / 15.0 + C_e)

    def rho_plasma(self, T, phi=0.0, m=M_ELECTRON):
        """
        Energy density of the photon and e+e- gas, without QED corrections.

        Parameters
        ----------
        T : float
            Plasma temperature in MeV.
        phi : float, optional
            Electron degeneracy mu_e/T. Default is 0.
        m : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        float
            Units of MeV^4.
        """
        return self.rho_gamma(T) + self.rho_electron(T, phi, m)

    def pressure_plasma(self, T, phi=0.0, m=M_ELECTRON):
        """
        Pressure of the photon and e+e- gas, without QED corrections.

        Parameters
        ----------
        T : float
            Plasma temperature in MeV.
        phi : float, optional
            Electron degeneracy mu_e/T. Default is 0.
        m : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        float
            Units of MeV^4.
        """
        return self.pressure_gamma(T) + self.pressure_electron(T, phi, m)

    def drho_plasma_dT(self, T, m=M_ELECTRON):
        """
        Heat capacity drho/dT of the photon and e+e- gas at zero degeneracy, without QED
        corrections.

        Parameters
        ----------
        T : float
            Plasma temperature in MeV.
        m : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        float
            Units of MeV^3.
        """
        return self.plasma_eos(T, 0.0, m)[2]

    # ---- charge-neutral electron degeneracy φ_e --------------------------------------------------

    def net_electron_number_over_T3(self, phi, mt):
        """
        Net electron number density (n_e- - n_e+)/T^3.

        The difference of occupations is written as sinh(phi)/(cosh(E) + cosh(phi)), which
        does not cancel at small phi.

        Parameters
        ----------
        phi : float
            Electron degeneracy mu_e/T.
        mt : float
            Electron mass over temperature m_e/T.

        Returns
        -------
        float
            Dimensionless.
        """
        x, w = self.x_qed, self.w_qed
        E = jnp.sqrt(x**2 + mt**2)
        in_range = E < self.fd_cutoff
        cE = jnp.cosh(jnp.where(in_range, E, 0.0))          # finite (cosh(0)=1 in masked bins)
        diff = jnp.sinh(phi) / (cE + jnp.cosh(phi))         # f(E−φ)−f(E+φ), cancellation-free
        diff = jnp.where(in_range, diff, 0.0)               # occupation cutoff
        return jnp.sum(w * x**2 * diff) / jnp.pi**2

    def _net_and_slope(self, phi, mt):
        """
        ``net_electron_number_over_T3`` and its derivative with respect to phi in one
        reduction, for the Newton steps of ``solve_phie``.

        The derivative is positive for all phi, so the net electron number is monotone in phi
        and the Newton iteration is well posed. Autodiff never sees this function: the
        derivatives of ``solve_phie`` go through ``net_electron_number_over_T3``, since the
        higher derivatives of the slope overflow in the degenerate regime.

        Parameters
        ----------
        phi : float
            Electron degeneracy mu_e/T.
        mt : float
            Electron mass over temperature m_e/T.

        Returns
        -------
        tuple of float
            (net, dnet/dphi), dimensionless.
        """
        x, w = self.x_qed, self.w_qed
        E = jnp.sqrt(x**2 + mt**2)
        in_range = E < self.fd_cutoff
        cE = jnp.cosh(jnp.where(in_range, E, 0.0))
        cphi = jnp.cosh(phi)
        rows = jnp.stack([jnp.sinh(phi) / (cE + cphi), (cE * cphi + 1.0) / (cE + cphi) ** 2])
        s = jnp.sum(w * x**2 * jnp.where(in_range, rows, 0.0), axis=-1) / jnp.pi**2
        return s[0], s[1]

    def solve_phie(self, tplmev, tcmpl, eta0, q_baryon=0.5, m_e=M_ELECTRON, n_newton=2):
        """
        Electron degeneracy phi_e = mu_e/T_pl from charge neutrality with the baryons.

        Solves n_e- - n_e+ = q_baryon n_b by Newton iteration from an asinh seed; derivatives
        are taken through the root by the implicit function theorem.

        Parameters
        ----------
        tplmev : float
            Plasma temperature in MeV.
        tcmpl : float
            Ratio of comoving to plasma temperature T_cm/T_pl.
        eta0 : float
            Present baryon-to-photon ratio.
        q_baryon : float, optional
            Net charge per baryon, sum_i Z_i Y_i. Default is 0.5.
        m_e : float, optional
            Electron mass in MeV. Default is the bare mass.
        n_newton : int, optional
            Number of unrolled Newton steps. Default is 2; the seed is accurate enough that
            one step reaches round-off from T_pl = 10 MeV down to m_e/fd_cutoff.

        Returns
        -------
        float
            Dimensionless. NaN below T_pl = m_e/fd_cutoff, where the occupation cutoff
            removes every quadrature node.
        """
        mt = m_e / tplmev
        target = q_baryon * self.nb_tcm3(eta0) * tcmpl**3        # (n_{e⁻}−n_{e⁺})/T_pl³ required

        def residual(phi):
            return self.net_electron_number_over_T3(phi, mt) - target

        def newton(f, phi):
            for _ in range(n_newton):
                net, slope = self._net_and_slope(phi, mt)
                phi = phi - (net - target) / slope
            return phi

        # seed: net ≈ slope(0)·sinh φ for φ ≪ 1; derivatives go through the root implicitly
        slope0 = self._net_and_slope(0.0, mt)[1]
        phi0 = jnp.arcsinh(target / slope0)
        phi = jax.lax.custom_root(residual, phi0, newton, lambda g, y: y / g(1.0))
        return jnp.where(slope0 > 0.0, phi, jnp.nan)   # NaN past the validity limit: fail loudly

    # ---- finite-T QED: the momentum-independent integrals ----------------------------------------

    def _qed_moments(self, tplmev, phie, m_e, nlo):
        """
        Every momentum-independent QED integral over the x_qed rule, in one reduction.

        Parameters
        ----------
        tplmev : float
            Plasma temperature in MeV.
        phie : float
            Electron degeneracy mu_e/T_pl.
        m_e : float
            Electron mass in MeV.
        nlo : bool
            Also return the O(e^3) integral and its first two derivatives in mt.

        Returns
        -------
        array
            Shape (6,), or (9,) with ``nlo``; dimensionless. With mt = m_e/T_pl,
            E = sqrt(x^2 + mt^2), n = n_e- + n_e+ and q = exp(E)(e^-phi n_e-^2 + e^phi n_e+^2):
            the quadratures of x^2/E n, (2x^2 + mt^2)/E n, q, E n, E^2 q and x n_gamma; then
            J = quadrature of ``_e3_integrand``, dJ/dmt and d^2J/dmt^2.
        """
        x, w = self.x_qed, self.w_qed
        mt = jnp.asarray(m_e / tplmev)
        E = jnp.sqrt(x**2 + mt**2)
        occ1 = self._fd_equil(E, phie)              # e- (etadeg = +phie)
        occ2 = self._fd_equil(E, -phie)             # e+ (etadeg = -phie)
        occ = occ1 + occ2
        # exp(E)·(e^{−φ}occ1² + e^{φ}occ2²): mask the exp argument too, so the cutoff tail stays 0
        # instead of inf·0 = NaN once exp(E) overflows (E ≳ 709).
        in_range = E <= self.fd_cutoff
        exp_E = jnp.exp(jnp.where(in_range, E, 0.0))
        occ_sq = jnp.where(in_range,
                           exp_E * (jnp.exp(-phie) * occ1**2 + jnp.exp(phie) * occ2**2), 0.0)
        rows = [x**2 / E * occ, (2.0 * x**2 + mt**2) / E * occ, occ_sq, E * occ, E**2 * occ_sq,
                x * self._be(x)]
        if nlo:
            def j(z):
                return self._e3_integrand(x, z)

            def dj(z):
                return jax.jvp(j, (z,), (jnp.ones_like(z),))[1]

            j0, j1 = jax.jvp(j, (mt,), (jnp.ones_like(mt),))
            j2 = jax.jvp(dj, (mt,), (jnp.ones_like(mt),))[1]
            rows += [j0, j1, j2]
        return jnp.sum(w * jnp.stack(rows), axis=-1)

    def get_eg_mass_renorm(self, tplmev, phie, m_e=M_ELECTRON):
        """
        Momentum-independent thermal self-energies of the electron and the photon.

        Parameters
        ----------
        tplmev : float
            Plasma temperature in MeV.
        phie : float
            Electron degeneracy mu_e/T_pl.
        m_e : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        tuple of float
            (dmeeps2, dmedteps, dmedt2, dmgeps2, dmgdteps, dmgdt2): delta m_e^2/T_pl^2 and
            its first- and second-derivative terms with respect to T_pl, then the same for
            delta m_gamma^2. Dimensionless.
        """
        s = self._qed_moments(tplmev, phie, m_e, False)
        return self._mass_renorm(s[0], s[1], (m_e / tplmev) ** 2 * s[2])

    def delta_me2(self, tplmev, phie=0.0, m_e=M_ELECTRON):
        """
        Electron thermal mass squared, delta m_e^2.

        Parameters
        ----------
        tplmev : float
            Plasma temperature in MeV.
        phie : float, optional
            Electron degeneracy mu_e/T_pl. Default is 0.
        m_e : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        float
            Units of MeV^2.
        """
        return self.get_eg_mass_renorm(tplmev, phie, m_e=m_e)[0] * tplmev**2

    def delta_mg2(self, tplmev, phie=0.0, m_e=M_ELECTRON):
        """
        Photon thermal mass squared, delta m_gamma^2.

        Parameters
        ----------
        tplmev : float
            Plasma temperature in MeV.
        phie : float, optional
            Electron degeneracy mu_e/T_pl. Default is 0.
        m_e : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        float
            Units of MeV^2.
        """
        return self.get_eg_mass_renorm(tplmev, phie, m_e=m_e)[3] * tplmev**2

    # ---- momentum-dependent electron self-energy -------------------------------------------------

    def _pdep_integrands(self, tplmev, phie, p, m_e):
        """
        Weighted integrands of the five inner integrals of the momentum-dependent self-energy.

        The inner integral over the loop momentum is split at the integrable singularity
        at k = p: a Gauss-Legendre rule reflected about it covers [0, 2p] and a shifted
        Gauss-Laguerre rule covers [2p, infinity).

        Parameters
        ----------
        tplmev : float
            Plasma temperature in MeV.
        phie : float
            Electron degeneracy mu_e/T_pl.
        p : array
            Outer electron momenta p/T_pl, shape (K, 1).
        m_e : float
            Electron mass in MeV.

        Returns
        -------
        array
            Shape (5, K, 2 N_lg + N_lag); summed over the last axis, the five inner integrals
            at each outer momentum. Dimensionless.
        """
        t_lg, w_lg_c = self.t_lg, self.w_lg
        t_lag, w_lag_c = self.t_lag, self.w_lag
        mt = m_e / tplmev

        # Inner abscissas/weights, broadcast over outer nodes -> (K, 2*n_lg + n_lag).
        y_lg1 = 0.5 * p * (1.0 + t_lg[None, :])         # Legendre [0, peps]      (j=1)
        y_lg2 = 2.0 * p - y_lg1                         # reflected [peps, 2peps] (j=2, same weights)
        w_lg = 0.5 * p * w_lg_c[None, :]
        y_lag = 2.0 * p + t_lag[None, :]                # shifted Laguerre [2peps, inf)
        w_lag = jnp.broadcast_to(w_lag_c[None, :], y_lag.shape)

        y = jnp.concatenate([y_lg1, y_lg2, y_lag], axis=1)
        dy = jnp.concatenate([w_lg, w_lg, w_lag], axis=1)

        E = jnp.sqrt(y**2 + mt**2)
        occ1 = self._fd_equil(E, phie)
        occ2 = self._fd_equil(E, -phie)
        osum = occ1 + occ2
        # exp(E)·(e^{−φ}occ1² + e^{φ}occ2²), exp argument masked as in _qed_moments
        in_range = E <= self.fd_cutoff
        exp_E = jnp.exp(jnp.where(in_range, E, 0.0))
        osq = jnp.where(in_range,
                        exp_E * (jnp.exp(-phie) * occ1**2 + jnp.exp(phie) * occ2**2), 0.0)

        # 1/(peps ± y) factors: no node sits on y = peps, and the reflected pairs cancel the pole.
        d = p - y
        ip = 1.0 / (p + y)
        im = jnp.where(d != 0.0, 1.0 / jnp.where(d != 0.0, d, 1.0), 0.0)
        lg = jnp.log((p + y) / jnp.abs(jnp.where(d != 0.0, d, 1.0)))
        lg = jnp.where(d != 0.0, lg, 0.0)

        y_in = y < self.fd_cutoff                            # occupation cutoff (intval4/5 only)

        return jnp.stack([dy * y / E * lg * osum,
                          dy * E * (ip + im) * osum,
                          dy * y / E * (ip - im) * osum,
                          jnp.where(y_in, dy * (y**2 + mt**2) * (ip + im) * osq, 0.0),
                          jnp.where(y_in, dy * y * (ip - im) * osq, 0.0)])

    def get_e_mass_pdep(self, tplmev, phie, peps, m_e=M_ELECTRON):
        """
        Momentum-dependent thermal correction to the electron mass and its derivatives.

        Parameters
        ----------
        tplmev : float
            Plasma temperature in MeV.
        phie : float
            Electron degeneracy mu_e/T_pl.
        peps : float or array
            Electron momentum p/T_pl, a scalar or of shape (K,).
        m_e : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        tuple of float or array
            (dmep1, dmep2, dmep3, dmep4, dmep5), shaped like ``peps``: delta m_e^2(p)/T_pl^2 and
            its derivative terms with respect to T_pl, p, T_pl twice, and p and T_pl.
            Dimensionless; zero at peps = 0.
        """
        peps = jnp.asarray(peps)
        p = jnp.atleast_1d(peps)
        iv = jnp.sum(self._pdep_integrands(tplmev, phie, p[:, None], m_e), axis=-1)   # (5, K)
        pref = -((m_e / tplmev) ** 2) * ALPHA_FS / jnp.pi
        dmep = jnp.where(p != 0.0,                       # peps==0 -> dmep = 0
                         pref * jnp.stack([iv[0], iv[0] + iv[1], iv[2], iv[3], iv[4]]), 0.0)
        return tuple(dmep[:, 0]) if peps.ndim == 0 else tuple(dmep)

    # ---- finite-T QED corrections to the e±/γ EoS ------------------------------------------------

    def qed_eos_corrections(self, tplmev, phie=0.0, m_e=M_ELECTRON):
        """
        Momentum-independent O(alpha) QED corrections to the plasma equation of state.

        Parameters
        ----------
        tplmev : float
            Plasma temperature in MeV.
        phie : float, optional
            Electron degeneracy mu_e/T_pl. Default is 0.
        m_e : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        tuple of float
            (d_rho_gamma, d_P_gamma, d_drho_gamma_dT, d_rho_e, d_P_e, d_drho_e_dT): corrections
            to the energy density and pressure in MeV^4 and to drho/dT in MeV^3, for the
            photons and then for the e+e- gas, to be added to the free-gas values.
        """
        return self._qed_eos_alpha(tplmev, m_e, self._qed_moments(tplmev, phie, m_e, False))

    def qed_eos_pdep_corrections(self, tplmev, phie=0.0, m_e=M_ELECTRON):
        """
        Momentum-dependent O(alpha) QED corrections to the e+e- equation of state.

        The outer and inner integrals are contracted in one reduction.

        Parameters
        ----------
        tplmev : float
            Plasma temperature in MeV.
        phie : float, optional
            Electron degeneracy mu_e/T_pl. Default is 0.
        m_e : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        tuple of float
            (d_rho_e, d_P_e, d_drho_e_dT): corrections to the e+e- energy density and
            pressure in MeV^4 and to drho/dT in MeV^3, to be added to those of
            ``qed_eos_corrections``.

        Notes
        -----
        The derivative of the correction with respect to phi_e is omitted; it is negligible
        for phi_e ~ 1e-9.
        """
        x, dx = self.x_qed, self.w_qed

        mt = m_e / tplmev
        exm = jnp.sqrt(x**2 + mt**2)
        occ1 = self._fd_equil(exm, phie)
        occ2 = self._fd_equil(exm, -phie)
        occ_e = occ1 + occ2
        # exp(exm)·occ², exp argument masked as in _qed_moments
        in_range = exm <= self.fd_cutoff
        exp_exm = jnp.exp(jnp.where(in_range, exm, 0.0))
        occ_sq = jnp.where(in_range,
                           exp_exm * (jnp.exp(-phie) * occ1**2 + jnp.exp(phie) * occ2**2), 0.0)

        r = self._pdep_integrands(tplmev, phie, x[:, None], m_e)        # (5, K, M)
        nz = x != 0.0                                                     # peps==0 -> dmep = 0
        a = jnp.where(nz, -dx / 4.0 * occ_e, 0.0)[:, None]                # outer weights (K, 1)
        b = jnp.where(nz, -dx / 4.0 * exm**2 * occ_sq, 0.0)[:, None]
        xe, e = (x / exm)[:, None], exm[:, None]
        rows = jnp.stack([a * (xe * (r[0] + r[1]) + e * r[2]),
                          a * xe * r[0],
                          a * (2.0 * xe * (r[0] + r[1]) + xe * r[3] + 2.0 * e * r[4]) + b * r[2]])
        s = jnp.sum(rows, axis=(1, 2))
        pref = -(mt**2) * ALPHA_FS / jnp.pi**3
        return pref * tplmev**4 * s[0], pref * tplmev**4 * s[1], pref * tplmev**3 * s[2]

    def qed_eos_e3_pressure(self, tplmev, m_e=M_ELECTRON):
        """
        Next-to-leading-order O(e^3) QED correction to the plasma pressure.

        Equation 4.24 of Bennett et al., arXiv:1911.04504, as implemented in LINX:
        delta P = (e^3/12 pi^4) T_pl^4 J^(3/2) with J the quadrature of
        (2x^2 + mt^2)/E * 2/(exp(E) + 1) over x = p/T_pl.

        Parameters
        ----------
        tplmev : float
            Plasma temperature in MeV.
        m_e : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        float
            Units of MeV^4. Exactly zero, with zero derivatives, once the occupation cutoff
            removes every quadrature node.
        """
        jint = jnp.sum(self.w_qed * self._e3_integrand(self.x_qed, m_e / tplmev))   # J
        # J^{3/2} at J = 0 has an infinite second derivative (inf·0 = NaN): evaluate it at J > 0 only
        pos = jint > 0.0
        jint_pos = jnp.where(pos, jint, 1.0)
        return jnp.where(pos, E_CHARGE3 / (12.0 * jnp.pi**4) * tplmev**4 * jint_pos**1.5, 0.0)

    def qed_eos_e3_deltas(self, tplmev, m_e=M_ELECTRON):
        """
        Next-to-leading-order O(e^3) QED corrections to the plasma equation of state.

        delta rho = T dP/dT - P and delta(drho/dT) = T d^2P/dT^2 for the pressure of
        ``qed_eos_e3_pressure``, with the temperature derivatives of J taken through
        mt = m_e/T_pl on the quadrature nodes.

        Parameters
        ----------
        tplmev : float
            Plasma temperature in MeV.
        m_e : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        tuple of float
            (delta_rho, delta_P, delta_drho_dT) in MeV^4, MeV^4 and MeV^3, to be added to
            the O(alpha) corrections.
        """
        s = self._qed_moments(tplmev, 0.0, m_e, True)
        return self._qed_e3(tplmev, m_e, s[6], s[7], s[8])

    def qed_plasma_deltas(self, tplmev, phie=0.0, pdep=True, m_e=M_ELECTRON, nlo=False):
        """
        Total QED corrections to the plasma energy density, pressure and heat capacity.

        Parameters
        ----------
        tplmev : float
            Plasma temperature in MeV.
        phie : float, optional
            Electron degeneracy mu_e/T_pl. Default is 0.
        pdep : bool, optional
            Include the momentum-dependent O(alpha) terms. Default is True.
        m_e : float, optional
            Electron mass in MeV. Default is the bare mass.
        nlo : bool, optional
            Include the O(e^3) term. Default is False.

        Returns
        -------
        tuple of float
            (delta_rho, delta_P, delta_drho_dT) in MeV^4, MeV^4 and MeV^3, to be added to
            ``rho_plasma``, ``pressure_plasma`` and ``drho_plasma_dT``.
        """
        s = self._qed_moments(tplmev, phie, m_e, nlo)
        d = self._qed_eos_alpha(tplmev, m_e, s)
        rho, P, drho = d[0] + d[3], d[1] + d[4], d[2] + d[5]
        if pdep:
            dp = self.qed_eos_pdep_corrections(tplmev, phie, m_e=m_e)
            rho, P, drho = rho + dp[0], P + dp[1], drho + dp[2]
        if nlo:
            e3 = self._qed_e3(tplmev, m_e, s[6], s[7], s[8])
            rho, P, drho = rho + e3[0], P + e3[1], drho + e3[2]
        return rho, P, drho

    # ---- QED algebra on the reduced integrals -----------------------------------------------

    @staticmethod
    def _mass_renorm(intval, intvaldt, intvaldt2):
        """
        Thermal self-energies of ``Thermo.get_eg_mass_renorm`` from their three integrals.

        Parameters
        ----------
        intval, intvaldt, intvaldt2 : float
            Quadratures of x^2/E n, (2x^2 + mt^2)/E n and mt^2 exp(E)(e^-phi n_e-^2 + e^phi n_e+^2).

        Returns
        -------
        tuple of float
            (dmeeps2, dmedteps, dmedt2, dmgeps2, dmgdteps, dmgdt2), dimensionless.
        """
        a = ALPHA_FS
        two_a_over_pi = 2.0 * a / jnp.pi
        four_a_over_pi = 4.0 * a / jnp.pi
        return (2.0 * jnp.pi * a / 3.0 + two_a_over_pi * intval,
                4.0 * jnp.pi * a / 3.0 + two_a_over_pi * intvaldt,
                4.0 * jnp.pi * a / 3.0 + two_a_over_pi * (intvaldt + intvaldt2),
                four_a_over_pi * intval,
                four_a_over_pi * intvaldt,
                four_a_over_pi * (intvaldt + intvaldt2))

    @staticmethod
    def _qed_eos_alpha(tplmev, m_e, s):
        """
        O(alpha) corrections of ``Thermo.qed_eos_corrections`` from the integrals of
        ``Thermo._qed_moments``; the self-energies are momentum-independent, so they factor out
        of every integral.

        Parameters
        ----------
        tplmev : float
            Plasma temperature in MeV.
        m_e : float
            Electron mass in MeV.
        s : array
            The output of ``Thermo._qed_moments``.

        Returns
        -------
        tuple of float
            As ``Thermo.qed_eos_corrections``.
        """
        I1, I2, I3, I4, I5, Sg = s[0], s[1], s[2], s[3], s[4], s[5]
        dmeeps2, dmedteps, dmedt2, dmgeps2, dmgdteps, dmgdt2 = Thermo._mass_renorm(
            I1, I2, (m_e / tplmev) ** 2 * I3)
        c4 = -(tplmev**4) / (4.0 * jnp.pi**2)
        c3 = -(tplmev**3) / (4.0 * jnp.pi**2)
        return (c4 * (dmgeps2 + dmgdteps) * Sg,
                c4 * dmgeps2 * Sg,
                c3 * (2.0 * dmgeps2 + 4.0 * dmgdteps + dmgdt2) * Sg,
                c4 * (dmeeps2 * I4 + dmedteps * I1),
                c4 * dmeeps2 * I1,
                c3 * (2.0 * dmedteps * I2 + dmedt2 * I1 + dmeeps2 * I5))

    @staticmethod
    def _qed_e3(T, m_e, J, J_z, J_zz):
        """
        O(e^3) corrections from the integral J(mt) and its first two mt derivatives.

        delta P = c T^4 J^(3/2) with c = e^3/(12 pi^4); delta rho = T dP/dT - P and
        delta(drho/dT) = T d^2P/dT^2, with dJ/dT through mt = m_e/T.

        Parameters
        ----------
        T : float
            Plasma temperature in MeV.
        m_e : float
            Electron mass in MeV.
        J, J_z, J_zz : float
            J, dJ/dmt and d^2J/dmt^2.

        Returns
        -------
        tuple of float
            (delta_rho, delta_P, delta_drho_dT) in MeV^4, MeV^4 and MeV^3. Exactly zero, with zero
            derivatives, at J = 0, where J^(3/2) has an infinite second derivative.
        """
        c = E_CHARGE3 / (12.0 * jnp.pi**4)
        u = m_e / T
        J_T = -J_z * u / T
        J_TT = (J_zz * u + 2.0 * J_z) * u / T**2
        pos = J > 0.0
        Jp = jnp.where(pos, J, 1.0)
        r = jnp.sqrt(Jp)
        P = c * T**4 * Jp * r
        dP = c * T**3 * r * (4.0 * Jp + 1.5 * T * J_T)
        d2P = c * T**2 * (12.0 * Jp * r + 12.0 * T * r * J_T
                          + T**2 * (0.75 * J_T**2 / r + 1.5 * r * J_TT))
        P, dP, d2P = (jnp.where(pos, v, 0.0) for v in (P, dP, d2P))
        return T * dP - P, P, T * d2P

    # ---- the background: phi_e, the equation of state and the plasma clock ----------------------

    def phie_at(self, T_pl, T_cm, eta0=ETA0_DEFAULT, q_baryon=0.5, m_e=M_ELECTRON):
        """
        Electron degeneracy at a state: ``solve_phie`` for ``phie="auto"``, else the fixed value.

        Parameters
        ----------
        T_pl : float
            Plasma temperature in MeV.
        T_cm : float
            Comoving temperature in MeV.
        eta0 : float, optional
            Present baryon-to-photon ratio. Default is ``ETA0_DEFAULT``.
        q_baryon : float, optional
            Net charge per baryon. Default is 0.5.
        m_e : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        float
            mu_e/T_pl, dimensionless.
        """
        if self.phie == "auto":
            return self.solve_phie(T_pl, T_cm / T_pl, eta0, q_baryon, m_e=m_e)
        return self.phie

    def eos(self, T_pl, T_cm, eta0=ETA0_DEFAULT, q_baryon=0.5, m_e=M_ELECTRON):
        """
        Energy density, pressure and the two derivatives of rho that drive T_pl.

        C = drho/dT_pl at fixed T_cm and S = drho/dln a at fixed T_pl. For ``phie="auto"``
        both go through the charge-neutral phi_e(T_pl, T_cm) by autodiff; S is the dilution
        of the net electrons, n_b ~ T_cm^3, and tends to -3 rho_e once the positrons are gone.
        Otherwise C is the heat capacity at the fixed phi_e and S = 0. The QED corrections,
        when on, are added at fixed phi_e.

        Parameters
        ----------
        T_pl : float
            Plasma temperature in MeV.
        T_cm : float
            Comoving temperature in MeV.
        eta0 : float, optional
            Present baryon-to-photon ratio. Default is ``ETA0_DEFAULT``.
        q_baryon : float, optional
            Net charge per baryon. Default is 0.5.
        m_e : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        tuple of float
            (rho, P, C, S) in MeV^4, MeV^4, MeV^3 and MeV^4.
        """
        phie = self.phie_at(T_pl, T_cm, eta0, q_baryon, m_e)
        rho, P, C = self.plasma_eos(T_pl, phie, m_e)
        S = 0.0
        if self.phie == "auto":
            def rho_free(T, Tcm):
                return self.plasma_eos(T, self.phie_at(T, Tcm, eta0, q_baryon, m_e), m_e)[0]

            C, drho_dTcm = jax.grad(rho_free, (0, 1))(T_pl, T_cm)
            S = -T_cm * drho_dTcm
        if self.use_renorm:
            drho, dP, dC = self.qed_plasma_deltas(T_pl, phie, pdep=self.renorm_pdep, m_e=m_e,
                                                  nlo=self.qed_nlo)
            rho, P, C = rho + drho, P + dP, C + dC
        return rho, P, C, S

    def background(self, T_pl, T_cm, rho_nu, drho_nu_dt, rho_dr=0.0, eta0=ETA0_DEFAULT,
                   q_baryon=0.5, m_e=M_ELECTRON):
        """
        Hubble rate and plasma temperature equation.

        dT_pl/dln a = [-3(rho + P) - (drho_nu/dt)/H - S]/C with (rho, P, C, S) from ``eos``
        and H = H(rho + rho_nu + rho_dr).

        Parameters
        ----------
        T_pl : float
            Plasma temperature in MeV.
        T_cm : float
            Comoving temperature in MeV.
        rho_nu : float
            Neutrino energy density in MeV^4.
        drho_nu_dt : float
            Collisional energy transfer from the plasma to the neutrinos in MeV^4/s.
        rho_dr : float, optional
            Energy density of inert dark radiation in MeV^4. Default is 0.
        eta0 : float, optional
            Present baryon-to-photon ratio. Default is ``ETA0_DEFAULT``.
        q_baryon : float, optional
            Net charge per baryon. Default is 0.5.
        m_e : float, optional
            Electron mass in MeV. Default is the bare mass.

        Returns
        -------
        tuple of float
            (H, dT_pl/dln a) in s^-1 and MeV.
        """
        rho, P, C, S = self.eos(T_pl, T_cm, eta0, q_baryon, m_e)
        H = self.hubble(rho + rho_nu + rho_dr)
        return H, (-3.0 * (rho + P) - drho_nu_dt / H - S) / C
