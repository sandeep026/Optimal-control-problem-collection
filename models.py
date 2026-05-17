from noctpy.ocp.ocp import Ocp, OcpNature, OcpVar
import casadi as cs

registry = {}


def register(func) -> None:
    registry[func.__name__] = func
    return func


# centralized model definition and info
@register
def isoperimetric() -> tuple:
    info = r"https://tomopt.com/docs/propt/tomlab_propt055.php"
    # isoperimetric
    ov = OcpVar()
    t0, tf, t = ov.time()
    x0, xf, x = ov.state(n_x=1)
    u = ov.control(n_u=1)
    ov.parameter(n_p=0)
    ov.static(n_w=0)

    lag = x
    int_c = u**2
    int_lb = cs.DM(10)
    int_ub = cs.DM(10)
    x_t0 = cs.DM(1)
    ic_lb = cs.DM(0)
    ic_ub = cs.DM(0)
    x_tf = cs.DM(0)
    fc_lb = cs.DM(0)
    fc_ub = cs.DM(0)

    xdot = -cs.sin(x) + u

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=1, lagrange=lag, mayer=cs.DM(0))
    ocp.set_dynamics(xdot)
    ocp.set_box_constraint(
        lb=cs.vertcat(ic_lb, fc_lb),
        g=cs.vertcat(x0 - x_t0, xf - x_tf),
        ub=cs.vertcat(ic_ub, fc_ub),
        nature=OcpNature.event,
    )
    ocp.set_box_constraint(lb=int_lb, g=int_c, ub=int_ub, nature=OcpNature.integral)
    ocp.set_box_constraint(
        lb=cs.DM([-10, -4]),
        g=cs.vertcat(x, u),
        ub=cs.DM([10, 4]),
        nature=OcpNature.path,
    )
    return ocp, info


@register
def isoperimetric_mayer() -> tuple:
    info = r"https://tomopt.com/docs/propt/tomlab_propt055.php"
    ov = OcpVar()
    t0, tf, t = ov.time()
    x0, xf, x = ov.state(n_x=3)
    u = ov.control(n_u=1)
    ov.parameter(n_p=0)
    ov.static(n_w=0)

    lag = x[0]
    int_c = u**2
    int_lb = cs.DM(10)
    int_ub = cs.DM(10)
    x_t0 = cs.DM([1, 0, 0])
    ic_lb = cs.DM([0] * 3)
    ic_ub = cs.DM([0] * 3)
    x_tf_0 = cs.DM(0)
    fc_lb = cs.DM(0)
    fc_ub = cs.DM(0)

    xdot = cs.vertcat(-cs.sin(x[0]) + u, lag, int_c)

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=1, lagrange=cs.DM(0), mayer=xf[1])
    ocp.set_dynamics(xdot)
    ocp.set_box_constraint(
        lb=cs.vertcat(ic_lb, fc_lb, int_lb),
        g=cs.vertcat(x0 - x_t0, xf[0] - x_tf_0, xf[2]),
        ub=cs.vertcat(ic_ub, fc_ub, int_ub),
        nature=OcpNature.event,
    )
    ocp.set_box_constraint(
        lb=cs.DM([-10, -4]),
        g=cs.vertcat(x[0], u),
        ub=cs.DM([10, 4]),
        nature=OcpNature.path,
    )

    return ocp, info


@register
def brachistochrone():
    info = r"Fariba Fahroo and I Michael Ross. Direct trajectory optimization by a Chebyshev pseudospectral method. In:Journal of Guidance, Control, and Dynamics 25.1 (2002), pp. 160–166"
    # replace x2 by z=sqrt(x2)
    ov = OcpVar()
    t0, tf, t = ov.time()
    x0, xf, x = ov.state(n_x=2)
    u = ov.control(n_u=1)
    ov.parameter(n_p=0)
    ov.static(n_w=0)

    g = 1.0
    eps = 1e-6
    v = cs.sqrt(2 * g) * x[1]
    xdot = cs.vertcat(v * cs.cos(u), cs.sqrt(2 * g) / 2 * cs.sin(u))

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=None, lagrange=cs.DM(0), mayer=tf)
    ocp.set_dynamics(xdot)

    x_t0_val = cs.DM([0, 0])
    x1_tf_val = 0.5

    ocp.set_box_constraint(
        lb=cs.DM([0, 0, 0]),
        g=cs.vertcat(x0 - x_t0_val, xf[0] - x1_tf_val),
        ub=cs.DM([0, 0, 0]),
        nature=OcpNature.event,
    )

    ocp.set_box_constraint(
        lb=cs.DM([0]), g=cs.vertcat(u), ub=cs.DM([cs.pi / 2]), nature=OcpNature.path
    )
    ocp.set_simple_bounds(name="tf", lb=cs.DM(0), ub=cs.DM(100), nature=OcpNature.event)

    return ocp, info


@register
def kelly_block() -> tuple:
    info = r"Matthew Kelly. An introduction to trajectory optimization: How to do your own direct collocation. In: SIAM Review 59.4 (2017), pp. 849–904."
    ov = OcpVar()
    t0, tf, t = ov.time()
    x0, xf, x = ov.state(n_x=2)
    u = ov.control(n_u=1)
    ov.parameter(n_p=0)
    ov.static(n_w=0)

    xdot = cs.vertcat(x[1], u)
    x_t0 = cs.DM.zeros(2, 1)
    x_tf = cs.DM([1, 0])
    lag = u**2

    ocp = Ocp(ov)
    ocp.set_objective(t0=0, tf=1, lagrange=lag, mayer=cs.DM(0))
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=cs.DM([0] * 4),
        g=cs.vertcat(x0 - x_t0, xf - x_tf),
        ub=cs.DM([0] * 4),
        nature=OcpNature.event,
    )
    return ocp, info


@register
def kelly_block_mayer() -> tuple:
    info = r"Matthew Kelly. An introduction to trajectory optimization: How to do your own direct collocation. In: SIAM Review 59.4 (2017), pp. 849–904."
    ov = OcpVar()
    t0, tf, t = ov.time()
    x0, xf, x = ov.state(n_x=3)
    u = ov.control(n_u=1)
    ov.parameter(n_p=0)
    ov.static(n_w=0)

    xdot = cs.vertcat(x[1], u, u**2)
    x_t0 = cs.DM.zeros(3, 1)
    x_tf = cs.DM([1, 0])
    lag = cs.DM(0)

    ocp = Ocp(ov)
    ocp.set_objective(t0=0, tf=1, lagrange=lag, mayer=xf[2])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=cs.DM([0] * 5),
        g=cs.vertcat(x0 - x_t0, xf[0:2, :] - x_tf),
        ub=cs.DM([0] * 5),
        nature=OcpNature.event,
    )

    return ocp, info


@register
def casadi_rocket() -> tuple:
    info = r"importance of scaling"
    ov = OcpVar()
    y_nom = 1e5
    v_nom = 1.5e3
    m_nom = 4.5e5
    u_nom = 9e8
    state_nom = [y_nom, v_nom, m_nom]

    t0, tf, t = ov.time(scale=[1e2])
    x0, xf, x = ov.state(n_x=3, scale=state_nom)
    u = ov.control(n_u=1, scale=[u_nom])
    ov.parameter(n_p=0)
    ov.static(n_w=0)
    g = 9.81
    alpha = 1.0 / (300.0 * g)
    m0_val = cs.DM(500000.0)
    yT_val = cs.DM(100000.0)
    xdot = cs.vertcat(x[1], u / x[2] - g, -alpha * u)
    ocp = Ocp(ov)
    lagrange = cs.DM([0])
    mayer = x0[2] - xf[2]
    ocp.set_objective(t0=0, tf=100, lagrange=lagrange, mayer=mayer, scale=[m_nom])
    ocp.set_dynamics(exp=xdot)
    ic_g = x0
    ic_lb = cs.vcat([0, 0, m0_val])
    ic_ub = cs.vcat([0, 0, m0_val])
    fc_g = xf[0]
    fc_lb = yT_val
    fc_ub = yT_val
    ocp.set_box_constraint(
        lb=cs.vertcat(ic_lb, fc_lb),
        g=cs.vertcat(ic_g, fc_g),
        ub=cs.vertcat(ic_ub, fc_ub),
        nature=OcpNature.event,
        scale=state_nom + [state_nom[0]],
    )
    path_g = cs.vertcat(x[2], u)
    path_lb = cs.vcat([0, 0])
    path_ub = cs.vcat([cs.inf, cs.inf])
    ocp.set_box_constraint(
        lb=path_lb,
        g=path_g,
        ub=path_ub,
        nature=OcpNature.path,
        scale=([state_nom[2]] + [u_nom]),
    )
    return ocp, info


@register
def race_car() -> tuple:
    info = r"Minimum time OCP with state-dependent velocity constraint"
    ov = OcpVar()

    x_nom = 1.0
    v_nom = 1.0
    u_nom = 1.0

    t0, tf, t = ov.time()
    x0, xf, x = ov.state(n_x=2, scale=[x_nom, v_nom])
    u = ov.control(n_u=1, scale=[u_nom])
    ov.parameter(n_p=0)
    ov.static(n_w=0)
    pos = x[0]
    vel = x[1]
    xdot = cs.vertcat(vel, u - vel)
    ocp = Ocp(ov)

    ocp.set_objective(t0=0, tf=None, lagrange=cs.DM([0]), mayer=tf)
    ocp.set_dynamics(exp=xdot)

    ge = cs.vertcat(x0, xf[0] - 1)
    lb_ge = cs.DM.zeros(ge.shape)
    ub_ge = cs.DM.zeros(ge.shape)
    # Combine Boundary Constraints
    ocp.set_box_constraint(lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event)

    gp = cs.vertcat(1 - 0.5 * cs.sin(2 * cs.pi * pos) - vel, u)
    lb_gp = cs.DM([0, 0])
    ub_gp = cs.vertcat(cs.inf, 1)

    ocp.set_box_constraint(lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path)
    ocp.set_simple_bounds(name="tf", lb=cs.DM(0), ub=cs.DM(100), nature=OcpNature.event)

    return ocp, info


@register
def singular_chachuat() -> tuple:

    info = r"Chachuat, Benoit. Nonlinear and dynamic optimization: From theory to practice. No. LECTURE. 2007"

    ov = OcpVar()
    t0, tf, t = ov.time()
    x0, xf, x = ov.state(n_x=2)
    u = ov.control(n_u=1)
    ov.static(n_w=0)
    ov.parameter(n_p=0)
    xdot = cs.vertcat(x[1] + u, -u)
    lag = 0.5 * x[0] ** 2
    mayer = cs.DM(0)

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=2, lagrange=lag, mayer=mayer)
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=cs.DM([0] * 4),
        g=cs.vertcat(x0 - cs.DM([1] * 2), xf),
        ub=cs.DM([0] * 4),
        nature=OcpNature.event,
    )
    ocp.set_box_constraint(lb=cs.DM(-10), g=u, ub=cs.DM(10), nature=OcpNature.path)

    return ocp, info


@register
def free_flying_robot() -> tuple:
    info = r"Sakawa, Y.,“Trajectory Planning of a Free-Flying Robot by Using the Optimal Control,”Optimal Control Applications and Methods, Vol. 20,No. 5, 1999, pp. 235–248."
    ov = OcpVar()
    t0, tf, t = ov.time()
    x0, xf, x = ov.state(n_x=6)
    u = ov.control(n_u=4)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)
    alp = 0.2
    beta = 0.2
    xdot = cs.vcat(
        [
            x[3],
            x[4],
            x[5],
            (u[0] - u[1] + u[2] - u[3]) * cs.cos(x[2]),
            (u[0] - u[1] + u[2] - u[3]) * cs.sin(x[2]),
            alp * (u[0] - u[1]) - beta * (u[2] - u[3]),
        ]
    )

    ge = cs.vcat([x0 - cs.DM([-10, 10, cs.pi / 2, 0, 0, 0]), xf - cs.DM([0] * 6)])
    lb_ge = cs.DM.zeros(ge.shape)
    ub_ge = cs.DM.zeros(ge.shape)

    gp = cs.vcat([u[0] + u[1], u[2] + u[3], u])
    lb_gp = cs.DM.zeros(gp.shape)
    ub_gp = cs.vcat([cs.DM([1] * 2), cs.DM([cs.inf] * 4)])

    lag = cs.sum1(u)
    may = cs.DM(0)

    ocp = Ocp(ov)
    ocp.set_objective(t0=0, tf=12, lagrange=lag, mayer=may)
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event)
    ocp.set_box_constraint(lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path)

    return ocp, info


@register
def dubins_car_obstacle() -> tuple:
    info = r"https://www.malyuta.name/optimization/tooling/2021/07/15/scp-tutorial.html"
    ov = OcpVar()
    t0, tf, t = ov.time()
    x0, xf, x = ov.state(n_x=3)
    u = ov.control(n_u=2)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=3)

    lag = u[0] ** 2 + u[1] ** 2
    may = tf

    xdot = cs.vcat([u[0] * cs.sin(x[2]), u[0] * cs.cos(x[2]), u[1]])

    ge = cs.vcat([x0, xf - cs.DM([0, 2, 0]), tf])
    lb_ge = cs.DM([0] * 7)
    ub_ge = cs.vertcat(cs.DM([0] * 6), cs.DM([100]))

    gp = (x[0] - p[0]) ** 2 + (x[1] - p[1]) ** 2 - p[2] ** 2
    lb_gp = cs.DM([0])
    ub_gp = cs.DM.inf()

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=None, lagrange=lag, mayer=may)
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event)
    ocp.set_box_constraint(lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path)

    return ocp, info


@register
def ally_chan() -> tuple:
    info = r"singular optimal control"
    ov = OcpVar()
    t0, tf, t = ov.time()
    x0, xf, x = ov.state(n_x=3)
    u = ov.control(n_u=1)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)
    xdot = cs.vertcat(x[1], u, 0.5 * (x[1] ** 2 - x[0] ** 2))
    x_t0 = cs.DM([0, 1, 0])
    lb_gp = -cs.DM([1])
    ub_gp = cs.DM([1])
    lb_ge = cs.DM([0] * 3)
    ub_ge = cs.DM([0] * 3)
    ge = x0 - x_t0
    gp = u
    lag = cs.DM([0])
    may = xf[2]
    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=cs.pi / 2, lagrange=lag, mayer=may)
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event)
    ocp.set_box_constraint(lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path)
    return ocp, info


@register
def dynamic_soaring() -> tuple:
    info = r'Zhao, Y. J., "Optimal Pattern of Glider Dynamic Soaring," Optimal Control Applications and Methods, Vol. 25, 2004, pp. 67-89.'

    # Constants from manual [cite: 1729, 1730, 1731]
    rho = 0.002378
    CD0 = 0.00873
    K = 0.045
    g = 32.2
    m = 5.6
    S = 45.09703

    ov = OcpVar()
    # Time bounds [cite: 1750, 1751, 1752]
    t0, tf, t = ov.time(scale=[30.0])

    # States: x, y, h, v, gamma, psi [cite: 1713, 1757]
    # Scales chosen based on typical variable ranges [cite: 1752, 1753, 1754]
    state_nom = [1000.0, 1000.0, 1000.0, 200.0, 1 * 0.5, 1 * 3.0]
    x0, xf, x = ov.state(n_x=6, scale=state_nom)

    # Controls: CL (Lift Coefficient), Phi (Bank Angle) [cite: 1754, 1755]
    u = ov.control(n_u=2, scale=[1.0, 1.0])

    # Static Parameter: beta (Wind gradient slope) [cite: 1713, 1754]
    p = ov.static(n_w=1, scale=[0.1])
    ov.parameter(n_p=0)

    # Dynamics Definitions [cite: 1713, 1714]
    # Wx = beta * h -> dWx/dt = beta * h_dot = beta * v * sin(gamma)
    Wx = p[0] * x[2]
    dWx = p[0] * x[3] * cs.sin(x[4])

    L = 0.5 * rho * S * x[3] ** 2 * u[0]
    load_fac = L / (m * g)
    D = 0.5 * rho * S * x[3] ** 2 * (CD0 + K * u[0] ** 2)

    x_dot = x[3] * cs.cos(x[4]) * cs.sin(x[5]) + Wx
    y_dot = x[3] * cs.cos(x[4]) * cs.cos(x[5])
    h_dot = x[3] * cs.sin(x[4])
    v_dot = (-D - m * g * cs.sin(x[4]) - m * dWx * cs.cos(x[4]) * cs.sin(x[5])) / m
    gam_dot = (
        L * cs.cos(u[1]) - m * g * cs.cos(x[4]) + m * dWx * cs.sin(x[4]) * cs.sin(x[5])
    ) / (m * x[3])
    psi_dot = (L * cs.sin(u[1]) - m * dWx * cs.cos(x[5])) / (m * x[3] * cs.cos(x[4]))

    dynamics = cs.vertcat(x_dot, y_dot, h_dot, v_dot, gam_dot, psi_dot)

    ocp = Ocp(ov)

    # Objective: Minimize beta [cite: 1713]
    ocp.set_objective(t0=0, tf=None, lagrange=cs.DM(0), mayer=p[0], scale=[0.1])
    ocp.set_dynamics(exp=dynamics)

    # Event Constraints (Boundary Conditions) [cite: 1714]
    # (x,y,h) at start and end must be 0
    # Periodic constraints: v_f = v_0, gam_f = gam_0, psi_f = psi_0 - 2*pi
    g_event = cs.vertcat(
        tf,
        x0[0:3],  # Initial x, y, h = 0
        xf[0:3],  # Final x, y, h = 0
        xf[3] - x0[3],  # v(tf) - v(0) = 0
        xf[4] - x0[4],  # gamma(tf) - gamma(0) = 0
        xf[5] - x0[5] - 2 * cs.pi,  # psi(tf) - psi(0) + 2*pi = 0
        p,
    )
    event_lb = cs.vertcat(10, cs.DM.zeros(9, 1), 5e-3)
    event_ub = cs.vertcat(30, cs.DM.zeros(9, 1), 0.15)

    event_scale = [30] + state_nom[0:3] + state_nom[0:3] + state_nom[3:6] + [0.1]

    ocp.set_box_constraint(
        lb=event_lb, g=g_event, ub=event_ub, nature=OcpNature.event, scale=event_scale
    )

    # Path Constraints: State and Control Bounds [cite: 1752, 1753, 1754, 1755]
    # x, y: [-1000, 1000]; h: [0, 1000]; v: [10, 350]; gamma: [-75deg, 75deg]; psi: [-3pi, pi/2]
    # CL: [-0.5, 1.5]; Phi: [-75deg, 75deg]
    # beta parameter: [0.005, 0.15]
    path_g = cs.vertcat(load_fac)
    path_lb = cs.vertcat(-2)
    path_ub = cs.vertcat(5)
    path_scale = [7]
    ocp.set_box_constraint(
        lb=path_lb, g=path_g, ub=path_ub, nature=OcpNature.path, scale=path_scale
    )
    ocp.set_simple_bounds(
        name="x",
        lb=cs.vertcat(-1500, -1000, 0, 10, -75 * cs.pi / 180, -225 * cs.pi / 180),
        ub=cs.vertcat(1500, 1000, 1000, 350, 75 * cs.pi / 180, 225 * cs.pi / 180),
        nature=OcpNature.path,
    )
    ocp.set_simple_bounds(
        name="u",
        lb=cs.DM([0, -75 * cs.pi / 180]),
        ub=cs.DM([1.5, 75 * cs.pi / 180]),
        nature=OcpNature.path,
    )
    ocp.set_simple_bounds(name="tf", lb=cs.DM(0), ub=cs.DM(100), nature=OcpNature.event)

    return ocp, info


@register
def goddard_rocket_sp() -> tuple:
    info = r"singular ocp"
    g = 32.174
    Tm = 2e2
    sig = 5.4915e-5
    c = 1.5809425e3
    h0 = 2.38e4

    ov = OcpVar()
    time_nom = [100]
    t0, tf, t = ov.time(scale=time_nom, label=["time [s]"])
    state_nom = [18000, 800, 3]
    x0, xf, x = ov.state(
        n_x=3, scale=state_nom, label=["h [ft]", "v [ft/s]", "m [slugs]"]
    )
    control_nom = [200]
    u = ov.control(n_u=1, scale=control_nom, label=["T [lbf]"])
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)

    lag = cs.DM(0)
    mayer = -xf[0]  # max height
    D = sig * x[1] ** 2 * cs.exp(-x[0] / h0)
    xdot = cs.vcat([x[1], 1 / x[2] * (u - D) - g, -u / c])
    gp = cs.vertcat(u, x)
    lb_gp = cs.DM([0, 0, 0, 1])
    ub_gp = cs.DM([Tm, 3e4, 1.5e4, 3])
    path_scale = control_nom + state_nom
    x_t0 = cs.DM([0, 0, 3])
    ge = cs.vertcat(x0 - x_t0, tf, xf[2] - 1)
    lb_ge = cs.DM([0] * 3 + [20] + [0])
    ub_ge = cs.DM([0] * 3 + [100] + [0])
    event_scale = state_nom + time_nom + [state_nom[2]]

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=None, lagrange=lag, mayer=mayer, scale=[(state_nom[0])])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, scale=event_scale, nature=OcpNature.event
    )
    ocp.set_box_constraint(
        lb=lb_gp, g=gp, ub=ub_gp, scale=path_scale, nature=OcpNature.path
    )

    return ocp, info

@register
def goddard_rocket_logit_sp() -> tuple:
    info = r"singular ocp"
    g = 32.174
    Tm = 2e2
    sig = 5.4915e-5
    c = 1.5809425e3
    h0 = 2.38e4

    ov = OcpVar()
    time_nom = [100]
    t0, tf, t = ov.time(scale=time_nom, label=["time [s]"])
    state_nom = [18000, 800, 3]
    x0, xf, x = ov.state(
        n_x=3, scale=state_nom, label=["h [ft]", "v [ft/s]", "m [slugs]"]
    )
    control_nom = [200]
    u = ov.control(n_u=1, scale=control_nom, label=["T [lbf]"])
    um=1e-4 + (Tm - 2e-4) * (1 / (1 + cs.exp(-u)))
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)

    lag = cs.DM(0)
    mayer = -xf[0]  # max height
    D = sig * x[1] ** 2 * cs.exp(-x[0] / h0)
    xdot = cs.vcat([x[1], 1 / x[2] * (um - D) - g, -um / c])
    gp = cs.vertcat(x)
    lb_gp = cs.DM([ 0, 0, 1])
    ub_gp = cs.DM([ 3e4, 1.5e4, 3])
    path_scale =  state_nom
    x_t0 = cs.DM([0, 0, 3])
    ge = cs.vertcat(x0 - x_t0, tf, xf[2] - 1)
    lb_ge = cs.DM([0] * 3 + [20] + [0])
    ub_ge = cs.DM([0] * 3 + [100] + [0])
    event_scale = state_nom + time_nom + [state_nom[2]]

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=None, lagrange=lag, mayer=mayer, scale=[(+state_nom[0])])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, scale=event_scale, nature=OcpNature.event
    )
    ocp.set_box_constraint(
        lb=lb_gp, g=gp, ub=ub_gp, scale=path_scale, nature=OcpNature.path
    )
    ocp.set_simple_bounds(name='u',lb=cs.DM(-5),ub=cs.DM(5),nature=OcpNature.path)

    return ocp, info    

@register
def goddard_rocket_ET_sp() -> tuple:
    info = r"singular ocp"
    g = 32.174
    Tm = 2e2
    sig = 5.4915e-5
    c = 1.5809425e3
    h0 = 2.38e4

    ov = OcpVar()
    time_nom = [100]
    t0, tf, t = ov.time(scale=time_nom, label=["time [s]"])
    state_nom = [18000, 800, 3]
    x0, xf, x = ov.state(
        n_x=3, scale=state_nom, label=["h [ft]", "v [ft/s]", "m [slugs]"]
    )
    control_nom = [1]
    u = ov.control(n_u=1, scale=control_nom, label=["T [lbf]"])

    gp = x
    lb_gp = cs.DM([ 0, 0, 1])
    ub_gp = cs.DM([ 3e4, 1.5e4, 3])
    path_scale =  state_nom
    gam= cs.pi/2*(2*gp-ub_gp-lb_gp)/(ub_gp-lb_gp)

    um=0.5*(Tm+1e-7)+0.5*(Tm-1e-7)*cs.sin(u)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)
    eps1=1e-3
    eps2=1e-7
    lag = cs.DM(0)#+eps1*cs.sum1(cs.cos(u))+eps2*cs.sum1(1/(cs.cos(gam)+1e-9))
    mayer = -xf[0]  # max height
    D = sig * x[1] ** 2 * cs.exp(-cs.fmax(0, x[0]) / h0)
    xdot = cs.vcat([x[1]+eps1*cs.cos(u), 1 / x[2] * (um - D) - g, -um / c])
    x_t0 = cs.DM([0, 0, 3])
    ge = cs.vertcat(x0 - x_t0, tf, xf[2] - 1)
    lb_ge = cs.DM([0] * 3 + [20] + [0])
    ub_ge = cs.DM([0] * 3 + [100] + [0])
    event_scale = state_nom + time_nom + [state_nom[2]]

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=None, lagrange=lag, mayer=mayer, scale=[(+state_nom[0])])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, scale=event_scale, nature=OcpNature.event
    )
    #ocp.set_simple_bounds('x',lb=lb_gp,ub=ub_gp,nature=OcpNature.path)
    ocp.set_simple_bounds(name='u',lb=cs.DM(-cs.pi/2),ub=cs.DM(cs.pi/2),nature=OcpNature.path)

    return ocp, info    

@register
def goddard_rocket_UT_sp() -> tuple:
    info = r"singular ocp"
    g = 32.174
    Tm = 193
    sig = 5.4915e-5
    c = 1.5809425e3
    h0 = 2.38e4

    ov = OcpVar()
    time_nom = [100]
    t0, tf, t = ov.time(scale=time_nom, label=["time [s]"])
    state_nom = [18000, 800, 3]
    x0, xf, x = ov.state(
        n_x=3, scale=state_nom, label=["h [ft]", "v [ft/s]", "m [slugs]"]
    )
    control_nom = [1]
    u = ov.control(n_u=1, scale=control_nom, label=["T [lbf]"])

    um=0.5*(Tm+1e-7)+0.5*(Tm-1e-7)*cs.sin(u)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)
    eps1=1e-3
    lag = cs.DM(0)+eps1*(cs.cos(u)) 
    mayer = -xf[0]  # max height
    D = sig * x[1] ** 2 * cs.exp(-cs.fmax(0, x[0]) / h0)
    xdot = cs.vcat([x[1], 1 / x[2] * (um - D) - g, -um / c])
    x_t0 = cs.DM([0, 0, 3])
    ge = cs.vertcat(x0 - x_t0, tf, xf[2] - 1)
    lb_ge = cs.DM([0] * 3 + [20] + [0])
    ub_ge = cs.DM([0] * 3 + [100] + [0])
    event_scale = state_nom + time_nom + [state_nom[2]]

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=None, lagrange=lag, mayer=mayer, scale=[(state_nom[0])])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, scale=event_scale, nature=OcpNature.event
    )

    ocp.set_simple_bounds(name='u',lb=cs.DM(-cs.pi/2+1e-6),ub=cs.DM(cs.pi/2-1e-6),nature=OcpNature.path)

    return ocp, info

@register
def goddard_rocket_UT_lift_sp() -> tuple:
    info = r"singular ocp"

    g = 32.174
    Tm = 193
    sig = 5.4915e-5
    c = 1.5809425e3
    h0 = 2.38e4

    ov = OcpVar()
    time_nom = [100]
    t0, tf, t = ov.time(scale=time_nom, label=["time [s]"])

    state_nom = [18000, 800, 3]
    x0, xf, x = ov.state(
        n_x=3, scale=state_nom, label=["h [ft]", "v [ft/s]", "m [slugs]"]
    )
    control_nom = [1,Tm]
    u = ov.control(n_u=2, scale=control_nom, label=["utrig","T [lbf]"])

    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)

    eps1=1e-6
    lag = cs.DM(0)+eps1*(cs.cos(u[0])) 
    mayer = -xf[0]  # max height

    D = sig * x[1] ** 2 * cs.exp(-cs.fmax(0, x[0]) / h0)
    xdot = cs.vcat([x[1], 1 / x[2] * (u[1] - D) - g, -u[1] / c])

    x_t0 = cs.DM([0, 0, 3])
    ge = cs.vertcat(x0 - x_t0, tf, xf[2] - 1)
    lb_ge = cs.DM([0] * 3 + [20] + [0])
    ub_ge = cs.DM([0] * 3 + [100] + [0])
    event_scale = state_nom + time_nom + [state_nom[2]]

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=None, lagrange=lag, mayer=mayer, scale=[(state_nom[0])])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, scale=event_scale, nature=OcpNature.event
    )

    ocp.set_box_constraint(nature=OcpNature.path,lb=cs.DM(-1e-6),ub=cs.DM(1e-6),g=u[1]-0.5*(Tm)-0.5*(Tm)*cs.sin(u[0]))

    ocp.set_simple_bounds(name='u',lb=cs.DM([-cs.pi/2,0]),ub=cs.DM([cs.pi/2,Tm]),nature=OcpNature.path)

    return ocp, info


@register
def goddard_rocket_UT_a_sp() -> tuple:
    info = r"singular ocp"
    g = 32.174
    Tm = 193
    sig = 5.4915e-5
    c = 1.5809425e3
    h0 = 2.38e4

    ov = OcpVar()
    time_nom = [100]
    t0, tf, t = ov.time(scale=time_nom, label=["time [s]"])
    state_nom = [18000, 800, 3]
    x0, xf, x = ov.state(
        n_x=3, scale=state_nom, label=["h [ft]", "v [ft/s]", "m [slugs]"]
    )
    control_nom = [1]
    u = ov.control(n_u=1, scale=control_nom, label=["T [lbf]"])

    um=0.5*(Tm+1e-7)+0.5*(Tm-1e-7)*cs.sin(u)
    w = ov.static(n_w=1,scale=[1e-3])
    p = ov.parameter(n_p=0)
    eps1=1e-6
    eps2=1e-6
    lag = cs.DM(0)+w*cs.sum1(cs.cos(u)) 
    mayer = -xf[0]  # max height
    D = sig * x[1] ** 2 * cs.exp(-cs.fmax(0, x[0]) / h0)
    xdot = cs.vcat([x[1], 1 / x[2] * (um - D) - g, -um / c])
    x_t0 = cs.DM([0, 0, 3])
    ge = cs.vertcat(x0 - x_t0, tf, xf[2] - 1)
    lb_ge = cs.DM([0] * 3 + [20] + [0])
    ub_ge = cs.DM([0] * 3 + [100] + [0])
    event_scale = state_nom + time_nom + [state_nom[2]]

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=None, lagrange=lag, mayer=mayer, scale=[(state_nom[0])])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, scale=event_scale, nature=OcpNature.event
    )

    ocp.set_simple_bounds(name='w',lb=cs.DM(1e-16),ub=cs.DM(1e-3),nature=OcpNature.event)
    ocp.set_simple_bounds(name='u',lb=cs.DM(-cs.pi/2+1e-6),ub=cs.DM(cs.pi/2-1e-6),nature=OcpNature.path)

    return ocp, info


@register
def francolin_1():
    info = r"Françolin, C.C., Benson, D.A., Hager, W.W. and Rao, A.V., 2015. Costate approximation in optimal control using integral Gaussian quadrature orthogonal collocation methods. Optimal Control Applications and Methods, 36(4), pp.381-397."
    ov = OcpVar()
    time_nom = [1]
    t0, tf, t = ov.time(scale=time_nom, label=["time [s]"])
    state_nom = [1]
    x0, xf, x = ov.state(n_x=1, scale=state_nom, label=["x"])
    control_nom = [1]
    u = ov.control(n_u=1, scale=control_nom, label=["u"])
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)
    lag = 0.5 * (cs.log(x) ** 2 + u**2)
    may = cs.DM(0)
    xdot = x * cs.log(x) + x * u
    x_t0 = 5
    x_tf = 3
    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=5, lagrange=lag, mayer=may, scale=[1])
    ocp.set_dynamics(exp=xdot)
    ge = cs.vertcat(x0 - x_t0, xf - x_tf)
    lb_ge = cs.DM([0] * 2)
    ub_ge = cs.DM([0] * 2)
    ocp.set_box_constraint(lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event)
    return ocp, info


@register
def francolin_2() -> tuple:
    info = r"Françolin, C.C., Benson, D.A., Hager, W.W. and Rao, A.V., 2015. Costate approximation in optimal control using integral Gaussian quadrature orthogonal collocation methods. Optimal Control Applications and Methods, 36(4), pp.381-397."
    ov = OcpVar()
    time_nom = [1]
    t0, tf, t = ov.time(scale=time_nom, label=["time [s]"])
    state_nom = [1]
    x0, xf, x = ov.state(n_x=1, scale=state_nom, label=["x"])
    control_nom = [1]
    u = ov.control(n_u=1, scale=control_nom, label=["u"])
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)
    lag = cs.DM(0)
    may = -xf
    xdot = 2.5 * (-x + x * u - u**2)
    x_t0 = 1
    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=2, lagrange=lag, mayer=may, scale=[1])
    ocp.set_dynamics(exp=xdot)
    ge = cs.vertcat(x0 - x_t0)
    lb_ge = cs.DM([0])
    ub_ge = cs.DM([0])
    ocp.set_box_constraint(lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event)
    return ocp, info


@register
def bryson_denham_effort():
    info = r""
    ov = OcpVar()
    time_nom = [1]
    t0, tf, t = ov.time(scale=time_nom, label=["time [s]"])
    state_nom = [1] * 2
    x0, xf, x = ov.state(n_x=2, scale=state_nom, label=["x0", "x1"])
    control_nom = [1]
    u = ov.control(n_u=1, scale=control_nom, label=["u"])
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=1)
    lag = 0.5 * u**2
    may = cs.DM(0)
    xdot = cs.vertcat(x[1], u)
    x_t0 = cs.DM([0, 1])
    x_tf = cs.DM([0, -1])
    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=1, lagrange=lag, mayer=may, scale=[1])
    ocp.set_dynamics(exp=xdot)
    ge = cs.vertcat(x0 - x_t0, xf - x_tf)
    lb_ge = cs.DM([0] * 4)
    ub_ge = cs.DM([0] * 4)
    lb_gp = -cs.DM.inf()
    ub_gp = cs.DM(0)
    gp = x[0] ** 2 - p**2  ## |x|<=p ---> x**2-p**2<=0 better convergence,
    ocp.set_box_constraint(lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event)
    ocp.set_box_constraint(lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path)
    return ocp, info


@register
def hager() -> tuple:
    info = r"illiam W. Hager. Computational Methods in Optimal Control Lecture 8. hp-Collocation. Accessed: 15-05-2024. URL: https://www.siue.edu/~juliu/cbms18/img/talk8.pdf."
    ov = OcpVar()
    time_nom = [1]
    t0, tf, t = ov.time(scale=time_nom, label=["time [s]"])
    state_nom = [1]
    x0, xf, x = ov.state(n_x=1, scale=state_nom, label=["x0"])
    control_nom = [1]
    u = ov.control(n_u=1, scale=control_nom, label=["u"])
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)
    lag = 0.5 * (x**2 + u**2)
    may = cs.DM(0)
    xdot = u
    x_t0 = (5 * cs.exp(1) + 3) / (4 * (1 - cs.exp(1)))
    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=1, lagrange=lag, mayer=may, scale=[1])
    ocp.set_dynamics(exp=xdot)
    ge = cs.vertcat(x0 - x_t0)
    lb_ge = cs.DM([0])
    ub_ge = cs.DM([0])
    lb_gp = cs.vcat([-cs.DM.inf()] * 2)
    ub_gp = cs.DM([2 * cs.sqrt(cs.exp(1)) / (1 - cs.exp(1)), 1])
    gp = cs.vertcat(x, u)
    ocp.set_box_constraint(lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event)
    ocp.set_box_constraint(lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path)
    return ocp, info


@register
def moon_lander() -> tuple:
    info = r'Darby, Christopher L., William W. Hager, and Anil V. Rao. "An hp‐adaptive pseudospectral method for solving optimal control problems." Optimal Control Applications and Methods 32.4 (2011): 476-502.'
    ov = OcpVar()
    time_nom = [1]
    t0, tf, t = ov.time(scale=time_nom, label=["time [s]"])
    state_nom = [1] * 2
    x0, xf, x = ov.state(n_x=2, scale=state_nom, label=["x0", "x1"])
    control_nom = [1]
    u = ov.control(n_u=1, scale=control_nom, label=["u"])
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)
    lag = u
    may = cs.DM(0)
    g = 1.5
    xdot = cs.vertcat(x[1], -g + u)
    x_t0 = cs.vertcat(10, -2)
    x_tf = cs.vertcat(0, 0)
    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=None, lagrange=lag, mayer=may, scale=[1])
    ocp.set_dynamics(exp=xdot)
    ge = cs.vertcat(x0 - x_t0, xf - x_tf)
    lb_ge = cs.DM([0] * 4)
    ub_ge = cs.DM([0] * 4)
    lb_gp = cs.DM(0)
    ub_gp = cs.DM(3)
    gp = cs.vertcat(u)
    ocp.set_box_constraint(lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event)
    ocp.set_simple_bounds(name="u", lb=lb_gp, ub=ub_gp, nature=OcpNature.path)
    ocp.set_simple_bounds(name="tf", lb=cs.DM(0), ub=cs.DM(500), nature=OcpNature.event)

    return ocp, info


@register
def conway_cart() -> tuple:
    info = r'Conway, Bruce A., and K. M. Larson. "Collocation versus differential inclusion in direct optimization." Journal of Guidance, Control, and Dynamics 21.5 (1998): 780-785.'
    ov = OcpVar()
    time_nom = [1]
    t0, tf, t = ov.time(scale=time_nom, label=["time [s]"])
    state_nom = [1] * 2
    x0, xf, x = ov.state(n_x=2, scale=state_nom, label=["x0", "x1"])
    control_nom = [1]
    u = ov.control(n_u=1, scale=control_nom, label=["u"])
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)
    lag = u**2
    may = cs.DM(0)
    xdot = cs.vertcat(x[1], -x[1] + u)
    x_t0 = cs.vertcat(0, 0)
    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=2, lagrange=lag, mayer=may, scale=[1])
    ocp.set_dynamics(exp=xdot)
    ge = cs.vertcat(x0 - x_t0, cs.DM([1, -2.694528]).T @ xf + 1.155356)
    lb_ge = cs.DM([0] * 3)
    ub_ge = cs.DM([0] * 3)
    ocp.set_box_constraint(lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event)
    return ocp, info


@register
def starship_spartan():
    info = r'Sagliano, Marco, David Seelbinder, and Stephan Theil. "SPARTAN: Rapid trajectory analysis via pseudospectral methods." (2021).'

    ov = OcpVar()
    time_nom = [30]
    t0, tf, t = ov.time(scale=time_nom, label=["time [s]"])
    state_nom = [1e2, 1e3, 2e1, 1e2, 1, 1, 1e5]
    s_label = ["x", "y", "v_x", "v_y", r"$\theta$", r"$\omega$", "m"]
    x0, xf, x = ov.state(n_x=7, scale=state_nom, label=s_label)
    control_nom = [1, 1]
    u = ov.control(n_u=2, scale=control_nom, label=["T", r"$\delta$"])
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)
    may = x0[-1] - xf[-1]
    lag = 1e5 * (u.T @ u + x[5] ** 2)
    g = 9.81
    Tm = 2.21e6
    L = 50
    isp = 380
    m0 = 1e5
    mdry = 8.5e4

    izz = 1 / 12 * x[-1] * L**2
    xdot = cs.vcat(
        [
            x[2],
            x[3],
            Tm * u[0] / x[6] * cs.sin(x[4] + u[1]),
            Tm * u[0] / x[6] * cs.cos(x[4] + u[1]) - g,
            x[5],
            (0.5 * Tm * u[0] * cs.sin(u[1]) * L) / izz,
            -Tm * u[0] / (isp * g),
        ]
    )
    x_t0 = cs.vertcat(0, 1e3, 0, -8e1, -cs.pi / 2, 0, 1e5)
    x_tf_sub = cs.DM([0] * 6)
    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=None, lagrange=lag, mayer=may, scale=[state_nom[-1]])
    ocp.set_dynamics(exp=xdot)
    ge = cs.vertcat(x0 - x_t0, xf[0:-1] - x_tf_sub)
    lb_ge = cs.DM([0] * 13)
    ub_ge = cs.DM([0] * 13)
    scale_ge = state_nom + state_nom[0:-1]
    gp = cs.vertcat(x[-1], u)
    lb_gp = cs.DM([mdry, 0.4, -20 * cs.pi / 180])
    ub_gp = cs.DM([m0, 1, 20 * cs.pi / 180])
    scale_gp = [state_nom[-1]] + control_nom
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event, scale=scale_ge
    )
    ocp.set_box_constraint(
        lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path, scale=scale_gp
    )
    ocp.set_simple_bounds(name="tf", lb=cs.DM(0), ub=cs.DM(100), nature=OcpNature.event)

    return ocp, info


@register
def starship_godden() -> tuple:
    info = r"thomas godden post"
    ov = OcpVar()
    time_nom = [20]
    t0, tf, t = ov.time(scale=time_nom, label=["time [s]"])
    state_nom = [1e2, 1e3, 2e1, 1e2, 0.5, 1]
    s_label = ["x", "y", "v_x", "v_y", r"$\theta$", r"$\omega$"]
    x0, xf, x = ov.state(n_x=6, scale=state_nom, label=s_label)
    control_nom = [1, 0.5]
    u = ov.control(n_u=2, scale=control_nom, label=["T", r"$\delta$"])
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)
    may = cs.DM(0)
    lag = u.T @ u + 2 * x[5] ** 2
    g = 9.81
    Tm = 2.21e6
    L = 50
    isp = 380
    m0 = 1e5
    izz = 1 / 12 * m0 * L**2
    xdot = cs.vcat(
        [
            x[2],
            x[3],
            Tm * u[0] / m0 * cs.sin(x[4] + u[1]),
            Tm * u[0] / m0 * cs.cos(x[4] + u[1]) - g,
            x[5],
            (0.5 * Tm * u[0] * cs.sin(u[1]) * L) / izz,
        ]
    )
    x_t0 = cs.vertcat(0, 1e3, 0, -8e1, -cs.pi / 2, 0)
    x_tf = cs.DM([0] * 6)
    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(
        t0=0, tf=16, lagrange=lag, mayer=may, scale=[10 * control_nom[-1]]
    )
    ocp.set_dynamics(exp=xdot)
    ge = cs.vertcat(x0 - x_t0, xf - x_tf)
    lb_ge = cs.DM([0] * 12)
    ub_ge = cs.DM([0] * 12)
    scale_ge = state_nom + state_nom
    gp = u
    lb_gp = cs.DM([0.4, -20 * cs.pi / 180])
    ub_gp = cs.DM([1, 20 * cs.pi / 180])
    scale_gp = control_nom
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event, scale=scale_ge
    )
    ocp.set_box_constraint(
        lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path, scale=scale_gp
    )

    return ocp, info


@register
def mpc_dubin_obstacle(T: float) -> tuple:
    # prediction horizon
    info = r"mehrez"
    ov = OcpVar()
    time_nom = [T]
    t0, tf, t = ov.time(scale=time_nom)
    state_nom = [1, 1, 1]
    x0, xf, x = ov.state(n_x=3, scale=state_nom)
    control_nom = [1, 1]
    u = ov.control(n_u=2, scale=control_nom)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=9)

    x_t0 = p[0:3]
    x_ref = p[3:6]
    xo, yo, r = p[6], p[7], p[8]
    lag = (x - x_ref).T @ cs.diag(cs.DM([1e1, 1e1, 0])) @ (x - x_ref) + u.T @ u
    may = 1e2 * (xf - x_ref).T @ (xf - x_ref)
    xdot = cs.vcat([u[0] * cs.sin(x[2]), u[0] * cs.cos(x[2]), u[1]])
    ge = cs.vcat([x0 - x_t0])
    lb_ge = cs.DM([0] * 3)
    ub_ge = cs.DM([0] * 3)
    gp = cs.vcat([r**2 - ((x[0] - xo) ** 2 + (x[1] - yo) ** 2), u[0]])
    ub_gp = cs.DM([0, 5])
    lb_gp = cs.vcat([-cs.DM.inf(), 0])

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=T, lagrange=lag, mayer=may)
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event)
    ocp.set_box_constraint(lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path)

    return ocp, info


@register
def flight_stabilization() -> tuple:
    info = r"Sebastian Sager. “A benchmark library of mixed-integer optimal control problems”. In: Mixed integer nonlinear programming. Springer, 2011, pp. 631–670"

    ov = OcpVar()
    time_nom = [5]
    t0, tf, t = ov.time(scale=time_nom)
    state_nom = [0.5, 0.5, 0.6]
    x0, xf, x = ov.state(n_x=3, scale=state_nom)
    control_nom = [0.05]
    u = ov.control(n_u=1, scale=control_nom)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)

    x_t0 = cs.DM([0.4655, 0, 0])
    x_tf = cs.DM([0] * 3)
    lag = cs.DM(0)
    may = tf
    x0_dot = (
        -0.877 * x[0]
        + x[2]
        - 0.088 * x[0] * x[2]
        + 0.47 * x[0] ** 2
        - 0.019 * x[1] ** 2
        - x[0] ** 2 * x[2]
        + 3.846 * x[0] ** 3
        - 0.215 * u
        + 0.28 * x[0] ** 2 * u
        + 0.47 * x[0] * u**2
        + 0.63 * u**3
    )
    x1_dot = x[2]
    x2_dot = (
        -4.208 * x[0]
        - 0.396 * x[2]
        - 0.47 * x[0] ** 2
        - 3.564 * x[0] ** 3
        - 20.967 * u
        + 6.265 * x[0] ** 2 * u
        + 46 * x[0] * u**2
        + 61.4 * u**3
    )
    xdot = cs.vertcat(x0_dot, x1_dot, x2_dot)

    ge = cs.vcat([x0 - x_t0, xf - x_tf])
    lb_ge = cs.DM([0] * 6)
    ub_ge = cs.DM([0] * 6)
    gp = u
    ub_gp = cs.DM([0.05236])
    lb_gp = cs.DM([-0.05236])

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=None, lagrange=lag, mayer=may, scale=time_nom)
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event, scale=state_nom + state_nom
    )
    ocp.set_box_constraint(
        lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path, scale=control_nom
    )
    ocp.set_simple_bounds(name="tf", lb=cs.DM(0), ub=cs.DM(100), nature=OcpNature.event)

    return ocp, info


@register
def reactor_max_op():
    info = r"J Rajesh et al. “Dynamic optimization of chemical processes using ant colony framework”. In: Computers & Chemistry 25.6 (2001), pp. 583–595"
    ov = OcpVar()
    time_nom = [1]
    t0, tf, t = ov.time(scale=time_nom)
    state_nom = [1, 0.6]
    x0, xf, x = ov.state(n_x=2, scale=state_nom)
    control_nom = [400]
    u = ov.control(n_u=1, scale=control_nom)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)

    x_t0 = cs.DM([1, 0])
    lag = cs.DM(0)
    may = -xf[1]
    k1 = 4e3 * cs.exp(-2.5e3 / u)
    k2 = 6.2e5 * cs.exp(-5e3 / u)
    x0_dot = -k1 * x[0] ** 2
    x1_dot = k1 * x[0] ** 2 - k2 * x[1]
    xdot = cs.vertcat(x0_dot, x1_dot)

    ge = cs.vcat([x0 - x_t0])
    lb_ge = cs.DM([0] * 2)
    ub_ge = cs.DM([0] * 2)
    gp = u
    lb_gp = cs.DM([298])
    ub_gp = cs.DM([398])

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=1, lagrange=lag, mayer=may, scale=[state_nom[1]])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event, scale=state_nom
    )
    ocp.set_box_constraint(
        lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path, scale=control_nom
    )

    return ocp, info


@register
def reactor_min_op() -> tuple:
    info = r"J Rajesh et al. “Dynamic optimization of chemical processes using ant colony framework”. In: Computers & Chemistry 25.6 (2001), pp. 583–595"
    ov = OcpVar()
    time_nom = [1]
    t0, tf, t = ov.time(scale=time_nom)
    state_nom = [1, 0.6]
    x0, xf, x = ov.state(n_x=2, scale=state_nom)
    control_nom = [0.8]
    u = ov.control(n_u=1, scale=control_nom)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)

    x_t0 = cs.DM([1, 0])
    lag = cs.DM(0)
    may = xf[1]

    xdot = cs.vertcat(u, x[0] ** 2 + u**2)

    ge = cs.vcat([x0 - x_t0])
    lb_ge = cs.DM([0] * 2)
    ub_ge = cs.DM([0] * 2)

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=1, lagrange=lag, mayer=may, scale=[state_nom[1]])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event, scale=state_nom
    )

    return ocp, info


@register
def reactor_min_op_fc() -> tuple:
    info = r"J Rajesh et al. “Dynamic optimization of chemical processes using ant colony framework”. In: Computers & Chemistry 25.6 (2001), pp. 583–595"
    ov = OcpVar()
    time_nom = [1]
    t0, tf, t = ov.time(scale=time_nom)
    state_nom = [1, 0.9]
    x0, xf, x = ov.state(n_x=2, scale=state_nom)
    control_nom = [0.4]
    u = ov.control(n_u=1, scale=control_nom)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)

    x_t0 = cs.DM([1, 0])
    lag = cs.DM(0)
    may = xf[1]

    xdot = cs.vertcat(u, x[0] ** 2 + u**2)

    ge = cs.vcat([x0 - x_t0, xf[0] - 1])
    lb_ge = cs.DM([0] * 3)
    ub_ge = cs.DM([0] * 3)

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=1, lagrange=lag, mayer=may, scale=[state_nom[1]])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge,
        g=ge,
        ub=ub_ge,
        nature=OcpNature.event,
        scale=state_nom + [state_nom[0]],
    )

    return ocp, info


@register
def reactor_min_op_non_autonomous() -> tuple:
    info = r"J Rajesh et al. “Dynamic optimization of chemical processes using ant colony framework”. In: Computers & Chemistry 25.6 (2001), pp. 583–595"
    ov = OcpVar()
    time_nom = [1]
    t0, tf, t = ov.time(scale=time_nom)
    state_nom = [0.2, 1, 2, 0.12]
    x0, xf, x = ov.state(n_x=4, scale=state_nom)
    control_nom = [10]
    u = ov.control(n_u=1, scale=control_nom)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)

    x_t0 = cs.DM([0, -1, -cs.sqrt(5), 0])
    lag = cs.DM(0)
    may = xf[-1]

    xdot = cs.vertcat(
        x[1],
        -x[2] * u + 16 * t - 8,
        u,
        x[0] ** 2 + x[1] ** 2 + 5e-4 * (x[1] + 16 * t - 8 - 0.1 * x[2] * u**2) ** 2,
    )

    ge = cs.vcat([x0 - x_t0])
    lb_ge = cs.DM([0] * 4)
    ub_ge = cs.DM([0] * 4)
    lb_gp = cs.DM(0)
    ub_gp = cs.DM(10)
    gp = u

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=1, lagrange=lag, mayer=may, scale=[state_nom[-1]])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event, scale=state_nom
    )
    ocp.set_box_constraint(
        lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path, scale=control_nom
    )

    return ocp, info


@register
def tubular_reactor() -> tuple:
    info = r"J Rajesh et al. “Dynamic optimization of chemical processes using ant colony framework”. In: Computers & Chemistry 25.6 (2001), pp. 583–595"
    ov = OcpVar()
    time_nom = [1]
    t0, tf, t = ov.time(scale=time_nom)
    state_nom = [1, 0.5]
    x0, xf, x = ov.state(n_x=2, scale=state_nom)
    control_nom = [4]
    u = ov.control(n_u=1, scale=control_nom)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)

    x_t0 = cs.DM([1, 0])
    lag = cs.DM(0)
    may = -xf[1]

    xdot = cs.vertcat(-(u + 0.5 * u**2) * x[0], u * x[0])

    ge = cs.vcat([x0 - x_t0])
    lb_ge = cs.DM([0] * 2)
    ub_ge = cs.DM([0] * 2)

    gp = u
    lb_gp = cs.DM([0])
    ub_gp = cs.DM([4])

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=1, lagrange=lag, mayer=may, scale=[state_nom[1]])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event, scale=state_nom
    )
    ocp.set_box_constraint(
        lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path, scale=control_nom
    )

    return ocp, info


@register
def catalytic_reactor() -> tuple:
    info = r"J Rajesh et al. “Dynamic optimization of chemical processes using ant colony framework”. In: Computers & Chemistry 25.6 (2001), pp. 583–595"
    ov = OcpVar()
    time_nom = [1]
    t0, tf, t = ov.time(scale=time_nom)
    state_nom = [1, 0.07]
    x0, xf, x = ov.state(n_x=2, scale=state_nom)
    control_nom = [1]
    u = ov.control(n_u=1, scale=control_nom)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)

    x_t0 = cs.DM([1, 0])
    lag = cs.DM(0)
    may = -(1 - xf[0] - xf[1])

    xdot = cs.vertcat((10 * x[1] - x[0]) * u, -u * (10 * x[1] - x[0]) - (1 - u) * x[1])

    ge = cs.vcat([x0 - x_t0])
    lb_ge = cs.DM([0] * 2)
    ub_ge = cs.DM([0] * 2)

    gp = u
    lb_gp = cs.DM([0])
    ub_gp = cs.DM([1])

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=12, lagrange=lag, mayer=may, scale=[state_nom[1]])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event, scale=state_nom
    )
    ocp.set_box_constraint(
        lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path, scale=control_nom
    )

    return ocp, info


@register
def dynopt() -> tuple:
    info = r'Cizniar, M., et al. "Dynopt–dynamic optimisation code for MATLAB." Technical Computing Prague 2005 (2005).'
    ov = OcpVar()
    time_nom = [30]
    t0, tf, t = ov.time(scale=time_nom)
    state_nom = [300, 20]
    x0, xf, x = ov.state(n_x=2, scale=state_nom)
    control_nom = [2]
    u = ov.control(n_u=1, scale=control_nom)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)

    x_t0 = cs.DM([0, 0])
    x_tf = cs.DM([300, 0])
    lag = cs.DM(0)
    may = tf

    xdot = cs.vertcat(x[1], u)

    ge = cs.vcat([x0 - x_t0, xf - x_tf])
    lb_ge = cs.DM([0] * 4)
    ub_ge = cs.DM([0] * 4)

    gp = u
    lb_gp = cs.DM([-2])
    ub_gp = cs.DM([1])

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=None, lagrange=lag, mayer=may, scale=time_nom)
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event, scale=state_nom * 2
    )
    ocp.set_box_constraint(
        lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path, scale=control_nom
    )
    ocp.set_simple_bounds(name="tf", lb=cs.DM(0), ub=cs.DM(100), nature=OcpNature.event)

    return ocp, info


@register
def apmonitor_fisheries() -> tuple:
    info = r"Economic Model Predictive Control (MPC). https://apmonitor.com/do/index.php/Main/EconomicDynamicOptimization. Accessed: 2024-05-18"
    ov = OcpVar()
    time_nom = [10]
    t0, tf, t = ov.time(scale=time_nom)
    state_nom = [70]
    x0, xf, x = ov.state(n_x=1, scale=state_nom)
    control_nom = [1]
    u = ov.control(n_u=1, scale=control_nom)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)

    E, c, r, k, Umax = (1, 17.5, 0.71, 80.5, 20)
    x_t0 = cs.DM([70])
    lag = -(E - c / x) * u * Umax
    may = cs.DM(0)

    xdot = r * x * (1 - x / k) - u * Umax

    ge = cs.vcat([x0 - x_t0])
    lb_ge = cs.DM([0])
    ub_ge = cs.DM([0])

    gp = u
    lb_gp = cs.DM([0])
    ub_gp = cs.DM([1])

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=10, lagrange=lag, mayer=may, scale=[100])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event, scale=state_nom
    )
    ocp.set_box_constraint(
        lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path, scale=control_nom
    )

    return ocp, info


@register
def dolan_more_chain() -> tuple:
    info = r""
    ov = OcpVar()
    time_nom = [1]
    t0, tf, t = ov.time(scale=time_nom)
    state_nom = [3, 4, 5]
    x0, xf, x = ov.state(n_x=3, scale=state_nom)
    control_nom = [20]
    u = ov.control(n_u=1, scale=control_nom)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)

    a, b, lp = 1,3,4
    x_t0 = cs.vcat([a, 0, 0])
    y_tf = cs.vcat([b, lp])
    lag = cs.DM(0)
    may = xf[1]

    xdot = cs.vertcat(u, x[0] * cs.sqrt(1 + u**2), cs.sqrt(1 + u**2))

    ge = cs.vcat([x0 - x_t0, xf[0] - y_tf[0], xf[2] - y_tf[1]])
    lb_ge = cs.DM([0] * 5)
    ub_ge = cs.DM([0] * 5)


    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=1, lagrange=lag, mayer=may, scale=[state_nom[1]])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge,
        g=ge,
        ub=ub_ge,
        nature=OcpNature.event,
        scale=state_nom + [state_nom[0], state_nom[2]],
    )
    #    ocp.set_box_constraint(lb=lb_gp,g=gp,ub=ub_gp,nature=OcpNature.path,scale=state_nom+control_nom)

    ocp.set_simple_bounds(
        name="x", lb=cs.DM([-10]*3), ub=cs.DM([10]*3), nature=OcpNature.path
    )
    ocp.set_simple_bounds(
        name="u", lb=cs.DM([-20]), ub=cs.DM([20]), nature=OcpNature.path
    )

    return ocp, info


@register
def luus() -> tuple:
    info = r""
    ov = OcpVar()
    time_nom = [2]
    t0, tf, t = ov.time(scale=time_nom)
    state_nom = [1]
    x0, xf, x = ov.state(n_x=1, scale=state_nom)
    control_nom = [1]
    u = ov.control(n_u=1, scale=control_nom)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)

    x_t0 = cs.DM([1])
    lag = 0.5 * x**2
    may = cs.DM(0)
    xdot = u
    ge = x0 - x_t0
    lb_ge = cs.DM([0])
    ub_ge = cs.DM([0])
    gp = u
    lb_gp = cs.DM([-1])
    ub_gp = cs.DM([1])

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=2, lagrange=lag, mayer=may, scale=[state_nom[0] ** 2])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event, scale=state_nom
    )
    ocp.set_box_constraint(
        lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path, scale=control_nom
    )
    return ocp, info


@register
def kelly_inverted_pendulum() -> tuple:
    info = r"Kelly, M., 2017. An introduction to trajectory optimization: How to do your own direct collocation. SIAM Review, 59(4), pp.849-904."

    ov = OcpVar()
    time_nom = [2]
    t0, tf, t = ov.time(scale=time_nom)
    state_nom = [1, 3, 2, 10]
    x0, xf, x = ov.state(n_x=4, scale=state_nom)
    control_nom = [15]
    u = ov.control(n_u=1, scale=control_nom)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)

    d = 1
    m1 = 1
    m2 = 0.3
    l = 0.5
    d_max = 2
    u_max = 20
    g = 9.81
    x_tf = cs.vertcat(d, cs.pi, 0, 0)
    x_t0 = cs.DM.zeros(4, 1)

    a1 = (
        -m2 * g * cs.sin(x[1]) * cs.cos(x[1]) - (u + m2 * l * x[3] ** 2 * cs.sin(x[1]))
    ) / (m2 * cs.cos(x[1]) ** 2 - (m1 + m2))
    a2 = (
        (m1 + m2) * g * cs.sin(x[1])
        + cs.cos(x[1]) * (u + m2 * l * x[3] ** 2 * cs.sin(x[1]))
    ) / (m2 * l * cs.cos(x[1]) ** 2 - (m1 + m2) * l)
    mass_mat = cs.vertcat(
        cs.horzcat(cs.cos(x[1]), l), cs.horzcat(m1 + m2, m2 * l * cs.cos(x[1]))
    )
    b_mat = cs.vertcat(-g * cs.sin(x[1]), u + l * m2 * cs.sin(x[1]) * x[3] ** 2)
    # xdot = cs.vertcat(x[2], x[3], a1, a2)
    xdot = cs.vertcat(x[2], x[3], cs.solve(mass_mat, b_mat))

    lag = u**2
    may = cs.DM(0)

    ge = cs.vertcat(x0 - x_t0, xf - x_tf)
    lb_ge = cs.DM([0] * 8)
    ub_ge = cs.DM([0] * 8)
    gp = cs.vertcat(x[0], u)
    lb_gp = cs.DM([-d_max, -u_max])
    ub_gp = cs.DM([d_max, u_max])

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=2, lagrange=lag, mayer=may, scale=[control_nom[0] ** 2])
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event, scale=state_nom * 2
    )
    ocp.set_box_constraint(
        lb=lb_gp,
        g=gp,
        ub=ub_gp,
        nature=OcpNature.path,
        scale=[state_nom[0]] + control_nom,
    )
    return ocp, info


@register
def dolan_more_robot_arm() -> tuple:
    info = r"E. Dolan, J.J. More, T.S. Munson, Benchmarking Optimization Software with COPS 3.0, Technical Report, ANL/MCS-273, Argonne National Laboratory, Argonne, IL, 2004"

    ov = OcpVar()
    time_nom = [9]
    t0, tf, t = ov.time(scale=time_nom)
    state_nom = [4, 0.4, 2, 0.6, 0.7, 0.11]
    x0, xf, x = ov.state(n_x=6, scale=state_nom)
    control_nom = [1] * 3
    u = ov.control(n_u=3, scale=control_nom)
    w = ov.static(n_w=0)
    p = ov.parameter(n_p=0)

    x_t0 = cs.DM([9 / 2, 0, 0, 0, cs.pi / 4, 0])
    x_tf = cs.DM([9 / 2, 0, 2 * cs.pi / 3, 0, cs.pi / 4, 0])

    l = 5
    i_th = ((l - x[0]) ** 3 + x[0] ** 3) / 3 * cs.sin(x[4]) ** 2
    i_ph = ((l - x[0]) ** 3 + (x[0]) ** 3) / 3
    xdot = cs.vertcat(x[1], u[0] / l, x[3], u[1] / i_th, x[5], u[2] / i_ph)
    lag = cs.DM(0)
    may = tf

    lb_ge = cs.DM([0] * 12)
    ge = cs.vertcat(x0 - x_t0, xf - x_tf)
    ub_ge = cs.DM([0] * 12)

    lb_gp = cs.DM([-1] * 3)
    gp = u
    ub_gp = cs.DM([1] * 3)

    ocp = Ocp(ocp_var=ov)
    ocp.set_objective(t0=0, tf=None, lagrange=lag, mayer=may, scale=time_nom)
    ocp.set_dynamics(exp=xdot)
    ocp.set_box_constraint(
        lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event, scale=state_nom * 2
    )
    # ocp.set_box_constraint(lb=lb_gp,g=gp,ub=ub_gp,nature=OcpNature.path,scale=control_nom)
    # ocp.set_control_bounds(lb=lb_gp,exp=gp,ub=ub_gp,scale=control_nom)
    ocp.set_simple_bounds(lb=lb_gp, name="u", ub=ub_gp, nature=OcpNature.path)
    ocp.set_simple_bounds(
        lb=cs.DM(0), name="tf", ub=cs.DM.inf(), nature=OcpNature.event
    )

    return ocp, info

@register
def hypersensitive()->tuple:
    info='rao nonlinear hypersensitive'
    T=100
    ov=OcpVar()
    t0,tf,t=ov.time(scale=[T])
    state_nom=[1]
    x0,xf,x=ov.state(n_x=1,scale=state_nom)
    u=ov.control(n_u=1)
    w=ov.static(n_w=0)
    p=ov.parameter(n_p=0)
    lag=0.5*(x**2+u**2)
    may=cs.DM([0])
    dyn=-x**3+u
    x_t0=1.5
    x_tf=1
    ocp=Ocp(ocp_var=ov)
    ocp.set_objective(t0=0,tf=T,lagrange=lag,mayer=may,scale=[1])
    ocp.set_dynamics(exp=dyn)
    ocp.set_box_constraint(lb=cs.DM([0,0]),g=cs.vertcat(x0,xf)-cs.vertcat(x_t0,x_tf),ub=cs.DM([0,0]),nature=OcpNature.event)
    return ocp, info


@register
def tb_two_strain() -> tuple:
    info = r"Two-Strain Tuberculosis Optimal Control Model from J.T. Betts, 2009"

    ov = OcpVar()
    
    t0, tf, t = ov.time()
    x0, xf, x = ov.state(n_x=7)  # S, T, L1, L2, I1, I2, j
    u = ov.control(n_u=2)        # u1, u2
    ov.parameter(n_p=0)
    ov.static(n_w=0)

    beta1 = 13
    beta2 = 13
    mu = 0.0143
    d1 = 0
    d2 = 0
    k1 = 0.5
    k2 = 1
    r1 = 2
    r2 = 1
    p = 0.4
    q = 0.1
    Npop = 30000
    betas = 0.029
    B1 = 50
    B2 = 500
    lam = mu * Npop

    S, T, L1, L2, I1, I2, j = x[0], x[1], x[2], x[3], x[4], x[5], x[6]
    u1, u2 = u[0], u[1]

    S_dot = lam - (beta1 * S * I1 + betas * S * I2) / Npop - mu * S
    T_dot = u1 * r1 * L1 - mu * T + (1 - (1 - u2) * (p + q)) * r2 * I1 - (beta2 * T * I1 + betas * T * I2) / Npop
    L1_dot = (beta1 * S * I1 + beta2 * T * I1 - betas * L1 * I2) / Npop - (mu + k1) * L1 - u1 * r1 * L1 + (1 - u2) * p * r2 * I1
    L2_dot = (1 - u2) * q * r2 * I1 - (mu + k2) * L2 + betas * (S + L1 + T) * I2 / Npop
    I1_dot = k1 * L1 - (mu + d1) * I1 - r2 * I1
    I2_dot = k2 * L2 - (mu + d2) * I2
    j_dot = L2 + I2 + B1 / 2 * u1 * u1 + B2 / 2 * u2 * u2

    xdot = cs.vertcat(S_dot, T_dot, L1_dot, L2_dot, I1_dot, I2_dot, j_dot)

    ocp = Ocp(ov)
    ocp.set_objective(t0=0, tf=5, lagrange=cs.DM(0), mayer=xf[6])
    ocp.set_dynamics(exp=xdot)

    init_vals = cs.DM([76, 1, 36, 2, 4, 1, 0]) * Npop / 120
    init_vals[6] = 0

    ge = x0 - init_vals
    lb_ge = cs.DM.zeros(ge.shape)
    ub_ge = cs.DM.zeros(ge.shape)
    ocp.set_box_constraint(lb=lb_ge, g=ge, ub=ub_ge, nature=OcpNature.event)

    gp = S + L1 + I1 + L2 + I2 + T
    lb_gp = -cs.DM.inf()
    ub_gp = cs.DM(Npop)
    ocp.set_box_constraint(lb=lb_gp, g=gp, ub=ub_gp, nature=OcpNature.path)

    ocp.set_simple_bounds(name="u", lb=cs.DM([0.05, 0.05]), ub=cs.DM([0.95, 0.95]), nature=OcpNature.path)

    return ocp, info

@register
def rlv_entry() -> tuple:
    info = r"J.T. Betts, Practical Methods for Optimal Control Using Nonlinear Programming, SIAM Press, Philadelphia, 2009."

    # Parameters
    Re = 6371203.92
    S = 249.9091776
    cl0 = -0.2070
    cl1 = 1.6756
    cd0 = 0.0785
    cd1 = -0.3529
    cd2 = 2.0400
    H = 7254.24
    rho0 = 1.225570827014494
    mu = 3.986031954093051e14
    mass = 92079.2525560557

    # Nominal scales for conditioning
    rad_nom = Re
    lon_nom = 1.0
    lat_nom = 1.0
    v_nom = 7802.88
    fpa_nom = 1.0
    azi_nom = 1.0
    state_nom = [rad_nom, lon_nom, lat_nom, v_nom, fpa_nom, azi_nom]
    control_nom = [0.3, 1.0]

    ov = OcpVar()
    t0, tf, t = ov.time(scale=[2000])
    x0, xf, x = ov.state(n_x=6, scale=state_nom)
    u = ov.control(n_u=2, scale=control_nom)
    ov.parameter(n_p=0)
    ov.static(n_w=0)

    # State mapping
    rad = x[0]
    lon = x[1]
    lat = x[2]
    v   = x[3]
    fpa = x[4]
    azi = x[5]

    # Control mapping
    aoa  = u[0]
    bank = u[1]

    # Explicit Expressions
    altitude = rad - Re
    CD = cd0 + cd1 * aoa + cd2 * aoa**2
    rho = rho0 * cs.exp(-altitude / H)
    CL = cl0 + cl1 * aoa
    q = 0.5 * rho * v * v
    D = q * S * CD / mass
    L = q * S * CL / mass
    gravity = mu / (rad**2)

    # System Dynamics
    rad_dot = v * cs.sin(fpa)
    lon_dot = v * cs.cos(fpa) * cs.sin(azi) / (rad * cs.cos(lat))
    lat_dot = v * cs.cos(fpa) * cs.cos(azi) / rad
    v_dot   = -D - gravity * cs.sin(fpa)
    fpa_dot = (L * cs.cos(bank) - cs.cos(fpa) * (gravity - (v * v) / rad)) / v
    azi_dot = (L * cs.sin(bank) / cs.cos(fpa) + (v * v) * cs.cos(fpa) * cs.sin(azi) * cs.tan(lat) / rad) / v

    xdot = cs.vertcat(rad_dot, lon_dot, lat_dot, v_dot, fpa_dot, azi_dot)

    ocp = Ocp(ov)

    # Objective: Maximize final latitude -> Minimize -xf[2]
    ocp.set_objective(t0=0, tf=None, lagrange=cs.DM(0), mayer=-xf[2])
    ocp.set_dynamics(exp=xdot)

    # Boundary Constraints (Initial and Final Conditions)
    g_event = cs.vertcat(
        x0[0] - (79248 + Re),
        x0[1] - 0,
        x0[2] - 0,
        x0[3] - 7802.88,
        x0[4] - (-1 / 180 * cs.pi),
        x0[5] - (90 / 180 * cs.pi),
        xf[0] - (24384 + Re),
        xf[3] - 762,
        xf[4] - (-5 / 180 * cs.pi),
    )
    event_bounds = cs.DM.zeros(g_event.shape)

    ocp.set_box_constraint(
        lb=event_bounds,
        g=g_event,
        ub=event_bounds,
        nature=OcpNature.event
    )

    # Path Simple Bounds
    ocp.set_simple_bounds(
        name="x",
        lb=cs.vertcat(Re, -cs.pi, -70 / 180 * cs.pi, 10, -80 / 180 * cs.pi, -cs.pi),
        ub=cs.vertcat(Re + 79248, cs.pi, 70 / 180 * cs.pi, 45000, 80 / 180 * cs.pi, cs.pi),
        nature=OcpNature.path,
    )

    ocp.set_simple_bounds(
        name="u",
        lb=cs.vertcat(-90 / 180 * cs.pi, -90 / 180 * cs.pi),
        ub=cs.vertcat(90 / 180 * cs.pi, 1 / 180 * cs.pi),
        nature=OcpNature.path,
    )

    ocp.set_simple_bounds(
        name="tf",
        lb=cs.DM(0),
        ub=cs.DM(3000),
        nature=OcpNature.event
    )

    return ocp, info

if __name__ == "__main__":
    for k, v in registry.items():
        if k == "mpc_dubin_obstacle":
            v(10)
        else:
            v()

    OCP, INFO = registry["dolan_more_robot_arm"]()
    print(OCP.control_bound)
