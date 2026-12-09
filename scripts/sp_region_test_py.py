import cratermaker as cm

sim = cm.Simulation(
    target="Moon",
    surface="hireslocal",
    morphology="realmoon",
    seed=32033453,
    local_location=(0, -90.0),
    local_radius=150 * 1000,
    resolution=250,
    do_counting=False,
    simdir="sp_test",
    overwrite=True,
    save_actions="default")

sim.run(time_start=4200.0, time_end=4100.0, n_intervals=10)